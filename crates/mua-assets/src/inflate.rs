// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! DEFLATE and zlib decompression, for PNG.
//!
//! [RFC 1951](https://www.rfc-editor.org/rfc/rfc1951) (DEFLATE) and
//! [RFC 1950](https://www.rfc-editor.org/rfc/rfc1950) (the zlib wrapper).
//!
//! # Why this is here
//!
//! PNG is the texture format glTF files actually carry, and every PNG is
//! zlib-compressed, so there is no reading textures without this. The same
//! argument as the JSON reader applies and more strongly: this is the code
//! that walks over attacker-controlled compressed data, and `unsafe_code =
//! "forbid"` plus something a person can read in one sitting is worth more here
//! than a few percent of throughput.
//!
//! It is a **correctness-first** implementation: symbols are decoded one bit at
//! a time against canonical Huffman tables rather than through a multi-bit
//! lookup. Decoding a 2048×2048 texture takes milliseconds, which happens once
//! at load; the fast version of this is a different piece of work and would be
//! measured against this one.
//!
//! # Guards
//!
//! Decompression is where a small file becomes a large allocation, so the
//! output is capped at [`MAX_OUTPUT`]. A 100-byte input can otherwise ask for
//! gigabytes, and "the texture loader hung the machine" is not an error message.

use crate::error::AssetError;

/// The largest output `inflate` will produce.
///
/// 256 MB — far beyond any legitimate texture (a 4096×4096 RGBA image is 64 MB)
/// and far below what exhausts a machine.
pub const MAX_OUTPUT: usize = 256 * 1024 * 1024;

fn bad(detail: impl Into<String>) -> AssetError {
    AssetError::BadCompression { detail: detail.into() }
}

/// Decompresses a zlib stream — a DEFLATE stream with a two-byte header and an
/// Adler-32 checksum.
///
/// The checksum **is** verified. A PNG whose pixels are subtly corrupt is far
/// harder to diagnose from the image than from a message here.
///
/// # Errors
///
/// Returns an error for a malformed header, malformed DEFLATE data, a failed
/// checksum, or output beyond [`MAX_OUTPUT`].
pub fn zlib(bytes: &[u8]) -> Result<Vec<u8>, AssetError> {
    if bytes.len() < 2 {
        return Err(bad("a zlib stream needs at least a two-byte header"));
    }
    let cmf = bytes[0];
    let flg = bytes[1];
    if cmf & 0x0f != 8 {
        return Err(bad(format!("compression method {} is not DEFLATE", cmf & 0x0f)));
    }
    // The header is a 16-bit big-endian value that must be a multiple of 31.
    if (u16::from(cmf) * 256 + u16::from(flg)) % 31 != 0 {
        return Err(bad("the zlib header check failed"));
    }
    if flg & 0x20 != 0 {
        // Needs a dictionary nobody shipped; PNG never sets this.
        return Err(bad("the zlib stream wants a preset dictionary"));
    }

    let out = inflate(&bytes[2..])?;

    // The trailing checksum is the last four bytes of the stream. Finding it
    // requires knowing where the compressed data ended, which `inflate` does
    // not report, so it is read from the end — correct for PNG, where the
    // IDAT bytes are exactly one zlib stream.
    if bytes.len() >= 6 {
        let tail = &bytes[bytes.len() - 4..];
        let declared = u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]);
        let actual = adler32(&out);
        if declared != actual {
            return Err(bad(format!(
                "the zlib checksum does not match: the stream says {declared:08x}, the data is {actual:08x}"
            )));
        }
    }
    Ok(out)
}

/// Adler-32, as zlib defines it.
fn adler32(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1_u32, 0_u32);
    // 5552 is the most bytes that can be summed before `b` could overflow a
    // u32, so the modulo runs once per block instead of once per byte.
    for chunk in bytes.chunks(5552) {
        for byte in chunk {
            a += u32::from(*byte);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

/// Decompresses a raw DEFLATE stream.
///
/// # Errors
///
/// Returns an error for malformed data or output beyond [`MAX_OUTPUT`].
pub fn inflate(bytes: &[u8]) -> Result<Vec<u8>, AssetError> {
    let mut bits = Bits { bytes, at: 0, bit: 0 };
    let mut out: Vec<u8> = Vec::new();

    loop {
        let final_block = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => stored_block(&mut bits, &mut out)?,
            1 => {
                let (lengths, distances) = fixed_tables();
                compressed_block(&mut bits, &mut out, &lengths, &distances)?;
            }
            2 => {
                let (lengths, distances) = dynamic_tables(&mut bits)?;
                compressed_block(&mut bits, &mut out, &lengths, &distances)?;
            }
            _ => return Err(bad("block type 3 is reserved and means the data is malformed")),
        }
        if final_block {
            return Ok(out);
        }
    }
}

/// An uncompressed block: byte-aligned, with a length and its complement.
fn stored_block(bits: &mut Bits<'_>, out: &mut Vec<u8>) -> Result<(), AssetError> {
    bits.align();
    let len = bits.take(16)? as usize;
    let nlen = bits.take(16)? as usize;
    // The complement is the format's own corruption check, and checking it
    // costs nothing.
    if len ^ 0xffff != nlen {
        return Err(bad("a stored block's length and its complement disagree"));
    }
    if out.len() + len > MAX_OUTPUT {
        return Err(bad("the decompressed data is larger than the limit"));
    }
    for _ in 0..len {
        out.push(bits.byte()?);
    }
    Ok(())
}

/// Length codes 257–285: the base length each stands for, and its extra bits.
const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] =
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];

/// Distance codes 0–29.
const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn compressed_block(
    bits: &mut Bits<'_>,
    out: &mut Vec<u8>,
    lengths: &Huffman,
    distances: &Huffman,
) -> Result<(), AssetError> {
    loop {
        let symbol = lengths.decode(bits)?;
        match symbol {
            // A literal byte.
            0..=255 => {
                if out.len() >= MAX_OUTPUT {
                    return Err(bad("the decompressed data is larger than the limit"));
                }
                out.push(symbol as u8);
            }
            // End of block.
            256 => return Ok(()),
            // A back-reference.
            257..=285 => {
                let index = symbol as usize - 257;
                let length = LENGTH_BASE[index] as usize + bits.take(LENGTH_EXTRA[index])? as usize;
                let distance_symbol = distances.decode(bits)? as usize;
                if distance_symbol >= DISTANCE_BASE.len() {
                    return Err(bad(format!("distance code {distance_symbol} does not exist")));
                }
                let distance = DISTANCE_BASE[distance_symbol] as usize
                    + bits.take(DISTANCE_EXTRA[distance_symbol])? as usize;
                if distance > out.len() {
                    return Err(bad(format!(
                        "a back-reference points {distance} bytes back, before the start of the data"
                    )));
                }
                if out.len() + length > MAX_OUTPUT {
                    return Err(bad("the decompressed data is larger than the limit"));
                }
                // Copied one byte at a time *on purpose*: a reference may
                // overlap what it is producing — distance 1, length 100 is how
                // DEFLATE writes a run of one byte — so the source grows as the
                // copy proceeds. A block copy would read stale bytes.
                let start = out.len() - distance;
                for i in 0..length {
                    let byte = out[start + i];
                    out.push(byte);
                }
            }
            other => return Err(bad(format!("literal/length code {other} does not exist"))),
        }
    }
}

/// The fixed Huffman tables, which RFC 1951 section 3.2.6 spells out.
fn fixed_tables() -> (Huffman, Huffman) {
    let mut lengths = [0_u8; 288];
    for (symbol, slot) in lengths.iter_mut().enumerate() {
        // RFC 1951 section 3.2.6: 0-143 and 280-287 are eight bits, 144-255
        // are nine, 256-279 are seven.
        *slot = match symbol {
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    // Every distance code is five bits in the fixed table.
    let distances = [5_u8; 30];
    (
        Huffman::new(&lengths).expect("the fixed literal table is valid by construction"),
        Huffman::new(&distances).expect("the fixed distance table is valid by construction"),
    )
}

/// The order the code-length alphabet's own lengths are stored in.
const CODE_LENGTH_ORDER: [usize; 19] =
    [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// Reads a dynamic block's two Huffman tables.
fn dynamic_tables(bits: &mut Bits<'_>) -> Result<(Huffman, Huffman), AssetError> {
    let hlit = bits.take(5)? as usize + 257;
    let hdist = bits.take(5)? as usize + 1;
    let hclen = bits.take(4)? as usize + 4;

    // First a table for reading the table.
    let mut code_lengths = [0_u8; 19];
    for i in 0..hclen {
        code_lengths[CODE_LENGTH_ORDER[i]] = bits.take(3)? as u8;
    }
    let code_table = Huffman::new(&code_lengths)?;

    // Then the literal/length and distance lengths, run-length encoded
    // together — a repeat can span the boundary between them, which is why
    // they are read as one sequence and split afterwards.
    let total = hlit + hdist;
    let mut lengths: Vec<u8> = Vec::with_capacity(total);
    while lengths.len() < total {
        let symbol = code_table.decode(bits)?;
        match symbol {
            0..=15 => lengths.push(symbol as u8),
            16 => {
                // Repeat the previous length 3–6 times.
                let previous =
                    *lengths.last().ok_or_else(|| bad("a repeat with nothing to repeat"))?;
                let count = 3 + bits.take(2)? as usize;
                for _ in 0..count {
                    lengths.push(previous);
                }
            }
            17 => {
                let count = 3 + bits.take(3)? as usize;
                lengths.extend(std::iter::repeat_n(0, count));
            }
            18 => {
                let count = 11 + bits.take(7)? as usize;
                lengths.extend(std::iter::repeat_n(0, count));
            }
            other => return Err(bad(format!("code-length symbol {other} does not exist"))),
        }
    }
    if lengths.len() > total {
        // A repeat that runs past the end means the stream disagrees with its
        // own header.
        return Err(bad("the code lengths overrun what the header declared"));
    }

    let distances = Huffman::new(&lengths[hlit..])?;
    let literals = Huffman::new(&lengths[..hlit])?;
    Ok((literals, distances))
}

/// A canonical Huffman table.
///
/// Stored as the DEFLATE specification describes it: how many codes there are
/// of each bit length, and the symbols in canonical order. Decoding walks one
/// bit at a time, which needs no lookup table and cannot be fooled by a
/// malformed length set into reading out of bounds.
struct Huffman {
    /// `counts[n]` is how many codes are `n` bits long.
    counts: [u16; 16],
    /// Symbols, ordered by code length and then by symbol.
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, AssetError> {
        let mut counts = [0_u16; 16];
        for &length in lengths {
            if length > 15 {
                return Err(bad(format!("a Huffman code of {length} bits; the limit is 15")));
            }
            counts[length as usize] += 1;
        }
        // Length 0 means "this symbol is not used".
        counts[0] = 0;

        // An over-subscribed set describes more codes than the bit lengths can
        // hold, which is malformed; an under-subscribed one is incomplete.
        // Incomplete is legal in exactly one case — a single distance code —
        // and real encoders emit it.
        let mut left = 1_i32;
        for count in counts.iter().skip(1) {
            left = left * 2 - i32::from(*count);
            if left < 0 {
                return Err(bad("the Huffman code lengths describe more codes than can exist"));
            }
        }

        let mut offsets = [0_u16; 16];
        for length in 1..15 {
            offsets[length + 1] = offsets[length] + counts[length];
        }
        let mut symbols = vec![0_u16; lengths.len()];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length != 0 {
                symbols[offsets[length as usize] as usize] = symbol as u16;
                offsets[length as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, bits: &mut Bits<'_>) -> Result<u16, AssetError> {
        let mut code = 0_i32;
        let mut first = 0_i32;
        let mut index = 0_i32;
        for length in 1..16 {
            // One bit, so the cast cannot wrap.
            code |= i32::try_from(bits.take(1)?).unwrap_or(0);
            let count = i32::from(self.counts[length]);
            if code - first < count {
                let at = (index + (code - first)) as usize;
                return self
                    .symbols
                    .get(at)
                    .copied()
                    .ok_or_else(|| bad("a Huffman code that no symbol uses"));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(bad("a Huffman code longer than 15 bits"))
    }
}

/// A least-significant-bit-first bit reader, which is DEFLATE's order.
struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
    bit: u8,
}

impl Bits<'_> {
    fn take(&mut self, count: u8) -> Result<u32, AssetError> {
        let mut value = 0_u32;
        for i in 0..count {
            let byte = *self
                .bytes
                .get(self.at)
                .ok_or_else(|| bad("the compressed data ended in the middle of a value"))?;
            let bit = (byte >> self.bit) & 1;
            value |= u32::from(bit) << i;
            self.bit += 1;
            if self.bit == 8 {
                self.bit = 0;
                self.at += 1;
            }
        }
        Ok(value)
    }

    /// Discards the rest of the current byte.
    fn align(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.at += 1;
        }
    }

    fn byte(&mut self) -> Result<u8, AssetError> {
        let byte = *self
            .bytes
            .get(self.at)
            .ok_or_else(|| bad("the compressed data ended inside a stored block"))?;
        self.at += 1;
        Ok(byte)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adler32_matches_the_rfc_example() {
        // zlib's own documented value for "Wikipedia".
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32(b""), 1);
    }

    #[test]
    fn adler32_handles_input_longer_than_one_block() {
        // The modulo runs once per 5552 bytes, so the boundary is worth
        // crossing in a test.
        let long = vec![0xff_u8; 20_000];
        // Computed the slow way, one byte at a time.
        let (mut a, mut b) = (1_u64, 0_u64);
        for byte in &long {
            a = (a + u64::from(*byte)) % 65521;
            b = (b + a) % 65521;
        }
        assert_eq!(adler32(&long), ((b << 16) | a) as u32);
    }

    #[test]
    fn a_stored_block_round_trips() {
        // BFINAL=1, BTYPE=00, then LEN/NLEN and the bytes.
        let mut data = vec![0x01, 0x05, 0x00, 0xfa, 0xff];
        data.extend_from_slice(b"hello");
        assert_eq!(inflate(&data).unwrap(), b"hello");
    }

    #[test]
    fn a_stored_block_with_a_bad_complement_is_refused() {
        let mut data = vec![0x01, 0x05, 0x00, 0x00, 0x00];
        data.extend_from_slice(b"hello");
        let e = inflate(&data).unwrap_err();
        assert!(e.to_string().contains("complement"), "{e}");
    }

    #[test]
    fn a_reserved_block_type_is_refused() {
        // BFINAL=1, BTYPE=11.
        let e = inflate(&[0x07]).unwrap_err();
        assert!(e.to_string().contains("reserved"), "{e}");
    }

    #[test]
    fn truncated_data_is_refused_rather_than_returning_what_it_got() {
        for data in
            [&[][..], &[0x01][..], &[0x01, 0x05, 0x00][..], &[0x01, 0x05, 0x00, 0xfa, 0xff][..]]
        {
            assert!(inflate(data).is_err(), "{data:?}");
        }
    }

    #[test]
    fn a_zlib_header_is_checked() {
        assert!(zlib(&[]).is_err(), "no header at all");
        assert!(zlib(&[0x78]).is_err(), "half a header");
        // Compression method 7 is not DEFLATE.
        let e = zlib(&[0x77, 0x9c, 0x00]).unwrap_err();
        assert!(e.to_string().contains("not DEFLATE"), "{e}");
        // 0x78 0x9d fails the multiple-of-31 check.
        let e = zlib(&[0x78, 0x9d, 0x00]).unwrap_err();
        assert!(e.to_string().contains("header check"), "{e}");
        // FDICT set.
        let e = zlib(&[0x78, 0xbb, 0x00]).unwrap_err();
        assert!(e.to_string().contains("dictionary"), "{e}");
    }

    #[test]
    fn the_fixed_tables_are_valid() {
        let (literals, distances) = fixed_tables();
        assert_eq!(literals.symbols.len(), 288);
        assert_eq!(distances.symbols.len(), 30);
    }

    #[test]
    fn an_over_subscribed_huffman_table_is_refused() {
        // Three one-bit codes cannot exist; two is the maximum.
        assert!(Huffman::new(&[1, 1, 1]).is_err());
        // And a length beyond 15 is outside the format.
        assert!(Huffman::new(&[16]).is_err());
    }

    #[test]
    fn an_incomplete_huffman_table_is_allowed() {
        // A block with a single distance code is legal and real encoders emit
        // it. Rejecting it would refuse valid files.
        assert!(Huffman::new(&[1]).is_ok());
        assert!(Huffman::new(&[0; 30]).is_ok());
    }

    // Real zlib streams, produced by zlib itself at several levels so that
    // each block type is covered: level 0 is stored, level 1 tends to pick the
    // fixed tables, and level 6/9 build dynamic ones. Hand-written DEFLATE
    // test vectors prove only that this decoder agrees with itself.
    /// 360 bytes -> 57 compressed.
    const TEXT_Z: &[u8] = &[
        0x78, 0xda, 0x2b, 0xc9, 0x48, 0x55, 0x28, 0x2c, 0xcd, 0x4c, 0xce, 0x56, 0x48, 0x2a, 0xca,
        0x2f, 0xcf, 0x53, 0x48, 0xcb, 0xaf, 0x50, 0xc8, 0x2a, 0xcd, 0x2d, 0x28, 0x56, 0xc8, 0x2f,
        0x4b, 0x2d, 0x52, 0x28, 0x01, 0x4a, 0xe7, 0x24, 0x56, 0x55, 0x2a, 0xa4, 0xe4, 0xa7, 0xeb,
        0x81, 0x79, 0xa3, 0x8a, 0xc9, 0x52, 0x0c, 0x00, 0x2f, 0xc0, 0x82, 0x39,
    ];
    /// 300 bytes -> 13 compressed.
    const RUN_Z: &[u8] =
        &[0x78, 0xda, 0x73, 0x74, 0x1c, 0x05, 0xc4, 0x02, 0x00, 0xcb, 0x9e, 0x4c, 0x2d];
    /// 35 bytes -> 46 compressed.
    const STORED_Z: &[u8] = &[
        0x78, 0x01, 0x01, 0x23, 0x00, 0xdc, 0xff, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x64, 0x20, 0x62,
        0x6c, 0x6f, 0x63, 0x6b, 0x2c, 0x20, 0x6e, 0x6f, 0x20, 0x63, 0x6f, 0x6d, 0x70, 0x72, 0x65,
        0x73, 0x73, 0x69, 0x6f, 0x6e, 0x20, 0x61, 0x74, 0x20, 0x61, 0x6c, 0x6c, 0xec, 0x6a, 0x0d,
        0x06,
    ];
    /// 12 bytes -> 13 compressed.
    const FIXED_Z: &[u8] =
        &[0x78, 0x01, 0x4b, 0x4c, 0x4a, 0x4e, 0x84, 0x21, 0x00, 0x1d, 0xe0, 0x04, 0x99];
    /// 512 bytes -> 282 compressed.
    const BINARY_Z: &[u8] = &[
        0x78, 0x9c, 0x63, 0x60, 0x64, 0x62, 0x66, 0x61, 0x65, 0x63, 0xe7, 0xe0, 0xe4, 0xe2, 0xe6,
        0xe1, 0xe5, 0xe3, 0x17, 0x10, 0x14, 0x12, 0x16, 0x11, 0x15, 0x13, 0x97, 0x90, 0x94, 0x92,
        0x96, 0x91, 0x95, 0x93, 0x57, 0x50, 0x54, 0x52, 0x56, 0x51, 0x55, 0x53, 0xd7, 0xd0, 0xd4,
        0xd2, 0xd6, 0xd1, 0xd5, 0xd3, 0x37, 0x30, 0x34, 0x32, 0x36, 0x31, 0x35, 0x33, 0xb7, 0xb0,
        0xb4, 0xb2, 0xb6, 0xb1, 0xb5, 0xb3, 0x77, 0x70, 0x74, 0x72, 0x76, 0x71, 0x75, 0x73, 0xf7,
        0xf0, 0xf4, 0xf2, 0xf6, 0xf1, 0xf5, 0xf3, 0x0f, 0x08, 0x0c, 0x0a, 0x0e, 0x09, 0x0d, 0x0b,
        0x8f, 0x88, 0x8c, 0x8a, 0x8e, 0x89, 0x8d, 0x8b, 0x4f, 0x48, 0x4c, 0x4a, 0x4e, 0x49, 0x4d,
        0x4b, 0xcf, 0xc8, 0xcc, 0xca, 0xce, 0xc9, 0xcd, 0xcb, 0x2f, 0x28, 0x2c, 0x2a, 0x2e, 0x29,
        0x2d, 0x2b, 0xaf, 0xa8, 0xac, 0xaa, 0xae, 0xa9, 0xad, 0xab, 0x6f, 0x68, 0x6c, 0x6a, 0x6e,
        0x69, 0x6d, 0x6b, 0xef, 0xe8, 0xec, 0xea, 0xee, 0xe9, 0xed, 0xeb, 0x9f, 0x30, 0x71, 0xd2,
        0xe4, 0x29, 0x53, 0xa7, 0x4d, 0x9f, 0x31, 0x73, 0xd6, 0xec, 0x39, 0x73, 0xe7, 0xcd, 0x5f,
        0xb0, 0x70, 0xd1, 0xe2, 0x25, 0x4b, 0x97, 0x2d, 0x5f, 0xb1, 0x72, 0xd5, 0xea, 0x35, 0x6b,
        0xd7, 0xad, 0xdf, 0xb0, 0x71, 0xd3, 0xe6, 0x2d, 0x5b, 0xb7, 0x6d, 0xdf, 0xb1, 0x73, 0xd7,
        0xee, 0x3d, 0x7b, 0xf7, 0xed, 0x3f, 0x70, 0xf0, 0xd0, 0xe1, 0x23, 0x47, 0x8f, 0x1d, 0x3f,
        0x71, 0xf2, 0xd4, 0xe9, 0x33, 0x67, 0xcf, 0x9d, 0xbf, 0x70, 0xf1, 0xd2, 0xe5, 0x2b, 0x57,
        0xaf, 0x5d, 0xbf, 0x71, 0xf3, 0xd6, 0xed, 0x3b, 0x77, 0xef, 0xdd, 0x7f, 0xf0, 0xf0, 0xd1,
        0xe3, 0x27, 0x4f, 0x9f, 0x3d, 0x7f, 0xf1, 0xf2, 0xd5, 0xeb, 0x37, 0x6f, 0xdf, 0xbd, 0xff,
        0xf0, 0xf1, 0xd3, 0xe7, 0x2f, 0x5f, 0xbf, 0x7d, 0xff, 0xf1, 0xf3, 0xd7, 0xef, 0x3f, 0x7f,
        0xff, 0xfd, 0x67, 0x18, 0xe1, 0xfe, 0x07, 0x00, 0xe3, 0x6c, 0xff, 0x01,
    ];

    #[test]
    fn real_zlib_streams_decompress() {
        let text: Vec<u8> = b"the quick brown fox jumps over the lazy dog. ".repeat(8);
        assert_eq!(zlib(TEXT_Z).unwrap(), text, "dynamic Huffman");

        assert_eq!(zlib(RUN_Z).unwrap(), vec![b'A'; 300], "overlapping back-references");

        assert_eq!(
            zlib(STORED_Z).unwrap(),
            b"stored block, no compression at all",
            "a stored block"
        );

        assert_eq!(zlib(FIXED_Z).unwrap(), b"abcabcabcabc", "the fixed tables");

        let binary: Vec<u8> = (0..=255).chain(0..=255).collect();
        assert_eq!(zlib(BINARY_Z).unwrap(), binary, "every byte value");
    }

    #[test]
    fn a_run_of_one_byte_exercises_an_overlapping_copy() {
        // Distance 1, length 300 is how DEFLATE writes a run. A block copy
        // would read stale bytes; copying one at a time is why this works.
        let out = zlib(RUN_Z).unwrap();
        assert_eq!(out.len(), 300);
        assert!(out.iter().all(|b| *b == b'A'), "the run came out wrong");
    }

    #[test]
    fn a_corrupted_stream_fails_the_checksum_rather_than_returning_wrong_pixels() {
        // A PNG whose pixels are subtly wrong is far harder to diagnose from
        // the image than from a message here.
        let mut corrupt = TEXT_Z.to_vec();
        let middle = corrupt.len() / 2;
        corrupt[middle] ^= 0x01;
        match zlib(&corrupt) {
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("checksum")
                        || msg.contains("Huffman")
                        || msg.contains("back-reference")
                        || msg.contains("ended"),
                    "{msg}"
                );
            }
            Ok(out) => panic!("a corrupted stream decompressed to {} bytes", out.len()),
        }
    }

    #[test]
    fn no_input_however_malformed_panics() {
        // This is the code that walks over attacker-controlled compressed data.
        // A deterministic sweep, so a failure is reproducible: every result must
        // be an Ok or an Err, never a panic and never more than the cap.
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for case in 0..2_000 {
            let len = (next() % 64) as usize + 1;
            let mut data: Vec<u8> = (0..len).map(|_| (next() % 256) as u8).collect();
            // Half the cases get a valid zlib header, so the sweep reaches the
            // block decoder rather than bouncing off the header check.
            if case % 2 == 0 {
                data[0] = 0x78;
                if len > 1 {
                    data[1] = 0x9c;
                }
            }
            if let Ok(out) = zlib(&data) {
                assert!(out.len() <= MAX_OUTPUT);
            }
            if let Ok(out) = inflate(&data) {
                assert!(out.len() <= MAX_OUTPUT);
            }
        }
    }

    #[test]
    fn truncating_a_real_stream_at_every_length_never_panics() {
        for cut in 0..TEXT_Z.len() {
            let _ = zlib(&TEXT_Z[..cut]);
        }
        for cut in 0..BINARY_Z.len() {
            let _ = zlib(&BINARY_Z[..cut]);
        }
    }
}
