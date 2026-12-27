// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Decoding an image into pixels.
//!
//! PNG only, deliberately — see below. Everything comes out as 8-bit RGBA,
//! because that is what the RHI's [`mua_rhi::TextureFormat::Rgba8Unorm`]
//! wants and converting once at load beats converting per draw.
//!
//! # Why PNG and not JPEG
//!
//! PNG is what glTF files actually carry for base-colour and normal maps, and
//! it is lossless, which matters for a normal map in a way it does not for a
//! photograph. It is also *decodable in a few hundred lines* on top of
//! [`crate::inflate`].
//!
//! JPEG is a different proposition: Huffman-coded DCT blocks, chroma
//! subsampling, progressive scans, and four common flavours of colour
//! transform. A correct decoder is thousands of lines, and a subtly incorrect
//! one produces an image that looks fine until it does not. It is not written
//! here, and the error says so rather than reporting "unknown format".
//!
//! # What is supported
//!
//! | PNG feature | Status |
//! |---|---|
//! | Colour types 0, 2, 3, 4, 6 (grey, RGB, palette, grey+alpha, RGBA) | yes |
//! | Bit depths 8 and 16 | yes — 16 is reduced to 8 |
//! | Bit depths 1, 2, 4 | yes, for greyscale and palette |
//! | Filters: none, sub, up, average, Paeth | yes |
//! | `tRNS` transparency for palette and greyscale | yes |
//! | Interlacing (Adam7) | **no** — refused with a message |
//! | 16-bit precision, gamma, ICC profiles | ignored |

use crate::error::AssetError;
use crate::inflate;
use crate::mesh::{Image, ImageSource};

/// An 8-bit RGBA image in memory.
#[derive(Clone, PartialEq, Eq)]
pub struct Texture {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 4` bytes, row-major from the top-left.
    ///
    /// Top-left because that is PNG's order and the engine's
    /// ([ADR-0010](https://github.com/MUAEngine/docs/blob/main/adr/0010-configurable-backend-matrix.md)
    /// adopted Vulkan's conventions), so nothing flips.
    pub pixels: Vec<u8>,
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Printing a megabyte of pixels into a test failure helps nobody.
        f.debug_struct("Texture")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pixels", &format_args!("{} bytes", self.pixels.len()))
            .finish()
    }
}

impl Texture {
    /// A solid-colour texture. Useful as a stand-in for one that failed to
    /// load.
    #[must_use]
    pub fn solid(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let count = width as usize * height as usize;
        Self { width, height, pixels: rgba.iter().copied().cycle().take(count * 4).collect() }
    }

    /// The pixel at `(x, y)`, or `None` if it is outside the image.
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = (y as usize * self.width as usize + x as usize) * 4;
        Some([self.pixels[i], self.pixels[i + 1], self.pixels[i + 2], self.pixels[i + 3]])
    }

    /// Checks internal consistency. Returns the first problem, or `None`.
    #[must_use]
    pub fn validate(&self) -> Option<String> {
        let expected = self.width as usize * self.height as usize * 4;
        if self.pixels.len() != expected {
            return Some(format!(
                "{}x{} needs {expected} bytes, has {}",
                self.width,
                self.height,
                self.pixels.len()
            ));
        }
        None
    }
}

fn bad(detail: impl Into<String>) -> AssetError {
    AssetError::BadImage { detail: detail.into() }
}

/// The largest image this will decode.
///
/// A PNG header is eight bytes and can claim 4 billion pixels on a side. The
/// allocation that implies is the attack, not the decoding.
const MAX_PIXELS: u64 = 64 * 1024 * 1024;

const PNG_MAGIC: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

/// Decodes an image from its bytes, choosing the format by content.
///
/// # Errors
///
/// Returns an error for a format that is not supported, naming it, or for a
/// malformed file.
pub fn decode(bytes: &[u8]) -> Result<Texture, AssetError> {
    if bytes.starts_with(&PNG_MAGIC) {
        return decode_png(bytes);
    }
    // Named rather than reported as "unknown", because "this is a JPEG and
    // JPEG is not supported" is actionable and "unknown format" is not.
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return Err(bad("this is a JPEG; only PNG is decoded — re-export the texture as PNG"));
    }
    if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        return Err(bad("this is a WebP; only PNG is decoded"));
    }
    if bytes.starts_with(b"\xabKTX") {
        return Err(bad("this is a KTX container; only PNG is decoded"));
    }
    if bytes.starts_with(b"DDS ") {
        return Err(bad("this is a DDS container; only PNG is decoded"));
    }
    Err(bad("not a PNG — the file does not start with any image signature this knows"))
}

/// Reads and decodes an [`Image`] an importer produced.
///
/// `base` is the directory a [`ImageSource::Path`] is relative to — the folder
/// the model was loaded from.
///
/// # Errors
///
/// Returns an error when the file cannot be read or decoded.
pub fn decode_image(image: &Image, base: &std::path::Path) -> Result<Texture, AssetError> {
    match &image.source {
        ImageSource::Embedded(bytes) => decode(bytes),
        ImageSource::Path(path) => {
            let bytes = std::fs::read(base.join(path))?;
            decode(&bytes)
        }
    }
}

struct Header {
    width: u32,
    height: u32,
    bit_depth: u8,
    colour_type: u8,
}

impl Header {
    /// How many samples each pixel has in the file.
    fn channels(&self) -> usize {
        match self.colour_type {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            _ => 4,
        }
    }

    /// Bits per pixel as stored.
    fn bits_per_pixel(&self) -> usize {
        self.channels() * self.bit_depth as usize
    }

    /// Bytes per row, rounded up — a row of 1-bit pixels is padded to a byte.
    fn row_bytes(&self) -> usize {
        (self.width as usize * self.bits_per_pixel()).div_ceil(8)
    }
}

fn decode_png(bytes: &[u8]) -> Result<Texture, AssetError> {
    let mut at = PNG_MAGIC.len();
    let mut header: Option<Header> = None;
    let mut palette: Vec<[u8; 4]> = Vec::new();
    let mut transparency: Vec<u8> = Vec::new();
    let mut compressed: Vec<u8> = Vec::new();

    while at + 8 <= bytes.len() {
        let length =
            u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]) as usize;
        let kind = &bytes[at + 4..at + 8];
        let start = at + 8;
        let end = start
            .checked_add(length)
            .filter(|e| *e + 4 <= bytes.len())
            .ok_or_else(|| bad("a chunk runs past the end of the file"))?;
        let data = &bytes[start..end];

        match kind {
            b"IHDR" => {
                if data.len() < 13 {
                    return Err(bad("the IHDR chunk is too short"));
                }
                let width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                let bit_depth = data[8];
                let colour_type = data[9];
                let interlace = data[12];

                if width == 0 || height == 0 {
                    return Err(bad("the image has a zero dimension"));
                }
                if u64::from(width) * u64::from(height) > MAX_PIXELS {
                    // The header is eight bytes and can claim four billion
                    // pixels a side; the allocation is the attack.
                    return Err(bad(format!("{width}x{height} is larger than this will decode")));
                }
                if interlace != 0 {
                    // Adam7 is seven passes with their own sizes and filters.
                    // Refused by name, because "the image came out scrambled"
                    // is a much worse answer.
                    return Err(bad("the PNG is interlaced (Adam7), which is not supported"));
                }
                if !matches!(colour_type, 0 | 2 | 3 | 4 | 6) {
                    return Err(bad(format!("colour type {colour_type} does not exist")));
                }
                let valid_depth = match colour_type {
                    0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
                    3 => matches!(bit_depth, 1 | 2 | 4 | 8),
                    _ => matches!(bit_depth, 8 | 16),
                };
                if !valid_depth {
                    return Err(bad(format!(
                        "bit depth {bit_depth} is not valid for colour type {colour_type}"
                    )));
                }
                header = Some(Header { width, height, bit_depth, colour_type });
            }
            b"PLTE" => {
                if data.len() % 3 != 0 {
                    return Err(bad("the palette length is not a multiple of 3"));
                }
                palette = data.chunks_exact(3).map(|c| [c[0], c[1], c[2], 255]).collect();
            }
            b"tRNS" => transparency = data.to_vec(),
            // Several IDAT chunks are one compressed stream, split arbitrarily.
            b"IDAT" => compressed.extend_from_slice(data),
            b"IEND" => break,
            // Ancillary chunks — gamma, colour profiles, text — are ignored.
            _ => {}
        }
        // 4 bytes of CRC follow each chunk. Not verified: zlib's Adler-32
        // already catches corrupt pixel data, and a bad CRC on an ancillary
        // chunk is not worth refusing a usable image over.
        at = end + 4;
    }

    let header = header.ok_or_else(|| bad("the PNG has no IHDR chunk"))?;
    if compressed.is_empty() {
        return Err(bad("the PNG has no image data"));
    }
    if header.colour_type == 3 && palette.is_empty() {
        return Err(bad("a palette image with no palette"));
    }

    // Apply tRNS to the palette: it is a list of alpha values, shorter than the
    // palette when the later entries are opaque.
    if header.colour_type == 3 {
        for (entry, alpha) in palette.iter_mut().zip(transparency.iter()) {
            entry[3] = *alpha;
        }
    }

    let raw = inflate::zlib(&compressed)?;
    let rows = unfilter(&header, &raw)?;
    to_rgba(&header, &rows, &palette, &transparency)
}

/// Reverses the per-row filters, returning the raw sample bytes.
///
/// Each row is prefixed with a filter byte, and every filter refers to the
/// *reconstructed* bytes to the left and above — which is why this has to run
/// before anything looks at a pixel.
fn unfilter(header: &Header, raw: &[u8]) -> Result<Vec<u8>, AssetError> {
    let row_bytes = header.row_bytes();
    let height = header.height as usize;
    let stride = row_bytes + 1;
    if raw.len() < stride * height {
        return Err(bad(format!(
            "the image data is {} bytes; {}x{} needs {}",
            raw.len(),
            header.width,
            header.height,
            stride * height
        )));
    }
    // The filter works on whole bytes: for a bit depth under 8 the "previous
    // pixel" is one byte back, not one sample.
    let step = (header.bits_per_pixel() / 8).max(1);

    let mut out = vec![0_u8; row_bytes * height];
    for y in 0..height {
        let filter = raw[y * stride];
        let line = &raw[y * stride + 1..y * stride + 1 + row_bytes];
        for x in 0..row_bytes {
            let left = if x >= step { out[y * row_bytes + x - step] } else { 0 };
            let up = if y > 0 { out[(y - 1) * row_bytes + x] } else { 0 };
            let up_left = if y > 0 && x >= step { out[(y - 1) * row_bytes + x - step] } else { 0 };
            let value = match filter {
                0 => line[x],
                1 => line[x].wrapping_add(left),
                2 => line[x].wrapping_add(up),
                // Average uses a 9-bit sum, so it is computed in u16 and then
                // halved — doing it in u8 wraps and corrupts the row.
                3 => line[x].wrapping_add(((u16::from(left) + u16::from(up)) / 2) as u8),
                4 => line[x].wrapping_add(paeth(left, up, up_left)),
                other => {
                    return Err(bad(format!("row {y} uses filter {other}, which does not exist")))
                }
            };
            out[y * row_bytes + x] = value;
        }
    }
    Ok(out)
}

/// PNG's Paeth predictor: whichever of left, up or up-left is closest to their
/// linear estimate.
fn paeth(left: u8, up: u8, up_left: u8) -> u8 {
    let p = i32::from(left) + i32::from(up) - i32::from(up_left);
    let pa = (p - i32::from(left)).abs();
    let pb = (p - i32::from(up)).abs();
    let pc = (p - i32::from(up_left)).abs();
    // The tie-breaking order is part of the specification, not a detail: left
    // wins over up, and up over up-left.
    if pa <= pb && pa <= pc {
        left
    } else if pb <= pc {
        up
    } else {
        up_left
    }
}

/// Expands the raw samples into 8-bit RGBA.
fn to_rgba(
    header: &Header,
    rows: &[u8],
    palette: &[[u8; 4]],
    transparency: &[u8],
) -> Result<Texture, AssetError> {
    let width = header.width as usize;
    let height = header.height as usize;
    let row_bytes = header.row_bytes();
    let mut pixels = vec![0_u8; width * height * 4];

    // A greyscale or RGB image may declare one sample value as transparent.
    let transparent_grey = if header.colour_type == 0 && transparency.len() >= 2 {
        Some(u16::from_be_bytes([transparency[0], transparency[1]]))
    } else {
        None
    };
    let transparent_rgb = if header.colour_type == 2 && transparency.len() >= 6 {
        Some([
            u16::from_be_bytes([transparency[0], transparency[1]]),
            u16::from_be_bytes([transparency[2], transparency[3]]),
            u16::from_be_bytes([transparency[4], transparency[5]]),
        ])
    } else {
        None
    };

    for y in 0..height {
        let row = &rows[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..width {
            let out = (y * width + x) * 4;
            let rgba: [u8; 4] = match header.colour_type {
                3 => {
                    let index = sample(row, x, header.bit_depth, 1, 0) as usize;
                    *palette.get(index).ok_or_else(|| {
                        bad(format!("a pixel uses palette entry {index} of {}", palette.len()))
                    })?
                }
                0 => {
                    let raw = sample(row, x, header.bit_depth, 1, 0);
                    let grey = scale(raw, header.bit_depth);
                    let alpha = if transparent_grey == Some(raw) { 0 } else { 255 };
                    [grey, grey, grey, alpha]
                }
                4 => {
                    let grey = scale(sample(row, x, header.bit_depth, 2, 0), header.bit_depth);
                    let alpha = scale(sample(row, x, header.bit_depth, 2, 1), header.bit_depth);
                    [grey, grey, grey, alpha]
                }
                2 => {
                    let r = sample(row, x, header.bit_depth, 3, 0);
                    let g = sample(row, x, header.bit_depth, 3, 1);
                    let b = sample(row, x, header.bit_depth, 3, 2);
                    let alpha = if transparent_rgb == Some([r, g, b]) { 0 } else { 255 };
                    [
                        scale(r, header.bit_depth),
                        scale(g, header.bit_depth),
                        scale(b, header.bit_depth),
                        alpha,
                    ]
                }
                _ => [
                    scale(sample(row, x, header.bit_depth, 4, 0), header.bit_depth),
                    scale(sample(row, x, header.bit_depth, 4, 1), header.bit_depth),
                    scale(sample(row, x, header.bit_depth, 4, 2), header.bit_depth),
                    scale(sample(row, x, header.bit_depth, 4, 3), header.bit_depth),
                ],
            };
            pixels[out..out + 4].copy_from_slice(&rgba);
        }
    }

    Ok(Texture { width: header.width, height: header.height, pixels })
}

/// Reads one sample out of a row, at any bit depth.
fn sample(row: &[u8], x: usize, bit_depth: u8, channels: usize, channel: usize) -> u16 {
    match bit_depth {
        16 => {
            let at = (x * channels + channel) * 2;
            row.get(at..at + 2).map_or(0, |b| u16::from_be_bytes([b[0], b[1]]))
        }
        8 => u16::from(row.get(x * channels + channel).copied().unwrap_or(0)),
        depth => {
            // Sub-byte samples are packed most-significant-first, and only
            // greyscale and palette images have them, so `channels` is 1.
            let per_byte = 8 / depth as usize;
            let byte = row.get(x / per_byte).copied().unwrap_or(0);
            let shift = 8 - depth as usize * (x % per_byte + 1);
            let mask = (1_u16 << depth) - 1;
            (u16::from(byte) >> shift) & mask
        }
    }
}

/// Scales a sample of any depth to 8 bits.
///
/// By multiplication rather than a shift: 4-bit `0b1111` must become 255, and
/// `value << 4` gives 240 — a white that is not quite white.
fn scale(value: u16, bit_depth: u8) -> u8 {
    match bit_depth {
        16 => (value >> 8) as u8,
        8 => value as u8,
        depth => {
            let max = (1_u32 << depth) - 1;
            ((u32::from(value) * 255 + max / 2) / max) as u8
        }
    }
}
