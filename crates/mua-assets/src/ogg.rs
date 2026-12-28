// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The Ogg container: pages in, packets out.
//!
//! Ogg is framing and nothing else. It says where a packet starts and ends,
//! which logical stream it belongs to, and how far through the stream it sits.
//! What the packets *mean* is the codec's business — Vorbis, Opus and FLAC all
//! arrive in these pages, and none of that belongs here.
//!
//! Separating the two is the whole reason this is its own module: a container
//! bug and a codec bug look identical from the outside, and the only way to
//! tell them apart is to be able to test one without the other.
//!
//! Reference: RFC 3533, *The Ogg Encapsulation Format Version 0*.
//!
//! # What it does
//!
//! Walks pages, verifies each one's CRC, and reassembles packets across the
//! segment table — including packets that span pages, which is the case a
//! naive reader gets wrong and which happens constantly, because a Vorbis
//! setup header is routinely larger than a page.
//!
//! # What it does not
//!
//! Decode anything. A packet comes out as bytes.

use crate::error::AssetError;

/// The size of a page's fixed header, before the segment table.
const HEADER_SIZE: usize = 27;

/// `OggS`, the page capture pattern.
const MAGIC: &[u8; 4] = b"OggS";

/// One packet, reassembled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    /// The packet's bytes, with the segmentation removed.
    pub data: Vec<u8>,
    /// The serial number of the logical stream it belongs to.
    pub stream: u32,
    /// The granule position of the page this packet *finished* on.
    ///
    /// For Vorbis this is a sample count, which is how a seek knows where it
    /// landed. `-1` means the page completed no packet.
    pub granule: i64,
    /// Whether this was the last packet of the logical stream.
    pub last: bool,
}

/// One page's header, parsed.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PageHeader {
    continued: bool,
    last: bool,
    granule: i64,
    stream: u32,
    sequence: u32,
    segments: Vec<u8>,
    /// Where the page's payload starts, and how long it is.
    body: (usize, usize),
    /// One past the end of the whole page.
    end: usize,
}

/// Reassembles every packet in an Ogg bitstream.
///
/// # Errors
///
/// [`AssetError::BadAudio`] when the bytes are not Ogg, a page is truncated,
/// or a page's checksum does not match — a corrupt page would otherwise reach
/// a codec as plausible-looking nonsense.
pub fn packets(bytes: &[u8]) -> Result<Vec<Packet>, AssetError> {
    let bad = |detail: String| AssetError::BadAudio { detail };

    if bytes.len() < HEADER_SIZE || &bytes[0..4] != MAGIC {
        return Err(bad("not an Ogg bitstream: it does not start with 'OggS'".to_owned()));
    }

    let mut out = Vec::new();
    // One partial packet per logical stream. Two streams interleaved — audio
    // and video in one file — each carry their own, and mixing them would
    // splice one codec's bytes into another's packet.
    let mut pending: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut offset = 0_usize;

    while offset + HEADER_SIZE <= bytes.len() {
        let page = parse_page(bytes, offset)?;
        let (body_start, body_len) = page.body;
        let body = &bytes[body_start..body_start + body_len];

        // The segment table is the packet boundaries: a segment of 255 means
        // "this packet continues", and anything less ends it. A packet whose
        // length is an exact multiple of 255 therefore ends with a zero-length
        // segment, which is the detail that makes a naive reader merge two
        // packets into one.
        let mut at = 0_usize;
        let mut packet: Vec<u8> = if page.continued {
            // Carried over from the previous page of this stream. A
            // continuation with nothing to continue is a stream that began
            // mid-file; starting a fresh packet loses less than refusing.
            take_pending(&mut pending, page.stream)
        } else {
            Vec::new()
        };

        for segment in &page.segments {
            let length = *segment as usize;
            packet.extend_from_slice(&body[at..at + length]);
            at += length;
            if length < 255 {
                out.push(Packet {
                    data: std::mem::take(&mut packet),
                    stream: page.stream,
                    granule: page.granule,
                    last: page.last,
                });
            }
        }

        // Whatever is left spans into the next page.
        if !packet.is_empty() || page.segments.last() == Some(&255) {
            pending.push((page.stream, packet));
        }
        offset = page.end;
    }

    Ok(out)
}

/// Removes and returns a stream's partial packet.
fn take_pending(pending: &mut Vec<(u32, Vec<u8>)>, stream: u32) -> Vec<u8> {
    if let Some(index) = pending.iter().position(|(s, _)| *s == stream) {
        return pending.swap_remove(index).1;
    }
    Vec::new()
}

/// Parses one page header and checks its CRC.
fn parse_page(bytes: &[u8], offset: usize) -> Result<PageHeader, AssetError> {
    let bad = |detail: String| AssetError::BadAudio { detail };

    if offset + HEADER_SIZE > bytes.len() || &bytes[offset..offset + 4] != MAGIC {
        return Err(bad(format!("no page header at byte {offset}")));
    }
    let version = bytes[offset + 4];
    if version != 0 {
        return Err(bad(format!("Ogg version {version}; only version 0 is specified")));
    }
    let flags = bytes[offset + 5];
    let granule = i64::from_le_bytes(
        bytes[offset + 6..offset + 14].try_into().map_err(|_| bad("truncated page".to_owned()))?,
    );
    let stream = u32::from_le_bytes(
        bytes[offset + 14..offset + 18].try_into().map_err(|_| bad("truncated page".to_owned()))?,
    );
    let sequence = u32::from_le_bytes(
        bytes[offset + 18..offset + 22].try_into().map_err(|_| bad("truncated page".to_owned()))?,
    );
    let stored_crc = u32::from_le_bytes(
        bytes[offset + 22..offset + 26].try_into().map_err(|_| bad("truncated page".to_owned()))?,
    );
    let count = bytes[offset + 26] as usize;

    let table_start = offset + HEADER_SIZE;
    let body_start = table_start + count;
    if body_start > bytes.len() {
        return Err(bad("a page's segment table runs past the end of the file".to_owned()));
    }
    let segments = bytes[table_start..body_start].to_vec();
    let body_len: usize = segments.iter().map(|s| *s as usize).sum();
    let end = body_start + body_len;
    if end > bytes.len() {
        return Err(bad(format!(
            "page {sequence} claims {body_len} bytes of payload and the file has {}",
            bytes.len() - body_start
        )));
    }

    // The checksum covers the whole page with the checksum field zeroed. It is
    // the only thing standing between a corrupt page and a codec treating
    // noise as audio.
    let computed = crc32(&bytes[offset..end], 22);
    if computed != stored_crc {
        return Err(bad(format!(
            "page {sequence} fails its checksum: stored {stored_crc:#010x}, computed {computed:#010x}"
        )));
    }

    Ok(PageHeader {
        continued: flags & 0x01 != 0,
        // Bit 0x02 marks the first page of a logical stream. Nothing here
        // needs it: a packet is reassembled the same way whether or not its
        // page opens the stream, and a field nobody reads is a field that
        // drifts.
        last: flags & 0x04 != 0,
        granule,
        stream,
        sequence,
        segments,
        body: (body_start, body_len),
        end,
    })
}

/// Ogg's CRC-32: polynomial `0x04C11DB7`, no reflection, zero initial value
/// and no final inversion.
///
/// Not the zlib CRC, which is reflected and inverted at both ends. They
/// produce different numbers for the same bytes, and reaching for the familiar
/// one makes every page fail its checksum.
///
/// `skip` is the offset of the four checksum bytes, which are treated as zero.
fn crc32(page: &[u8], skip: usize) -> u32 {
    let mut crc = 0_u32;
    for (i, byte) in page.iter().enumerate() {
        let byte = if i >= skip && i < skip + 4 { 0 } else { *byte };
        let index = ((crc >> 24) as u8) ^ byte;
        crc = (crc << 8) ^ CRC_TABLE[index as usize];
    }
    crc
}

/// The CRC table, built once at compile time.
const CRC_TABLE: [u32; 256] = {
    let mut table = [0_u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut value = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 0x8000_0000 != 0 { (value << 1) ^ 0x04C1_1DB7 } else { value << 1 };
            bit += 1;
        }
        table[i] = value;
        i += 1;
    }
    table
};

/// Computes the checksum a page should carry, for a writer or a test.
#[must_use]
pub fn page_checksum(page: &[u8]) -> u32 {
    crc32(page, 22)
}

/// Whether a bitstream looks like Ogg.
#[must_use]
pub fn is_ogg(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[0..4] == MAGIC
}

/// The first packet's codec, by the signature it carries.
///
/// Named rather than guessed: "an Ogg file" says nothing about what is in it,
/// and reporting "Vorbis is not decoded yet" is more use than "unsupported".
#[must_use]
pub fn codec_name(first_packet: &[u8]) -> &'static str {
    if first_packet.len() >= 7 && &first_packet[1..7] == b"vorbis" {
        "Vorbis"
    } else if first_packet.len() >= 8 && &first_packet[0..8] == b"OpusHead" {
        "Opus"
    } else if first_packet.len() >= 5 && &first_packet[0..5] == b"\x7fFLAC" {
        "FLAC"
    } else if first_packet.len() >= 8 && &first_packet[0..8] == b"\x80theora" {
        "Theora"
    } else {
        "unknown"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds one page: the header, the segment table, the body, and a
    /// checksum over all of it.
    fn page(stream: u32, sequence: u32, granule: i64, flags: u8, packets: &[&[u8]]) -> Vec<u8> {
        let mut segments = Vec::new();
        let mut body = Vec::new();
        for packet in packets {
            let mut left = packet.len();
            loop {
                let take = left.min(255);
                segments.push(take as u8);
                left -= take;
                if take < 255 {
                    break;
                }
            }
            body.extend_from_slice(packet);
        }

        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(0);
        out.push(flags);
        out.extend_from_slice(&granule.to_le_bytes());
        out.extend_from_slice(&stream.to_le_bytes());
        out.extend_from_slice(&sequence.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]); // checksum, filled in below
        out.push(segments.len() as u8);
        out.extend_from_slice(&segments);
        out.extend_from_slice(&body);

        let crc = page_checksum(&out);
        out[22..26].copy_from_slice(&crc.to_le_bytes());
        out
    }

    #[test]
    fn one_page_of_one_packet_round_trips() {
        let bytes = page(7, 0, 1024, 0x02, &[b"hello ogg"]);
        let packets = packets(&bytes).expect("parses");
        assert_eq!(packets.len(), 1);
        assert_eq!(packets[0].data, b"hello ogg");
        assert_eq!(packets[0].stream, 7);
        assert_eq!(packets[0].granule, 1024);
    }

    #[test]
    fn several_packets_in_one_page_stay_separate() {
        let bytes = page(1, 0, 0, 0, &[b"one", b"two", b"three"]);
        let packets = packets(&bytes).expect("parses");
        assert_eq!(packets.len(), 3);
        assert_eq!(packets[1].data, b"two");
    }

    #[test]
    fn a_packet_spanning_two_pages_is_rejoined() {
        // The case a naive reader gets wrong, and the case that happens
        // constantly: a Vorbis setup header is routinely larger than a page.
        let long: Vec<u8> = (0..600).map(|i| (i % 251) as u8).collect();

        // 600 bytes is 255 + 255 + 90, so the first page carries two full
        // segments and the continuation carries the rest.
        // Built by hand: the helper ends every packet, and this one must not
        // end — its last segment is 255, which is what says "continues".
        let first = page_with_segments(3, 0, -1, 0x02, &[255, 255], &long[..510]);
        let second = page_with_segments(3, 1, 999, 0x01, &[90], &long[510..]);

        let mut bytes = first;
        bytes.extend_from_slice(&second);

        let packets = packets(&bytes).expect("parses");
        assert_eq!(packets.len(), 1, "one packet, not two");
        assert_eq!(packets[0].data, long);
        assert_eq!(packets[0].granule, 999, "the granule of the page it finished on");
    }

    /// A page with an explicit segment table, for cases the packet-splitting
    /// helper cannot express.
    fn page_with_segments(
        stream: u32,
        sequence: u32,
        granule: i64,
        flags: u8,
        segments: &[u8],
        body: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.push(0);
        out.push(flags);
        out.extend_from_slice(&granule.to_le_bytes());
        out.extend_from_slice(&stream.to_le_bytes());
        out.extend_from_slice(&sequence.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.push(segments.len() as u8);
        out.extend_from_slice(segments);
        out.extend_from_slice(body);
        let crc = page_checksum(&out);
        out[22..26].copy_from_slice(&crc.to_le_bytes());
        out
    }

    #[test]
    fn a_packet_that_is_a_multiple_of_255_ends_with_a_zero_segment() {
        // 255 bytes is segments [255, 0]: without the trailing zero a reader
        // merges this packet with the next one.
        let exact = vec![0xAB_u8; 255];
        let bytes = page(1, 0, 0, 0, &[&exact, b"next"]);
        let packets = packets(&bytes).expect("parses");
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].data.len(), 255);
        assert_eq!(packets[1].data, b"next");
    }

    #[test]
    fn two_interleaved_streams_do_not_splice_into_each_other() {
        // One file, two logical streams. Mixing their partial packets puts one
        // codec's bytes inside another's packet.
        let a: Vec<u8> = vec![1; 300];
        let b: Vec<u8> = vec![2; 300];
        let mut bytes = page_with_segments(10, 0, -1, 0x02, &[255], &a[..255]);
        bytes.extend_from_slice(&page_with_segments(20, 0, -1, 0x02, &[255], &b[..255]));
        bytes.extend_from_slice(&page_with_segments(10, 1, 100, 0x01, &[45], &a[255..]));
        bytes.extend_from_slice(&page_with_segments(20, 1, 200, 0x01, &[45], &b[255..]));

        let packets = packets(&bytes).expect("parses");
        assert_eq!(packets.len(), 2);
        let first = packets.iter().find(|p| p.stream == 10).expect("stream 10");
        assert!(first.data.iter().all(|v| *v == 1), "stream 10 got stream 20's bytes");
        assert_eq!(first.data.len(), 300);
    }

    #[test]
    fn a_corrupt_page_fails_its_checksum_rather_than_reaching_a_codec() {
        let mut bytes = page(1, 0, 0, 0x02, &[b"audio data here"]);
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        match packets(&bytes) {
            Err(AssetError::BadAudio { detail }) => {
                assert!(detail.contains("checksum"), "{detail}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_checksum_is_oggs_and_not_zlibs() {
        // They differ for the same bytes, and reaching for the familiar one
        // makes every page in every file fail.
        let bytes = page(1, 0, 0, 0x02, &[b"x"]);
        assert!(packets(&bytes).is_ok());
        // A known property of this CRC: all-zero input gives zero.
        assert_eq!(crc32(&[0; 16], 99), 0);
        assert_ne!(crc32(b"123456789", 99), 0xCBF4_3926, "that is the reflected CRC");
    }

    #[test]
    fn a_truncated_page_is_refused_with_what_it_claimed() {
        let bytes = page(1, 0, 0, 0x02, &[b"some data"]);
        let cut = &bytes[..bytes.len() - 3];
        match packets(cut) {
            Err(AssetError::BadAudio { detail }) => assert!(detail.contains("payload"), "{detail}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn something_that_is_not_ogg_says_so() {
        assert!(packets(b"RIFF....WAVEfmt ").is_err());
        assert!(packets(&[]).is_err());
        assert!(!is_ogg(b"RIFF"));
        assert!(is_ogg(b"OggS and more"));
    }

    #[test]
    fn the_codec_is_named_rather_than_guessed() {
        // "Vorbis is not decoded yet" is more use than "unsupported".
        assert_eq!(codec_name(b"\x01vorbis....."), "Vorbis");
        assert_eq!(codec_name(b"OpusHead...."), "Opus");
        assert_eq!(codec_name(b"\x7fFLAC..."), "FLAC");
        assert_eq!(codec_name(b"nonsense"), "unknown");
        assert_eq!(codec_name(b""), "unknown");
    }

    #[test]
    fn an_unknown_ogg_version_is_refused() {
        let mut bytes = page(1, 0, 0, 0x02, &[b"x"]);
        bytes[4] = 9;
        let crc = page_checksum(&bytes);
        bytes[22..26].copy_from_slice(&crc.to_le_bytes());
        assert!(packets(&bytes).is_err());
    }

    #[test]
    fn the_last_page_is_marked() {
        let bytes = page(1, 3, 4096, 0x04, &[b"final"]);
        let packets = packets(&bytes).expect("parses");
        assert!(packets[0].last);
    }
}
