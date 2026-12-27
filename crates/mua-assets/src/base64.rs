// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Base64, for glTF's `data:` URIs.
//!
//! Only decoding: nothing in this engine writes a base64 asset.

/// Decodes standard base64 (RFC 4648), with or without padding.
///
/// Returns `None` for anything malformed. Whitespace is skipped, because
/// exporters wrap long `data:` URIs across lines and a strict reader would
/// reject files that work everywhere else.
#[must_use]
pub fn decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut quad = [0_u8; 4];
    let mut have = 0;
    let mut padding = 0;

    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                padding += 1;
                if padding > 2 {
                    return None;
                }
                0
            }
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return None,
        };
        // A character after padding has begun means the padding was not at the
        // end, which is malformed rather than merely odd.
        if padding > 0 && byte != b'=' {
            return None;
        }
        quad[have] = value;
        have += 1;
        if have == 4 {
            let n = (u32::from(quad[0]) << 18)
                | (u32::from(quad[1]) << 12)
                | (u32::from(quad[2]) << 6)
                | u32::from(quad[3]);
            out.push((n >> 16) as u8);
            out.push((n >> 8) as u8);
            out.push(n as u8);
            have = 0;
        }
    }

    // Trailing group without padding: 2 characters carry one byte, 3 carry two.
    match have {
        0 => {}
        2 => out.push(((u32::from(quad[0]) << 2) | (u32::from(quad[1]) >> 4)) as u8),
        3 => {
            let n =
                (u32::from(quad[0]) << 10) | (u32::from(quad[1]) << 4) | (u32::from(quad[2]) >> 2);
            out.push((n >> 8) as u8);
            out.push(n as u8);
        }
        // `have` is 0..=3 by construction, so this is the single-character
        // case: one base64 character carries six bits and no whole byte, which
        // means the input was cut short.
        _ => return None,
    }
    // Padding tells us how many of the last group's bytes were filler.
    out.truncate(out.len().saturating_sub(padding));
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rfc_4648_vectors_decode() {
        for (text, want) in [
            ("", ""),
            ("Zg==", "f"),
            ("Zm8=", "fo"),
            ("Zm9v", "foo"),
            ("Zm9vYg==", "foob"),
            ("Zm9vYmE=", "fooba"),
            ("Zm9vYmFy", "foobar"),
        ] {
            assert_eq!(decode(text).as_deref(), Some(want.as_bytes()), "{text}");
        }
    }

    #[test]
    fn padding_is_optional() {
        // glTF exporters emit both.
        assert_eq!(decode("Zg").as_deref(), Some(&b"f"[..]));
        assert_eq!(decode("Zm8").as_deref(), Some(&b"fo"[..]));
    }

    #[test]
    fn wrapped_data_uris_decode() {
        // Long data URIs get wrapped across lines; rejecting that would refuse
        // files that work everywhere else.
        assert_eq!(decode("Zm9v\nYmFy\r\n").as_deref(), Some(&b"foobar"[..]));
        assert_eq!(decode(" Zm9v YmFy ").as_deref(), Some(&b"foobar"[..]));
    }

    #[test]
    fn every_byte_value_round_trips() {
        // Built here rather than hardcoded, so the test covers the whole range
        // including the +/ characters at indices 62 and 63.
        const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let bytes: Vec<u8> = (0..=255).collect();
        let mut encoded = String::new();
        for chunk in bytes.chunks(3) {
            let mut n = 0_u32;
            for (i, b) in chunk.iter().enumerate() {
                n |= u32::from(*b) << (16 - 8 * i);
            }
            let chars = chunk.len() + 1;
            for i in 0..chars {
                encoded.push(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize] as char);
            }
            for _ in chars..4 {
                encoded.push('=');
            }
        }
        assert_eq!(decode(&encoded).as_deref(), Some(&bytes[..]));
    }

    #[test]
    fn malformed_input_is_refused() {
        for text in ["Zm9v!", "Z", "Zm9vY", "Zg===", "Zg=Z", "Zm9v=YmFy", "-_"] {
            assert!(decode(text).is_none(), "{text:?} should be refused");
        }
    }
}
