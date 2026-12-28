// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! One door for audio files: bytes in, samples out.
//!
//! A caller should not have to know whether a sound is WAV or Ogg to load it,
//! for the same reason the model loader chooses its container by content
//! rather than by extension — a file named `.wav` that is really an Ogg is a
//! real thing that comes out of a converter.

use crate::error::AssetError;
use crate::ogg;
use crate::wav::{self, Audio};

/// Decodes any audio file this engine can read.
///
/// # Errors
///
/// [`AssetError::BadAudio`], and for a container whose codec is not written
/// yet the message **names the codec** rather than calling it unsupported. A
/// person who exported Vorbis needs to know that the file is fine and the
/// engine is not, which is a different action from "re-export this".
pub fn decode(bytes: &[u8]) -> Result<Audio, AssetError> {
    if bytes.len() >= 4 && &bytes[0..4] == b"RIFF" {
        return wav::decode(bytes);
    }
    if ogg::is_ogg(bytes) {
        // The container parses; the codec inside it does not decode yet. Both
        // halves of that are worth saying.
        let packets = ogg::packets(bytes)?;
        let codec = packets.first().map_or("unknown", |p| ogg::codec_name(&p.data));
        return Err(AssetError::BadAudio {
            detail: format!(
                "an Ogg file carrying {codec}: the container reads, the {codec} decoder is not \
                 written yet. Export WAV, or decode it ahead of time"
            ),
        });
    }
    if bytes.len() >= 3 && (&bytes[0..3] == b"ID3" || (bytes[0] == 0xFF && bytes[1] & 0xE0 == 0xE0))
    {
        return Err(AssetError::BadAudio {
            detail: "an MP3: no decoder is written yet. Export WAV, or decode it ahead of time"
                .to_owned(),
        });
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        return Err(AssetError::BadAudio {
            detail: "a raw FLAC: no decoder is written yet. Export WAV, or decode it ahead of time"
                .to_owned(),
        });
    }
    Err(AssetError::BadAudio {
        detail: "not an audio format this reads: expected RIFF/WAVE or Ogg".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wav_goes_to_the_wav_reader() {
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&36_u32.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&1_u16.to_le_bytes());
        fmt.extend_from_slice(&1_u16.to_le_bytes());
        fmt.extend_from_slice(&8_000_u32.to_le_bytes());
        fmt.extend_from_slice(&16_000_u32.to_le_bytes());
        fmt.extend_from_slice(&2_u16.to_le_bytes());
        fmt.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&fmt);
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&[0, 0, 0, 64]);

        let audio = decode(&bytes).expect("decodes");
        assert_eq!(audio.sample_rate, 8_000);
        assert_eq!(audio.frame_count(), 2);
    }

    #[test]
    fn an_mp3_is_named_rather_than_called_unsupported() {
        // A person who exported MP3 needs to know the file is fine and the
        // engine is not — a different action from "re-export this".
        match decode(b"ID3\x03\x00\x00\x00\x00\x00\x00") {
            Err(AssetError::BadAudio { detail }) => {
                assert!(detail.contains("MP3"), "{detail}");
                assert!(detail.contains("WAV"), "and says what to do instead: {detail}");
            }
            other => panic!("{other:?}"),
        }
        // A bare MPEG frame sync, with no ID3 tag in front of it.
        assert!(decode(&[0xFF, 0xFB, 0x90, 0x00]).is_err());
    }

    #[test]
    fn a_flac_is_named_too() {
        match decode(b"fLaC\x00\x00\x00\x22") {
            Err(AssetError::BadAudio { detail }) => assert!(detail.contains("FLAC"), "{detail}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn something_that_is_not_audio_says_what_was_expected() {
        match decode(b"\x89PNG\r\n\x1a\n") {
            Err(AssetError::BadAudio { detail }) => assert!(detail.contains("RIFF"), "{detail}"),
            other => panic!("{other:?}"),
        }
    }
}
