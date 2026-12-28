// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Decoding WAV, the format a sound designer exports without being asked.
//!
//! The mixer takes `f32` samples and nothing produced any, so a gunshot had
//! to be synthesized in code. This is the other end of that: bytes on disk to
//! samples in memory.
//!
//! # What it reads
//!
//! RIFF/WAVE with PCM data: unsigned 8-bit, signed 16, 24 and 32-bit, and
//! 32-bit IEEE float, in any channel count, including `WAVE_FORMAT_EXTENSIBLE`
//! (which is what a 24-bit export from most tools actually is). Chunks it does
//! not know — `LIST`, `INFO`, `fact`, a recorder's metadata — are skipped
//! rather than refused, because they are in real files and carry nothing this
//! needs.
//!
//! Everything becomes `f32` in `[-1, 1]`, interleaved, because that is what
//! `mua_audio::Sound` takes and converting once at load is cheaper than
//! converting per sample per frame forever.
//!
//! # What it does not
//!
//! Compressed WAV — ADPCM, µ-law, anything with a codec behind it — is
//! refused by name rather than decoded into noise. Vorbis and MP3 are whole
//! decoders and belong in their own module when they arrive; see
//! [`crate::audio::decode`], which routes a file to whichever reader its
//! bytes call for and says plainly when the codec is not written yet.

use crate::error::AssetError;

/// Decoded audio, ready for a mixer.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    /// Samples per second, per channel.
    pub sample_rate: u32,
    /// How many channels are interleaved in `samples`.
    pub channels: u16,
    /// Interleaved samples in `[-1, 1]`.
    pub samples: Vec<f32>,
}

impl Audio {
    /// How many frames — one sample per channel each.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        if self.channels == 0 {
            return 0;
        }
        self.samples.len() / self.channels as usize
    }

    /// How long it plays for.
    #[must_use]
    pub fn duration_seconds(&self) -> f32 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.frame_count() as f32 / self.sample_rate as f32
    }

    /// The loudest absolute sample, for checking a file is not silence.
    #[must_use]
    pub fn peak(&self) -> f32 {
        self.samples.iter().fold(0.0_f32, |peak, s| peak.max(s.abs()))
    }

    /// Averages the channels down to one.
    ///
    /// Averaged rather than taking the left channel: a stereo recording with
    /// the content panned right would come back silent.
    #[must_use]
    pub fn to_mono(&self) -> Vec<f32> {
        if self.channels <= 1 {
            return self.samples.clone();
        }
        let channels = self.channels as usize;
        self.samples
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect()
    }
}

/// Uncompressed PCM, integer.
const FORMAT_PCM: u16 = 1;
/// Uncompressed PCM, IEEE float.
const FORMAT_FLOAT: u16 = 3;
/// A wrapper whose real format is the first two bytes of its sub-format GUID.
const FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Decodes a WAV file.
///
/// # Errors
///
/// [`AssetError::BadAudio`] when the file is not RIFF/WAVE, is missing its
/// `fmt ` or `data` chunk, or carries a format this does not decode.
pub fn decode(bytes: &[u8]) -> Result<Audio, AssetError> {
    let bad = |detail: String| AssetError::BadAudio { detail };

    if bytes.len() < 12 {
        return Err(bad(format!("a WAV file is at least 12 bytes; this is {}", bytes.len())));
    }
    if &bytes[0..4] != b"RIFF" {
        return Err(bad("not a RIFF file: it does not start with 'RIFF'".to_owned()));
    }
    if &bytes[8..12] != b"WAVE" {
        // A RIFF container holds other things — AVI, for one — and saying so
        // is more use than "bad header".
        let kind = String::from_utf8_lossy(&bytes[8..12]).into_owned();
        return Err(bad(format!("a RIFF file but not WAVE: it contains '{kind}'")));
    }

    let mut format: Option<Format> = None;
    let mut data: Option<&[u8]> = None;
    let mut offset = 12_usize;

    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let declared = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let start = offset + 8;
        // Clamped rather than trusted. A recording cut short by a crash has a
        // size field describing the file it was going to be; playing what
        // survived is better than refusing all of it.
        let end = start.saturating_add(declared).min(bytes.len());
        let chunk = &bytes[start..end];

        match id {
            b"fmt " => format = Some(parse_format(chunk)?),
            b"data" => data = Some(chunk),
            // Everything else is metadata this does not need. Real files are
            // full of it.
            _ => {}
        }

        // Chunks are padded to an even length, and the pad byte is not counted
        // in the size. Without this every chunk after an odd one is misread.
        offset = start + declared + usize::from(declared % 2 == 1);
    }

    let format = format
        .ok_or_else(|| bad("no 'fmt ' chunk, so nothing says what the samples are".to_owned()))?;
    let data = data.ok_or_else(|| bad("no 'data' chunk, so there are no samples".to_owned()))?;

    if format.channels == 0 {
        return Err(bad("the file declares zero channels".to_owned()));
    }
    if format.sample_rate == 0 {
        return Err(bad("the file declares a sample rate of zero".to_owned()));
    }

    let samples = convert(&format, data)?;
    Ok(Audio { sample_rate: format.sample_rate, channels: format.channels, samples })
}

/// What the `fmt ` chunk said.
struct Format {
    tag: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
}

fn parse_format(chunk: &[u8]) -> Result<Format, AssetError> {
    let bad = |detail: String| AssetError::BadAudio { detail };
    if chunk.len() < 16 {
        return Err(bad(format!("the 'fmt ' chunk is {} bytes; 16 is the minimum", chunk.len())));
    }
    let mut tag = u16::from_le_bytes([chunk[0], chunk[1]]);
    let channels = u16::from_le_bytes([chunk[2], chunk[3]]);
    let sample_rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
    let bits = u16::from_le_bytes([chunk[14], chunk[15]]);

    if tag == FORMAT_EXTENSIBLE {
        // The real format is the first two bytes of the sub-format GUID, 24
        // bytes in. A 24-bit export from most tools is this, not plain PCM.
        if chunk.len() < 26 {
            return Err(bad("an extensible 'fmt ' chunk without its sub-format".to_owned()));
        }
        tag = u16::from_le_bytes([chunk[24], chunk[25]]);
    }
    Ok(Format { tag, channels, sample_rate, bits })
}

/// Turns raw bytes into `f32` in `[-1, 1]`.
fn convert(format: &Format, data: &[u8]) -> Result<Vec<f32>, AssetError> {
    let bad = |detail: String| AssetError::BadAudio { detail };

    match (format.tag, format.bits) {
        (FORMAT_PCM, 8) => Ok(data
            .iter()
            // 8-bit WAV is *unsigned*, with silence at 128. Reading it as
            // signed gives a full-scale square wave, which is unmistakable
            // and painful.
            .map(|v| (f32::from(*v) - 128.0) / 128.0)
            .collect()),
        (FORMAT_PCM, 16) => Ok(data
            .chunks_exact(2)
            .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
            .collect()),
        (FORMAT_PCM, 24) => Ok(data
            .chunks_exact(3)
            .map(|b| {
                // Sign-extended into an i32 by putting the three bytes in the
                // high end and shifting back down.
                let v = i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8;
                v as f32 / 8_388_608.0
            })
            .collect()),
        (FORMAT_PCM, 32) => Ok(data
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0)
            .collect()),
        (FORMAT_FLOAT, 32) => {
            Ok(data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
        }
        (FORMAT_FLOAT, 64) => Ok(data
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32)
            .collect()),
        (FORMAT_PCM | FORMAT_FLOAT, bits) => {
            Err(bad(format!("{bits}-bit samples are not a thing this decodes")))
        }
        (tag, _) => Err(bad(format!(
            "format {tag} is compressed; this decodes uncompressed PCM and float only"
        ))),
    }
}
