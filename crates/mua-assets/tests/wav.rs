// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! WAV decoding, against files built byte by byte so the fixtures say exactly
//! what they contain.
//!
//! Samples are compared exactly where the value should survive the decode
//! unchanged, and with a tolerance where it is divided on the way through.
#![allow(clippy::float_cmp)]

use mua_assets::{wav, AssetError};

/// Builds a WAV file from its parts.
fn wav_bytes(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
    let block_align = channels * bits / 8;
    let byte_rate = rate * u32::from(block_align);
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&tag.to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&rate.to_le_bytes());
    fmt.extend_from_slice(&byte_rate.to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&bits.to_le_bytes());

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    out.extend_from_slice(&fmt);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    out
}

fn s16(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

#[test]
fn a_sixteen_bit_mono_file_decodes_to_normalised_samples() {
    let bytes = wav_bytes(1, 1, 44_100, 16, &s16(&[0, 16_384, -16_384, 32_767]));
    let audio = wav::decode(&bytes).expect("decodes");

    assert_eq!(audio.sample_rate, 44_100);
    assert_eq!(audio.channels, 1);
    assert_eq!(audio.frame_count(), 4);
    assert!((audio.samples[0] - 0.0).abs() < 1.0e-6);
    assert!((audio.samples[1] - 0.5).abs() < 1.0e-6);
    assert!((audio.samples[2] + 0.5).abs() < 1.0e-6);
    assert!(audio.samples[3] > 0.999, "full scale stays inside one: {}", audio.samples[3]);
    assert!(audio.samples.iter().all(|s| (-1.0..=1.0).contains(s)));
}

#[test]
fn eight_bit_is_unsigned_with_silence_at_128() {
    // Reading 8-bit WAV as signed gives a full-scale square wave. It is
    // unmistakable, and painful through headphones.
    let bytes = wav_bytes(1, 1, 8_000, 8, &[128, 255, 0, 192]);
    let audio = wav::decode(&bytes).expect("decodes");
    assert!(audio.samples[0].abs() < 1.0e-6, "128 is silence, not full scale");
    assert!(audio.samples[1] > 0.9);
    assert!((audio.samples[2] + 1.0).abs() < 1.0e-6);
    assert!((audio.samples[3] - 0.5).abs() < 0.01);
}

#[test]
fn twenty_four_bit_sign_extends() {
    // The sign bit is in the third byte; a naive read makes every negative
    // sample loudly positive.
    let quiet_negative = [0x00, 0x00, 0xFF]; // -65536 of 8388608
    let positive = [0x00, 0x00, 0x40]; // +0.5
    let mut data = Vec::new();
    data.extend_from_slice(&quiet_negative);
    data.extend_from_slice(&positive);
    let bytes = wav_bytes(1, 1, 48_000, 24, &data);

    let audio = wav::decode(&bytes).expect("decodes");
    assert!(audio.samples[0] < 0.0, "negative stayed negative: {}", audio.samples[0]);
    assert!((audio.samples[1] - 0.5).abs() < 1.0e-5);
}

#[test]
fn thirty_two_bit_float_passes_through() {
    let data: Vec<u8> = [0.0_f32, 0.25, -0.75].iter().flat_map(|s| s.to_le_bytes()).collect();
    let bytes = wav_bytes(3, 1, 48_000, 32, &data);
    let audio = wav::decode(&bytes).expect("decodes");
    assert_eq!(audio.samples, vec![0.0, 0.25, -0.75]);
}

#[test]
fn an_extensible_header_is_read_through_to_its_real_format() {
    // A 24-bit export from most tools is WAVE_FORMAT_EXTENSIBLE, not plain
    // PCM. Refusing it would refuse half the files a sound designer sends.
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&0xFFFE_u16.to_le_bytes());
    fmt.extend_from_slice(&1_u16.to_le_bytes());
    fmt.extend_from_slice(&48_000_u32.to_le_bytes());
    fmt.extend_from_slice(&96_000_u32.to_le_bytes());
    fmt.extend_from_slice(&2_u16.to_le_bytes());
    fmt.extend_from_slice(&16_u16.to_le_bytes());
    fmt.extend_from_slice(&22_u16.to_le_bytes()); // extension size
    fmt.extend_from_slice(&16_u16.to_le_bytes()); // valid bits
    fmt.extend_from_slice(&4_u32.to_le_bytes()); // channel mask
    fmt.extend_from_slice(&1_u16.to_le_bytes()); // sub-format: PCM
    fmt.extend_from_slice(&[0; 14]); // rest of the GUID

    let data = s16(&[16_384]);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&fmt);
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&data);

    let audio = wav::decode(&bytes).expect("extensible decodes");
    assert!((audio.samples[0] - 0.5).abs() < 1.0e-6);
}

#[test]
fn chunks_it_does_not_know_are_skipped() {
    // Real files are full of LIST/INFO metadata from the recorder.
    let data = s16(&[16_384, -16_384]);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    bytes.extend_from_slice(b"WAVE");

    // An odd-length chunk, which is padded to even — get this wrong and every
    // chunk after it is misread.
    bytes.extend_from_slice(b"LIST");
    bytes.extend_from_slice(&5_u32.to_le_bytes());
    bytes.extend_from_slice(b"INFOx");
    bytes.push(0);

    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1_u16.to_le_bytes());
    fmt.extend_from_slice(&1_u16.to_le_bytes());
    fmt.extend_from_slice(&22_050_u32.to_le_bytes());
    fmt.extend_from_slice(&44_100_u32.to_le_bytes());
    fmt.extend_from_slice(&2_u16.to_le_bytes());
    fmt.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&fmt);

    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&data);

    let audio = wav::decode(&bytes).expect("decodes past the metadata");
    assert_eq!(audio.sample_rate, 22_050);
    assert_eq!(audio.frame_count(), 2);
}

#[test]
fn stereo_stays_interleaved_and_mixes_down_by_averaging() {
    // Taking the left channel instead would return silence for a recording
    // panned hard right.
    let bytes = wav_bytes(1, 2, 44_100, 16, &s16(&[0, 32_767, 0, 32_767]));
    let audio = wav::decode(&bytes).expect("decodes");
    assert_eq!(audio.channels, 2);
    assert_eq!(audio.frame_count(), 2, "four samples, two channels");

    let mono = audio.to_mono();
    assert_eq!(mono.len(), 2);
    assert!(mono[0] > 0.4 && mono[0] < 0.6, "averaged, not dropped: {}", mono[0]);
}

#[test]
fn duration_follows_the_frame_count_not_the_sample_count() {
    let bytes = wav_bytes(1, 2, 1_000, 16, &s16(&[0; 2_000]));
    let audio = wav::decode(&bytes).expect("decodes");
    assert!((audio.duration_seconds() - 1.0).abs() < 1.0e-6, "{}", audio.duration_seconds());
}

#[test]
fn a_truncated_file_plays_what_survived() {
    // A recording cut short by a crash declares the size it was going to be.
    // Refusing all of it is worse than playing the part that is there.
    let mut bytes = wav_bytes(1, 1, 44_100, 16, &s16(&[16_384, 16_384, 16_384, 16_384]));
    bytes.truncate(bytes.len() - 4);
    let audio = wav::decode(&bytes).expect("decodes what is left");
    assert_eq!(audio.frame_count(), 2);
}

#[test]
fn a_file_that_is_not_a_wav_says_what_it_is_instead() {
    match wav::decode(b"\x89PNG\r\n\x1a\n and then some") {
        Err(AssetError::BadAudio { detail }) => assert!(detail.contains("RIFF"), "{detail}"),
        other => panic!("{other:?}"),
    }

    let mut avi = b"RIFF".to_vec();
    avi.extend_from_slice(&100_u32.to_le_bytes());
    avi.extend_from_slice(b"AVI ");
    match wav::decode(&avi) {
        Err(AssetError::BadAudio { detail }) => assert!(detail.contains("AVI"), "{detail}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_compressed_wav_is_refused_by_name_rather_than_decoded_into_noise() {
    // Format 17 is IMA ADPCM. Reading its bytes as PCM produces something
    // that plays, which is worse than an error.
    let bytes = wav_bytes(17, 1, 44_100, 4, &[0; 16]);
    match wav::decode(&bytes) {
        Err(AssetError::BadAudio { detail }) => {
            assert!(detail.contains("compressed"), "{detail}");
            assert!(detail.contains("17"), "it names the format: {detail}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_missing_pieces_are_named() {
    let mut no_data = b"RIFF".to_vec();
    no_data.extend_from_slice(&0_u32.to_le_bytes());
    no_data.extend_from_slice(b"WAVE");
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&1_u16.to_le_bytes());
    fmt.extend_from_slice(&1_u16.to_le_bytes());
    fmt.extend_from_slice(&8_000_u32.to_le_bytes());
    fmt.extend_from_slice(&16_000_u32.to_le_bytes());
    fmt.extend_from_slice(&2_u16.to_le_bytes());
    fmt.extend_from_slice(&16_u16.to_le_bytes());
    no_data.extend_from_slice(b"fmt ");
    no_data.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    no_data.extend_from_slice(&fmt);
    match wav::decode(&no_data) {
        Err(AssetError::BadAudio { detail }) => assert!(detail.contains("data"), "{detail}"),
        other => panic!("{other:?}"),
    }

    let mut no_fmt = b"RIFF".to_vec();
    no_fmt.extend_from_slice(&0_u32.to_le_bytes());
    no_fmt.extend_from_slice(b"WAVE");
    no_fmt.extend_from_slice(b"data");
    no_fmt.extend_from_slice(&2_u32.to_le_bytes());
    no_fmt.extend_from_slice(&[0, 0]);
    match wav::decode(&no_fmt) {
        Err(AssetError::BadAudio { detail }) => assert!(detail.contains("fmt"), "{detail}"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn zero_channels_or_zero_rate_are_refused_rather_than_dividing_by_them() {
    let bytes = wav_bytes(1, 0, 44_100, 16, &s16(&[0, 0]));
    assert!(wav::decode(&bytes).is_err(), "zero channels");

    let bytes = wav_bytes(1, 1, 0, 16, &s16(&[0, 0]));
    assert!(wav::decode(&bytes).is_err(), "zero sample rate");
}

#[test]
fn an_empty_file_is_an_error_not_a_panic() {
    assert!(wav::decode(&[]).is_err());
    assert!(wav::decode(b"RIFF").is_err());
}

#[test]
fn a_silent_file_reports_a_peak_of_zero() {
    // Which is how a test tells "the decoder worked" from "the file is empty".
    let bytes = wav_bytes(1, 1, 8_000, 16, &s16(&[0; 64]));
    let audio = wav::decode(&bytes).expect("decodes");
    assert!(audio.peak() == 0.0, "silence is exactly zero, not nearly");
    assert_eq!(audio.frame_count(), 64);
}
