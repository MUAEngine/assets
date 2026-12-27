// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Decoding real PNG files.
//!
//! The fixtures are written by `zlib` itself, one per colour type and bit
//! depth the decoder claims to support, with known pixel values. A decoder
//! tested only against images it produced proves nothing.

use std::path::{Path, PathBuf};

use mua_assets::image;

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

fn load(name: &str) -> mua_assets::Texture {
    let bytes = std::fs::read(data(name)).expect("the fixture exists");
    let texture = image::decode(&bytes).unwrap_or_else(|e| panic!("{name} should decode: {e}"));
    assert_eq!(texture.validate(), None, "{name}");
    texture
}

#[test]
fn an_rgba_png_decodes_to_the_exact_pixels_it_was_written_with() {
    let t = load("rgba.png");
    assert_eq!((t.width, t.height), (4, 2));
    assert_eq!(t.pixel(0, 0), Some([255, 0, 0, 255]), "red");
    assert_eq!(t.pixel(1, 0), Some([0, 255, 0, 255]), "green");
    assert_eq!(t.pixel(2, 0), Some([0, 0, 255, 255]), "blue");
    assert_eq!(t.pixel(3, 0), Some([255, 255, 255, 128]), "half-transparent white");
    assert_eq!(t.pixel(0, 1), Some([0, 0, 0, 255]), "black on the second row");
    assert_eq!(t.pixel(2, 1), Some([255, 255, 0, 64]));
    assert_eq!(t.pixel(4, 0), None, "outside the image");
    assert_eq!(t.pixel(0, 2), None);
}

#[test]
fn the_paeth_filter_reconstructs_the_same_image_as_no_filter() {
    // Same pixels, written with filter 4 on the second row. If Paeth's
    // tie-breaking order were wrong, this row would come out subtly different
    // — which is exactly the kind of bug that survives a casual look.
    let plain = load("rgba.png");
    let filtered = load("filtered.png");
    assert_eq!(plain.pixels, filtered.pixels);
}

#[test]
fn every_filter_type_reconstructs_correctly() {
    // Rows written with filters none, sub, up and average. Average is the one
    // that needs a 9-bit intermediate: doing it in u8 wraps and corrupts the
    // row, visibly.
    let t = load("rgb-filters.png");
    assert_eq!((t.width, t.height), (4, 4));
    for y in 0..4_u32 {
        for x in 0..4_u32 {
            let want = [
                (x as usize * 17 % 256) as u8,
                (y as usize * 37 % 256) as u8,
                (x as usize * y as usize * 11 % 256) as u8,
                255,
            ];
            assert_eq!(t.pixel(x, y), Some(want), "at ({x}, {y})");
        }
    }
}

#[test]
fn a_four_bit_palette_image_with_transparency_decodes() {
    // Indices 0..3 across two rows, with tRNS making entry 0 transparent and
    // entry 2 half-transparent.
    let t = load("palette4.png");
    assert_eq!((t.width, t.height), (4, 2));
    assert_eq!(t.pixel(0, 0), Some([255, 0, 0, 0]), "entry 0, made transparent by tRNS");
    assert_eq!(t.pixel(1, 0), Some([0, 255, 0, 255]), "entry 1, opaque");
    assert_eq!(t.pixel(2, 0), Some([0, 0, 255, 128]), "entry 2, half-transparent");
    assert_eq!(t.pixel(3, 0), Some([255, 255, 255, 255]), "entry 3, past the end of tRNS");
    // The second row holds the indices in the opposite order (3, 2, 1, 0),
    // which checks the nibbles are unpacked most-significant-first.
    assert_eq!(t.pixel(0, 1), Some([255, 255, 255, 255]), "entry 3");
    assert_eq!(t.pixel(1, 1), Some([0, 0, 255, 128]), "entry 2");
    assert_eq!(t.pixel(3, 1), Some([255, 0, 0, 0]), "entry 0, transparent");
}

#[test]
fn a_one_bit_greyscale_image_decodes_to_black_and_white() {
    // The scaling matters: 1-bit white must become 255, and a shift-based
    // conversion would give 128.
    let t = load("grey1.png");
    assert_eq!((t.width, t.height), (8, 2));
    assert_eq!(t.pixel(0, 0), Some([255, 255, 255, 255]), "bit 1 is white");
    assert_eq!(t.pixel(1, 0), Some([0, 0, 0, 255]), "bit 0 is black");
    assert_eq!(t.pixel(0, 1), Some([255, 255, 255, 255]));
    assert_eq!(t.pixel(7, 1), Some([0, 0, 0, 255]));
}

#[test]
fn a_sixteen_bit_image_is_reduced_to_eight() {
    let t = load("grey16.png");
    assert_eq!(t.pixel(0, 0), Some([0, 0, 0, 255]));
    assert_eq!(t.pixel(3, 0), Some([255, 255, 255, 255]));
    // 21845/65535 is a third, so the 8-bit value is 85.
    let mid = t.pixel(1, 0).expect("in range");
    assert!((i32::from(mid[0]) - 85).abs() <= 1, "{mid:?}");
}

#[test]
fn a_greyscale_plus_alpha_image_decodes() {
    let t = load("greyalpha.png");
    assert_eq!(t.pixel(0, 0), Some([255, 255, 255, 255]));
    assert_eq!(t.pixel(1, 0), Some([128, 128, 128, 0]), "transparent grey");
    assert_eq!(t.pixel(1, 1), Some([64, 64, 64, 128]));
}

#[test]
fn a_large_image_decodes_correctly_across_many_rows() {
    // 64x64 with the sub filter on every row: this is where an off-by-one in
    // the row stride shows up, and a 2x2 fixture would not reach it.
    let t = load("gradient.png");
    assert_eq!((t.width, t.height), (64, 64));
    for (x, y) in [(0_u32, 0_u32), (1, 0), (63, 0), (0, 63), (63, 63), (31, 17)] {
        let want = [
            (x as usize * 4 % 256) as u8,
            (y as usize * 4 % 256) as u8,
            ((x as usize + y as usize) * 2 % 256) as u8,
            255,
        ];
        assert_eq!(t.pixel(x, y), Some(want), "at ({x}, {y})");
    }
}

#[test]
fn an_interlaced_png_is_refused_by_name() {
    // "The image came out scrambled" is a much worse answer than this.
    let bytes = std::fs::read(data("interlaced.png")).expect("fixture");
    let e = image::decode(&bytes).unwrap_err();
    assert!(e.to_string().contains("interlaced"), "{e}");
}

#[test]
fn other_image_formats_are_named_rather_than_called_unknown() {
    // "This is a JPEG and JPEG is not supported" is actionable. "Unknown
    // format" is not.
    let e = image::decode(&[0xff, 0xd8, 0xff, 0xe0, 0, 0]).unwrap_err();
    assert!(e.to_string().contains("JPEG"), "{e}");

    let mut webp = b"RIFF".to_vec();
    webp.extend_from_slice(&[0; 4]);
    webp.extend_from_slice(b"WEBP");
    assert!(image::decode(&webp).unwrap_err().to_string().contains("WebP"));

    assert!(image::decode(b"\xabKTX 20\xbb\r\n\x1a\n").unwrap_err().to_string().contains("KTX"));
    assert!(image::decode(b"DDS |\0\0\0").unwrap_err().to_string().contains("DDS"));
    assert!(image::decode(b"nonsense").unwrap_err().to_string().contains("not a PNG"));
}

#[test]
fn a_truncated_png_is_refused_at_every_length() {
    // Never a panic, never a half-decoded image presented as whole.
    let whole = std::fs::read(data("gradient.png")).expect("fixture");
    for cut in 0..whole.len() {
        if let Ok(t) = image::decode(&whole[..cut]) {
            assert_eq!(t.validate(), None, "a truncated file produced an inconsistent texture");
        }
    }
}

#[test]
fn a_corrupted_png_is_refused_rather_than_decoded_to_wrong_pixels() {
    let whole = std::fs::read(data("gradient.png")).expect("fixture");
    let mut corrupted = 0;
    // Flip one bit in each of several places inside the compressed data.
    for offset in (60..whole.len() - 12).step_by(97) {
        let mut bytes = whole.clone();
        bytes[offset] ^= 0x40;
        match image::decode(&bytes) {
            Err(_) => corrupted += 1,
            Ok(t) => assert_eq!(t.validate(), None),
        }
    }
    assert!(corrupted > 0, "corrupting the compressed data should have been detected");
}

#[test]
fn an_absurd_header_is_refused_before_anything_is_allocated() {
    // Eight header bytes claiming four billion pixels a side. The allocation is
    // the attack, not the decoding.
    let mut bytes = std::fs::read(data("rgba.png")).expect("fixture");
    // IHDR width/height live at offset 16.
    bytes[16..24].copy_from_slice(&[0xff, 0xff, 0xff, 0xf0, 0xff, 0xff, 0xff, 0xf0]);
    let e = image::decode(&bytes).unwrap_err();
    assert!(e.to_string().contains("larger than"), "{e}");
}

#[test]
fn a_solid_texture_is_the_size_it_says() {
    let t = mua_assets::Texture::solid(3, 2, [1, 2, 3, 4]);
    assert_eq!(t.validate(), None);
    assert_eq!(t.pixel(2, 1), Some([1, 2, 3, 4]));
    assert_eq!(t.pixels.len(), 24);
}

#[test]
fn a_models_texture_resolves_relative_to_the_model() {
    // The whole point of carrying `ImageSource::Path` rather than bytes: only
    // the caller knows where the model came from.
    let scene = mua_assets::gltf::load(data("external.gltf")).expect("loads");
    let base = data("external.gltf");
    let base = base.parent().expect("a parent");
    // The fixture's "texture" is a stub, so this must fail *as an image*,
    // having found the file.
    let e = image::decode_image(&scene.images[0], base).unwrap_err();
    assert!(
        e.to_string().contains("IHDR"),
        "it should have found and opened the file, then failed to decode it: {e}"
    );

    // And an embedded image needs no path at all — the bytes came with the
    // model, so a nonexistent base directory changes nothing.
    let embedded = mua_assets::gltf::load(data("quad.gltf")).expect("loads");
    let e = image::decode_image(&embedded.images[0], Path::new("/nonexistent")).unwrap_err();
    assert!(e.to_string().contains("IHDR"), "{e}");
}
