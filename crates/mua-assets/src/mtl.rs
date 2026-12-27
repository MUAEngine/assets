// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Wavefront MTL, the material library an OBJ file references.
//!
//! Statements read: `newmtl`, `Kd`, `Ks`, `Ns`, `d`, `Tr`, `map_Kd`.
//! Everything else — `Ka`, `Ke`, `Ni`, `illum`, the other maps — is parsed
//! past, because this engine's shading model has nowhere to put it yet. When
//! the renderer grows a PBR path those become real fields, and the parser
//! grows with it.

use mua_math::Vec3;

use crate::error::{AssetError, Location};
use crate::mesh::{Image, ImageSource, Material};

/// Parses MTL text into materials and the images they name, in file order.
///
/// A statement before the first `newmtl` is ignored rather than rejected: it
/// has no material to apply to, and exporters occasionally emit a stray
/// comment-like line there.
///
/// # Errors
///
/// Returns the first malformed value, with its line number.
pub fn parse(text: &str) -> Result<(Vec<Material>, Vec<Image>), AssetError> {
    let mut out: Vec<Material> = Vec::new();
    let mut images: Vec<Image> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let at = Location { line: i as u32 + 1 };
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut tokens = line.split_whitespace();
        let Some(keyword) = tokens.next() else { continue };
        let args: Vec<&str> = tokens.collect();

        if keyword == "newmtl" {
            out.push(Material { name: args.join(" "), ..Material::default() });
            continue;
        }
        let Some(m) = out.last_mut() else { continue };

        let number = |s: &str| -> Result<f32, AssetError> {
            s.parse::<f32>().map_err(|_| AssetError::BadNumber { at, text: s.to_owned() })
        };
        let colour = |args: &[&str]| -> Result<Vec3, AssetError> {
            match args {
                // `Kd spectral …` and `Kd xyz …` name colour spaces this
                // engine does not convert; grey is a better answer than a
                // parse failure for a file that is otherwise fine.
                ["spectral" | "xyz", ..] => Ok(Vec3::new(0.7, 0.7, 0.7)),
                // A single value means grey.
                [v] => {
                    let g = number(v)?;
                    Ok(Vec3::new(g, g, g))
                }
                [r, g, b, ..] => Ok(Vec3::new(number(r)?, number(g)?, number(b)?)),
                _ => Err(AssetError::WrongArity {
                    at,
                    keyword: keyword.to_owned(),
                    expected: "1 or 3",
                    got: args.len(),
                }),
            }
        };

        match keyword {
            "Kd" => m.diffuse = colour(&args)?,
            "Ks" => m.specular = colour(&args)?,
            "Ns" => m.shininess = number(args.first().copied().unwrap_or("0"))?,
            "d" => m.opacity = number(args.first().copied().unwrap_or("1"))?.clamp(0.0, 1.0),
            // `Tr` is transparency, the complement of `d`. Some exporters
            // write both, and they disagree; `d` is the documented one, so
            // whichever comes last wins, matching how the file reads.
            "Tr" => {
                m.opacity = (1.0 - number(args.first().copied().unwrap_or("0"))?).clamp(0.0, 1.0);
            }
            "map_Kd" => {
                if let Some(path) = texture_path(&args) {
                    // Deduplicated: a library where twelve materials share one
                    // texture should name it once.
                    let source = ImageSource::Path(path.clone());
                    let existing = images.iter().position(|i| i.source == source);
                    m.diffuse_map = Some(existing.unwrap_or_else(|| {
                        images.push(Image { name: path, source });
                        images.len() - 1
                    }));
                }
            }
            _ => {}
        }
    }
    Ok((out, images))
}

/// Extracts the filename from a `map_*` statement.
///
/// Texture statements may carry options before the path — `-s 1 1 1`,
/// `-o 0 0 0`, `-bm 1`, `-clamp on` — and a Windows path can contain spaces.
/// Options always start with `-`, so the path is everything from the first
/// token that does not, which also handles `C:\My Textures\wood.png`.
fn texture_path(args: &[&str]) -> Option<String> {
    let mut i = 0;
    while i < args.len() && args[i].starts_with('-') {
        // Skip the flag, then its values, which are the tokens up to the next
        // flag or the path.
        i += 1;
        while i < args.len() && !args[i].starts_with('-') && args[i].parse::<f32>().is_ok() {
            i += 1;
        }
        // `-clamp on` and `-blendu off` take a word, not a number.
        if i < args.len() && matches!(args[i], "on" | "off") {
            i += 1;
        }
    }
    let path = args[i.min(args.len())..].join(" ");
    if path.is_empty() {
        None
    } else {
        Some(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    // Every value here is exact in binary, so an exact comparison is the
    // honest test.
    #[allow(clippy::float_cmp)]
    fn a_material_round_trips() {
        let (m, images) =
            parse("newmtl wood\nKd 0.8 0.6 0.4\nKs 1 1 1\nNs 32\nd 0.5\nmap_Kd wood.png\n")
                .expect("parses");
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].name, "wood");
        assert_eq!(m[0].diffuse, Vec3::new(0.8, 0.6, 0.4));
        assert_eq!(m[0].specular, Vec3::ONE);
        assert_eq!(m[0].shininess, 32.0);
        assert_eq!(m[0].opacity, 0.5);
        assert_eq!(m[0].diffuse_map, Some(0));
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].source, ImageSource::Path("wood.png".to_owned()));
    }

    #[test]
    // Every value here is exact in binary, so an exact comparison is the
    // honest test.
    #[allow(clippy::float_cmp)]
    fn several_materials_keep_file_order() {
        let (m, _) = parse("newmtl a\nKd 1 0 0\nnewmtl b\nKd 0 1 0\n").expect("parses");
        assert_eq!(m.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(m[1].diffuse, Vec3::new(0.0, 1.0, 0.0));
    }

    #[test]
    // Every value here is exact in binary, so an exact comparison is the
    // honest test.
    #[allow(clippy::float_cmp)]
    fn tr_is_the_complement_of_d() {
        assert_eq!(parse("newmtl a\nTr 0.25\n").unwrap().0[0].opacity, 0.75);
    }

    #[test]
    // Every value here is exact in binary, so an exact comparison is the
    // honest test.
    #[allow(clippy::float_cmp)]
    fn the_last_opacity_statement_wins() {
        // Exporters write both, and they disagree.
        assert_eq!(parse("newmtl a\nd 0.5\nTr 0.0\n").unwrap().0[0].opacity, 1.0);
        assert_eq!(parse("newmtl a\nTr 0.0\nd 0.5\n").unwrap().0[0].opacity, 0.5);
    }

    #[test]
    // Every value here is exact in binary, so an exact comparison is the
    // honest test.
    #[allow(clippy::float_cmp)]
    fn opacity_outside_the_unit_range_is_clamped() {
        assert_eq!(parse("newmtl a\nd 7\n").unwrap().0[0].opacity, 1.0);
        assert_eq!(parse("newmtl a\nd -1\n").unwrap().0[0].opacity, 0.0);
    }

    #[test]
    // Every value here is exact in binary, so an exact comparison is the
    // honest test.
    #[allow(clippy::float_cmp)]
    fn a_single_component_colour_means_grey() {
        assert_eq!(parse("newmtl a\nKd 0.3\n").unwrap().0[0].diffuse, Vec3::new(0.3, 0.3, 0.3));
    }

    #[test]
    fn a_spectral_colour_falls_back_instead_of_failing() {
        // The file is otherwise fine; refusing it over a colour space the
        // renderer cannot use helps nobody.
        let (m, _) = parse("newmtl a\nKd spectral ral.rfl 1.0\n").expect("parses");
        assert!(m[0].diffuse.x > 0.0);
    }

    #[test]
    fn texture_options_are_skipped_and_the_path_kept() {
        let cases = [
            ("map_Kd -s 1 1 1 wood.png", "wood.png"),
            ("map_Kd -o 0.5 0 0 -s 2 2 2 wood.png", "wood.png"),
            ("map_Kd -clamp on wood.png", "wood.png"),
            ("map_Kd -blendu off -bm 1 wood.png", "wood.png"),
            ("map_Kd textures/wood.png", "textures/wood.png"),
        ];
        for (line, want) in cases {
            let (m, images) = parse(&format!("newmtl a\n{line}\n")).expect("parses");
            assert_eq!(m[0].diffuse_map, Some(0), "{line}");
            assert_eq!(images[0].source, ImageSource::Path(want.to_owned()), "{line}");
        }
    }

    #[test]
    fn a_path_with_spaces_survives() {
        let (_, images) = parse("newmtl a\nmap_Kd My Textures/wood.png\n").expect("parses");
        assert_eq!(images[0].source, ImageSource::Path("My Textures/wood.png".to_owned()));
    }

    #[test]
    fn unknown_statements_are_ignored() {
        let (m, _) =
            parse("newmtl a\nKa 1 1 1\nKe 0 0 0\nNi 1.5\nillum 2\nmap_Bump b.png\nKd 1 0 0\n")
                .expect("parses");
        assert_eq!(m[0].diffuse, Vec3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn a_statement_before_the_first_newmtl_is_ignored() {
        assert!(parse("Kd 1 0 0\n").expect("parses").0.is_empty());
    }

    #[test]
    fn comments_and_blank_lines_are_tolerated() {
        let (m, _) = parse("# library\n\nnewmtl a\r\nKd 1 0 0 # red\r\n").expect("parses");
        assert_eq!(m[0].diffuse, Vec3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn a_non_numeric_value_is_reported_with_its_line() {
        let e = parse("newmtl a\nKd 1 0 0\nNs oops\n").unwrap_err();
        match e {
            AssetError::BadNumber { at, text } => {
                assert_eq!(at.line, 3);
                assert_eq!(text, "oops");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_empty_library_is_not_an_error() {
        assert!(parse("").expect("parses").0.is_empty());
    }

    #[test]
    fn a_material_with_no_statements_gets_the_defaults() {
        let (m, _) = parse("newmtl bare\n").expect("parses");
        assert_eq!(m[0], Material { name: "bare".into(), ..Material::default() });
    }
}
