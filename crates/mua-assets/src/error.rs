// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Import errors.

/// Where in a file something went wrong.
///
/// Carried on every parse error. A mesh importer that says "parse failed" and
/// nothing else makes a 200,000-line OBJ unusable — the line number is the
/// whole difference between a one-minute fix and an afternoon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Location {
    /// 1-based line number.
    pub line: u32,
}

impl std::fmt::Display for Location {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "line {}", self.line)
    }
}

/// Why an asset could not be imported.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum AssetError {
    /// A number could not be read.
    BadNumber {
        /// Where.
        at: Location,
        /// What was there instead.
        text: String,
    },
    /// A statement had the wrong number of arguments.
    WrongArity {
        /// Where.
        at: Location,
        /// The keyword.
        keyword: String,
        /// How many were expected.
        expected: &'static str,
        /// How many were given.
        got: usize,
    },
    /// A face referenced a vertex that does not exist.
    IndexOutOfRange {
        /// Where.
        at: Location,
        /// What kind of index.
        kind: &'static str,
        /// The index as written in the file, which may be negative.
        index: i64,
        /// How many of that kind exist.
        available: usize,
    },
    /// A face had fewer than three vertices.
    DegenerateFace {
        /// Where.
        at: Location,
        /// How many vertices it had.
        vertices: usize,
    },
    /// A face's vertex reference was malformed.
    BadFaceVertex {
        /// Where.
        at: Location,
        /// The token.
        text: String,
    },
    /// The JSON was malformed.
    BadJson {
        /// Where.
        at: Location,
        /// What was wrong.
        detail: String,
    },
    /// The glTF did not conform, or referred to something it does not contain.
    BadGltf {
        /// Where, when a line is meaningful.
        at: Location,
        /// What was wrong.
        detail: String,
    },
    /// Compressed data could not be decompressed.
    BadCompression {
        /// What was wrong.
        detail: String,
    },
    /// An image could not be decoded.
    BadImage {
        /// What was wrong.
        detail: String,
    },
    /// Audio could not be decoded.
    BadAudio {
        /// What was wrong.
        detail: String,
    },
    /// The file could not be read.
    Io {
        /// What happened.
        detail: String,
    },
}

impl std::fmt::Display for AssetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadNumber { at, text } => {
                write!(f, "{at}: '{text}' is not a number")
            }
            Self::WrongArity { at, keyword, expected, got } => {
                write!(f, "{at}: '{keyword}' takes {expected} values, got {got}")
            }
            Self::IndexOutOfRange { at, kind, index, available } => write!(
                f,
                "{at}: {kind} index {index} is out of range; the file has {available}. \
                 OBJ indices are 1-based, and negative means counting back from the end."
            ),
            Self::DegenerateFace { at, vertices } => {
                write!(f, "{at}: a face needs at least 3 vertices, got {vertices}")
            }
            Self::BadFaceVertex { at, text } => write!(
                f,
                "{at}: '{text}' is not a valid face vertex. \
                 Expected v, v/vt, v//vn or v/vt/vn."
            ),
            Self::BadJson { at, detail } => write!(f, "{at}: {detail}"),
            Self::BadGltf { at, detail } => {
                if at.line == 0 {
                    write!(f, "glTF: {detail}")
                } else {
                    write!(f, "{at}: {detail}")
                }
            }
            Self::BadCompression { detail } => write!(f, "compressed data: {detail}"),
            Self::BadImage { detail } => write!(f, "image: {detail}"),
            Self::BadAudio { detail } => write!(f, "audio: {detail}"),
            Self::Io { detail } => write!(f, "could not read the file: {detail}"),
        }
    }
}

impl std::error::Error for AssetError {}

impl From<std::io::Error> for AssetError {
    fn from(e: std::io::Error) -> Self {
        Self::Io { detail: e.to_string() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_parse_error_names_its_line() {
        let at = Location { line: 42 };
        for e in [
            AssetError::BadNumber { at, text: "x".into() },
            AssetError::WrongArity { at, keyword: "v".into(), expected: "3", got: 2 },
            AssetError::IndexOutOfRange { at, kind: "vertex", index: 9, available: 3 },
            AssetError::DegenerateFace { at, vertices: 2 },
            AssetError::BadFaceVertex { at, text: "1/2/3/4".into() },
        ] {
            assert!(e.to_string().contains("line 42"), "no line number: {e}");
        }
    }

    #[test]
    fn an_out_of_range_index_explains_obj_s_numbering() {
        // 1-based, and negative counts from the end. Both surprise people.
        let e = AssetError::IndexOutOfRange {
            at: Location { line: 1 },
            kind: "vertex",
            index: 0,
            available: 5,
        };
        let msg = e.to_string();
        assert!(msg.contains("1-based"), "{msg}");
        assert!(msg.contains("negative"), "{msg}");
    }

    #[test]
    fn a_bad_face_vertex_lists_the_accepted_forms() {
        let e = AssetError::BadFaceVertex { at: Location { line: 1 }, text: "nonsense".into() };
        assert!(e.to_string().contains("v/vt/vn"), "{e}");
    }
}
