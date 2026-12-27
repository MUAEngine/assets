// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! A strict JSON reader, for glTF.
//!
//! # Why this is hand-written
//!
//! `serde_json` is excellent and this is not a criticism of it. But glTF needs
//! one JSON object read once at load time, and `mua-assets` is the crate that
//! reads **untrusted files** — the one place in the engine where
//! `unsafe_code = "forbid"` and a dependency you can read end to end are worth
//! more than convenience. The subset below is about 300 lines and every
//! decision in it is visible.
//!
//! Where that reasoning does *not* hold, the engine takes the dependency:
//! `naga` and `ash` both replace a C SDK, which is a different trade entirely.
//!
//! # Strictness
//!
//! Strict RFC 8259: no trailing commas, no comments, no `NaN` or `Infinity`,
//! no single quotes, no unquoted keys. A tolerant parser is a liability here —
//! it accepts files that other tools reject, so a model that loads in this
//! engine and nowhere else looks like everyone else's bug.
//!
//! Nesting is capped at [`MAX_DEPTH`]. Recursive descent over a file somebody
//! else wrote is a stack overflow waiting to happen, and a stack overflow is
//! not a catchable error.

use crate::error::{AssetError, Location};

/// How deeply values may nest.
///
/// glTF nests about six deep. 128 is far beyond any real file and far below
/// what overflows the stack.
pub const MAX_DEPTH: u32 = 128;

/// A JSON value.
///
/// Objects keep their members in **file order**, in a `Vec` rather than a
/// `HashMap`. Lookup is a linear scan, which is faster than hashing for the
/// handful of keys a glTF object has — and it keeps iteration order
/// deterministic, which the engine requires of everything (NFR-06).
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// Any number. JSON has one numeric type.
    Number(f64),
    /// A string, with escapes already resolved.
    String(String),
    /// An array.
    Array(Vec<Json>),
    /// An object, in file order.
    Object(Vec<(String, Json)>),
}

impl Json {
    /// The value for `key`, if this is an object that has it.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// This value as a string slice.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// This value as an `f64`.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    /// This value as an `f32`.
    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|n| n as f32)
    }

    /// This value as a `usize`.
    ///
    /// `None` for a negative, fractional or non-finite number: every count and
    /// index in glTF is a non-negative integer, and silently truncating `-1`
    /// or `2.5` into one is how a malformed file becomes a panic later.
    #[must_use]
    pub fn as_index(&self) -> Option<usize> {
        let n = self.as_f64()?;
        if n.is_finite() && n >= 0.0 && n.fract() == 0.0 && n <= usize::MAX as f64 {
            Some(n as usize)
        } else {
            None
        }
    }

    /// This value as a bool.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// This value as a slice of array elements.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// The members of this object, in file order.
    #[must_use]
    pub fn as_object(&self) -> Option<&[(String, Self)]> {
        match self {
            Self::Object(members) => Some(members),
            _ => None,
        }
    }
}

/// Parses one JSON document.
///
/// # Errors
///
/// Returns the first syntax error, with the line it is on.
pub fn parse(text: &str) -> Result<Json, AssetError> {
    let mut p = Reader { bytes: text.as_bytes(), at: 0, line: 1 };
    p.skip_whitespace();
    let value = p.value(0)?;
    p.skip_whitespace();
    if p.at < p.bytes.len() {
        return Err(p.bad("trailing data after the document"));
    }
    Ok(value)
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    line: u32,
}

impl Reader<'_> {
    fn bad(&self, what: &str) -> AssetError {
        AssetError::BadJson { at: Location { line: self.line }, detail: what.to_owned() }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.at += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Some(b)
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.bump();
        }
    }

    fn expect(&mut self, b: u8) -> Result<(), AssetError> {
        if self.peek() == Some(b) {
            self.bump();
            Ok(())
        } else {
            Err(self.bad(&format!("expected '{}'", b as char)))
        }
    }

    fn literal(&mut self, word: &str, value: Json) -> Result<Json, AssetError> {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(value)
        } else {
            Err(self.bad(&format!("expected '{word}'")))
        }
    }

    fn value(&mut self, depth: u32) -> Result<Json, AssetError> {
        if depth > MAX_DEPTH {
            // Not an arbitrary limit: without it, `[[[[[...` from a file
            // somebody else wrote overflows the stack, and that is not a
            // catchable error.
            return Err(self.bad("nested too deeply"));
        }
        match self.peek() {
            None => Err(self.bad("unexpected end of document")),
            Some(b'n') => self.literal("null", Json::Null),
            Some(b't') => self.literal("true", Json::Bool(true)),
            Some(b'f') => self.literal("false", Json::Bool(false)),
            Some(b'"') => self.string().map(Json::String),
            Some(b'[') => self.array(depth),
            Some(b'{') => self.object(depth),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(other) => Err(self.bad(&format!("unexpected '{}'", other as char))),
        }
    }

    fn array(&mut self, depth: u32) -> Result<Json, AssetError> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(Json::Array(items));
        }
        loop {
            self.skip_whitespace();
            items.push(self.value(depth + 1)?);
            self.skip_whitespace();
            match self.bump() {
                Some(b',') => {}
                Some(b']') => return Ok(Json::Array(items)),
                _ => return Err(self.bad("expected ',' or ']'")),
            }
        }
    }

    fn object(&mut self, depth: u32) -> Result<Json, AssetError> {
        self.expect(b'{')?;
        let mut members: Vec<(String, Json)> = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(Json::Object(members));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some(b'"') {
                // An unquoted key is the single most common hand-edit mistake,
                // so it is worth naming rather than reporting as "unexpected".
                return Err(self.bad("object keys must be quoted strings"));
            }
            let key = self.string()?;
            self.skip_whitespace();
            self.expect(b':')?;
            self.skip_whitespace();
            let value = self.value(depth + 1)?;
            members.push((key, value));
            self.skip_whitespace();
            match self.bump() {
                Some(b',') => {}
                Some(b'}') => return Ok(Json::Object(members)),
                _ => return Err(self.bad("expected ',' or '}'")),
            }
        }
    }

    fn string(&mut self) -> Result<String, AssetError> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let Some(b) = self.bump() else {
                return Err(self.bad("unterminated string"));
            };
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let Some(esc) = self.bump() else {
                        return Err(self.bad("unterminated escape"));
                    };
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => out.push(self.unicode_escape()?),
                        other => {
                            return Err(self.bad(&format!("unknown escape '\\{}'", other as char)))
                        }
                    }
                }
                // Raw control characters are not legal in a JSON string.
                0x00..=0x1f => return Err(self.bad("a raw control character in a string")),
                _ => {
                    // The input is a `&str`, so the bytes are valid UTF-8;
                    // copying them through keeps multi-byte characters intact
                    // without decoding them.
                    out.push(self.utf8_at(b)?);
                }
            }
        }
    }

    /// Copies one UTF-8 character whose first byte has already been consumed.
    fn utf8_at(&mut self, first: u8) -> Result<char, AssetError> {
        let extra = match first {
            0x00..=0x7f => 0,
            0xc0..=0xdf => 1,
            0xe0..=0xef => 2,
            0xf0..=0xf7 => 3,
            _ => return Err(self.bad("malformed UTF-8")),
        };
        let start = self.at - 1;
        for _ in 0..extra {
            if self.bump().is_none() {
                return Err(self.bad("malformed UTF-8"));
            }
        }
        std::str::from_utf8(&self.bytes[start..self.at])
            .ok()
            .and_then(|s| s.chars().next())
            .ok_or_else(|| self.bad("malformed UTF-8"))
    }

    fn unicode_escape(&mut self) -> Result<char, AssetError> {
        let high = self.hex4()?;
        // A character outside the basic plane is written as a surrogate pair,
        // and a lone surrogate is not a character. Exporters do emit pairs —
        // an emoji in a node name is enough.
        if (0xd800..0xdc00).contains(&high) {
            if !self.bytes[self.at..].starts_with(b"\\u") {
                return Err(self.bad("a high surrogate with no low surrogate after it"));
            }
            self.at += 2;
            let low = self.hex4()?;
            if !(0xdc00..0xe000).contains(&low) {
                return Err(
                    self.bad("a high surrogate followed by something that is not a low one")
                );
            }
            let c = 0x1_0000 + ((high - 0xd800) << 10) + (low - 0xdc00);
            return char::from_u32(c).ok_or_else(|| self.bad("not a character"));
        }
        if (0xdc00..0xe000).contains(&high) {
            return Err(self.bad("a low surrogate with no high surrogate before it"));
        }
        char::from_u32(high).ok_or_else(|| self.bad("not a character"))
    }

    fn hex4(&mut self) -> Result<u32, AssetError> {
        let mut value = 0;
        for _ in 0..4 {
            let Some(b) = self.bump() else {
                return Err(self.bad("a \\u escape needs four hex digits"));
            };
            let digit = match b {
                b'0'..=b'9' => u32::from(b - b'0'),
                b'a'..=b'f' => u32::from(b - b'a') + 10,
                b'A'..=b'F' => u32::from(b - b'A') + 10,
                _ => return Err(self.bad("a \\u escape needs four hex digits")),
            };
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn number(&mut self) -> Result<Json, AssetError> {
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.bump();
        }
        // JSON forbids a leading zero before another digit, and forbids a
        // leading '+' or '.'. `f64::from_str` accepts all three, so the shape
        // is checked here rather than delegated.
        match self.peek() {
            Some(b'0') => {
                self.bump();
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.bad("a number may not have a leading zero"));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.bump();
                }
            }
            _ => return Err(self.bad("expected a digit")),
        }
        if self.peek() == Some(b'.') {
            self.bump();
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.bad("a decimal point needs a digit after it"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.bump();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.bump();
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.bad("an exponent needs a digit"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.bump();
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.at]).unwrap_or("");
        text.parse::<f64>().map(Json::Number).map_err(|_| self.bad("not a number"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(text: &str) -> Json {
        parse(text).unwrap_or_else(|e| panic!("{text:?} should parse: {e}"))
    }
    fn err(text: &str) -> AssetError {
        parse(text).unwrap_err()
    }

    #[test]
    fn the_scalars_parse() {
        assert_eq!(ok("null"), Json::Null);
        assert_eq!(ok("true"), Json::Bool(true));
        assert_eq!(ok("false"), Json::Bool(false));
        assert_eq!(ok("0"), Json::Number(0.0));
        assert_eq!(ok("-1.5e3"), Json::Number(-1500.0));
        assert_eq!(ok(r#""hi""#), Json::String("hi".into()));
    }

    #[test]
    fn whitespace_anywhere_is_fine() {
        assert_eq!(
            ok(" \t\r\n [ 1 , 2 ] \n"),
            Json::Array(vec![Json::Number(1.0), Json::Number(2.0)])
        );
    }

    #[test]
    fn objects_keep_file_order() {
        // A `HashMap` would not, and the engine requires deterministic
        // iteration everywhere (NFR-06).
        let v = ok(r#"{"z":1,"a":2,"m":3}"#);
        let keys: Vec<&str> = v.as_object().unwrap().iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["z", "a", "m"]);
    }

    #[test]
    fn nested_structures_parse() {
        let v = ok(r#"{"a":[{"b":[1,2,{"c":null}]}]}"#);
        let c = v.get("a").unwrap().as_array().unwrap()[0].get("b").unwrap().as_array().unwrap()[2]
            .get("c")
            .unwrap();
        assert_eq!(*c, Json::Null);
    }

    #[test]
    fn empty_containers_parse() {
        assert_eq!(ok("[]"), Json::Array(Vec::new()));
        assert_eq!(ok("{}"), Json::Object(Vec::new()));
        assert_eq!(ok(r#"{"a":[],"b":{}}"#).get("b").unwrap().as_object().unwrap().len(), 0);
    }

    #[test]
    fn escapes_resolve() {
        assert_eq!(
            ok(r#""a\"b\\c\/d\be\ff\ng\rh\ti""#).as_str().unwrap(),
            "a\"b\\c/d\u{8}e\u{c}f\ng\rh\ti"
        );
        assert_eq!(ok(r#""Aé€""#).as_str().unwrap(), "A\u{e9}\u{20ac}");
    }

    #[test]
    fn a_surrogate_pair_becomes_one_character() {
        // An emoji in a node name is enough to hit this, and exporters do.
        assert_eq!(ok(r#""😀""#).as_str().unwrap(), "\u{1f600}");
    }

    #[test]
    fn a_lone_surrogate_is_rejected() {
        assert!(parse(r#""\ud83d""#).is_err(), "a high surrogate alone is not a character");
        assert!(parse(r#""\ude00""#).is_err(), "nor is a low one");
        assert!(parse(r#""\ud83dA""#).is_err());
    }

    #[test]
    fn multi_byte_characters_survive() {
        assert_eq!(ok("\"héllo wörld — ok\"").as_str().unwrap(), "héllo wörld — ok");
    }

    #[test]
    fn the_tolerances_other_parsers_allow_are_rejected() {
        // A tolerant parser accepts files other tools reject, so a model that
        // loads here and nowhere else looks like everyone else's bug.
        for text in [
            "[1,2,]",         // trailing comma in an array
            r#"{"a":1,}"#,    // trailing comma in an object
            "{a:1}",          // unquoted key
            "'a'",            // single quotes
            "[1] // comment", // comments
            "NaN",
            "Infinity",
            "01", // leading zero
            "+1",
            ".5",
            "1.",
            "1e",
            "1e+",
            "--1",
            "{\"a\" 1}", // missing colon
            "[1 2]",     // missing comma
            "",
        ] {
            assert!(parse(text).is_err(), "{text:?} should have been rejected");
        }
    }

    #[test]
    fn trailing_data_is_rejected() {
        assert!(parse("{} {}").is_err());
        assert!(parse("1 2").is_err());
    }

    #[test]
    fn a_raw_control_character_in_a_string_is_rejected() {
        assert!(parse("\"a\nb\"").is_err(), "a literal newline is not legal in a JSON string");
        assert!(parse("\"a\tb\"").is_err());
    }

    #[test]
    fn an_unterminated_value_is_rejected_rather_than_truncated() {
        for text in ["[1,2", "{\"a\":1", "\"abc", "\"\\", "\"\\u00"] {
            assert!(parse(text).is_err(), "{text:?}");
        }
    }

    #[test]
    fn errors_name_the_line() {
        let e = err("{\n  \"a\": 1,\n  \"b\": oops\n}");
        assert!(e.to_string().contains("line 3"), "{e}");
    }

    #[test]
    fn deep_nesting_is_refused_rather_than_overflowing_the_stack() {
        // A stack overflow is not a catchable error, and this crate reads files
        // somebody else wrote.
        let deep = "[".repeat(10_000) + &"]".repeat(10_000);
        let e = parse(&deep).unwrap_err();
        assert!(e.to_string().contains("deep"), "{e}");

        // And just inside the limit still works.
        let fine = "[".repeat(100) + &"]".repeat(100);
        assert!(parse(&fine).is_ok());
    }

    #[test]
    fn as_index_rejects_what_cannot_be_an_index() {
        // Every count and index in glTF is a non-negative integer. Truncating
        // -1 or 2.5 into one is how a malformed file becomes a panic later.
        assert_eq!(ok("3").as_index(), Some(3));
        assert_eq!(ok("0").as_index(), Some(0));
        assert_eq!(ok("-1").as_index(), None);
        assert_eq!(ok("2.5").as_index(), None);
        assert_eq!(ok("1e400").as_index(), None, "infinite after parsing");
        assert_eq!(ok("null").as_index(), None);
    }

    #[test]
    fn accessors_return_none_for_the_wrong_type() {
        let v = ok(r#"{"n":1,"s":"x","b":true,"a":[],"o":{}}"#);
        assert!(v.get("n").unwrap().as_str().is_none());
        assert!(v.get("s").unwrap().as_f64().is_none());
        assert!(v.get("b").unwrap().as_array().is_none());
        assert!(v.get("a").unwrap().as_object().is_none());
        assert!(v.get("o").unwrap().as_bool().is_none());
        assert!(v.get("missing").is_none());
        assert!(Json::Null.get("anything").is_none());
    }
}
