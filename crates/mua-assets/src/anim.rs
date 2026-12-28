// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Animation clips, as a file describes them.
//!
//! This module is **data and sampling** — what the keyframes are, and what
//! value a channel has at a given time. Applying that to a live hierarchy is
//! the scene's job, because the scene is the thing animation drives.
//!
//! # What a clip is
//!
//! A list of [`Channel`]s, each one targeting a node's translation, rotation
//! or scale, each with its own times. Channels are **not** keyed together:
//! glTF lets a rotation have forty keys while the translation beside it has
//! two, and collapsing that into one timeline would invent keys that nobody
//! authored.
//!
//! # What is not here
//!
//! **Skinning.** A clip moves nodes; it does not deform a mesh around a
//! skeleton. Joints and weights need a vertex format that carries them, which
//! is a change to the renderer rather than to the importer — see the
//! [gap analysis](https://github.com/MUAEngine/docs/blob/main/analysis/10-game-gap.md).
//! A segmented character — the kind a 1990s arcade game used — animates
//! correctly with what is here.
//!
//! **Morph targets.** The same reasoning: a vertex path that does not exist.

use mua_math::{Quat, Vec3};

/// Which part of a node's transform a channel drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// Position, in the parent's space.
    Translation,
    /// Orientation.
    Rotation,
    /// Scale, per axis.
    Scale,
}

/// How values between keys are found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Straight line between keys. Slerp, for rotations.
    #[default]
    Linear,
    /// Hold the previous key until the next one. For things that snap —
    /// a visibility flip, a frame of a cut-out animation.
    Step,
    /// Cubic Hermite, with an in- and out-tangent stored beside each value.
    CubicSpline,
}

/// One node's one property, over time.
#[derive(Clone, Debug, PartialEq)]
pub struct Channel {
    /// Index into the imported scene's nodes.
    pub node: usize,
    /// What it drives.
    pub path: Path,
    /// How to interpolate.
    pub interpolation: Interpolation,
    /// Key times in seconds, ascending.
    pub times: Vec<f32>,
    /// Key values, three floats per key for translation and scale, four for
    /// rotation — and three times that for `CubicSpline`, which stores an
    /// in-tangent and an out-tangent around each value.
    pub values: Vec<f32>,
}

impl Channel {
    /// How many floats one key holds.
    #[must_use]
    pub const fn stride(&self) -> usize {
        match self.path {
            Path::Rotation => 4,
            Path::Translation | Path::Scale => 3,
        }
    }

    /// How many keys it has.
    #[must_use]
    pub fn key_count(&self) -> usize {
        self.times.len()
    }

    /// `true` when the channel cannot produce a value.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        let needed = if self.interpolation == Interpolation::CubicSpline { 3 } else { 1 };
        self.times.is_empty() || self.values.len() < self.times.len() * self.stride() * needed
    }

    /// When the last key is.
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.times.last().copied().unwrap_or(0.0)
    }

    /// The translation or scale at `time`.
    ///
    /// Returns `None` for a rotation channel, so a caller cannot read a
    /// quaternion as a vector and get three of its four components.
    #[must_use]
    pub fn sample_vec3(&self, time: f32) -> Option<Vec3> {
        if self.path == Path::Rotation || self.is_empty() {
            return None;
        }
        let (a, b, t) = self.span(time);
        let left = self.value3(a);
        if t <= 0.0 || a == b {
            return Some(left);
        }
        match self.interpolation {
            Interpolation::Step => Some(left),
            Interpolation::Linear => Some(left + (self.value3(b) - left) * t),
            Interpolation::CubicSpline => {
                let dt = self.times[b] - self.times[a];
                Some(hermite3(
                    self.value3(a),
                    self.out_tangent3(a) * dt,
                    self.value3(b),
                    self.in_tangent3(b) * dt,
                    t,
                ))
            }
        }
    }

    /// The rotation at `time`.
    #[must_use]
    pub fn sample_quat(&self, time: f32) -> Option<Quat> {
        if self.path != Path::Rotation || self.is_empty() {
            return None;
        }
        let (a, b, t) = self.span(time);
        let left = self.value4(a);
        if t <= 0.0 || a == b {
            return Some(left.normalize());
        }
        match self.interpolation {
            Interpolation::Step => Some(left.normalize()),
            // Slerp, not lerp: a linear blend between two quaternions is not a
            // rotation at constant speed, and over a wide angle it visibly
            // slows in the middle.
            Interpolation::Linear => Some(left.normalize().slerp(self.value4(b).normalize(), t)),
            Interpolation::CubicSpline => {
                let dt = self.times[b] - self.times[a];
                // Hermite on the components, then renormalized. The
                // specification says exactly this: the result of a cubic spline
                // on a quaternion is not a unit quaternion until it is made
                // one.
                let left_out = self.out_tangent4(a);
                let right_in = self.in_tangent4(b);
                let q = hermite4(
                    [left.x, left.y, left.z, left.w],
                    scale4(left_out, dt),
                    {
                        let r = self.value4(b);
                        [r.x, r.y, r.z, r.w]
                    },
                    scale4(right_in, dt),
                    t,
                );
                Some(Quat::new(q[0], q[1], q[2], q[3]).normalize())
            }
        }
    }

    /// The keys either side of `time`, and how far between them it is.
    ///
    /// Before the first key and after the last, the nearest key is held. A
    /// clip that extrapolated past its ends would send a limb somewhere no
    /// animator ever put it.
    fn span(&self, time: f32) -> (usize, usize, f32) {
        let last = self.times.len() - 1;
        if time <= self.times[0] {
            return (0, 0, 0.0);
        }
        if time >= self.times[last] {
            return (last, last, 0.0);
        }
        // Linear scan. Clips have tens of keys, a frame samples each channel
        // once, and a binary search here would be a cache miss to save a dozen
        // comparisons.
        let mut b = 1;
        while b < last && self.times[b] < time {
            b += 1;
        }
        let a = b - 1;
        let span = self.times[b] - self.times[a];
        // Two keys at the same time is a legal file and a division by zero.
        let t = if span > 0.0 { (time - self.times[a]) / span } else { 0.0 };
        (a, b, t.clamp(0.0, 1.0))
    }

    /// Where key `index`'s value starts in `values`.
    fn offset(&self, index: usize) -> usize {
        let stride = self.stride();
        if self.interpolation == Interpolation::CubicSpline {
            // in-tangent, value, out-tangent — the value is the middle third.
            index * stride * 3 + stride
        } else {
            index * stride
        }
    }

    fn value3(&self, index: usize) -> Vec3 {
        let at = self.offset(index);
        Vec3::new(self.values[at], self.values[at + 1], self.values[at + 2])
    }

    fn value4(&self, index: usize) -> Quat {
        let at = self.offset(index);
        Quat::new(self.values[at], self.values[at + 1], self.values[at + 2], self.values[at + 3])
    }

    fn in_tangent3(&self, index: usize) -> Vec3 {
        let at = index * self.stride() * 3;
        Vec3::new(self.values[at], self.values[at + 1], self.values[at + 2])
    }

    fn out_tangent3(&self, index: usize) -> Vec3 {
        let at = index * self.stride() * 3 + self.stride() * 2;
        Vec3::new(self.values[at], self.values[at + 1], self.values[at + 2])
    }

    fn in_tangent4(&self, index: usize) -> [f32; 4] {
        let at = index * self.stride() * 3;
        [self.values[at], self.values[at + 1], self.values[at + 2], self.values[at + 3]]
    }

    fn out_tangent4(&self, index: usize) -> [f32; 4] {
        let at = index * self.stride() * 3 + self.stride() * 2;
        [self.values[at], self.values[at + 1], self.values[at + 2], self.values[at + 3]]
    }
}

/// A named set of channels — one animation a file described.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Clip {
    /// Name, from the file. Empty when it had none.
    pub name: String,
    /// The channels, in file order.
    pub channels: Vec<Channel>,
}

impl Clip {
    /// How long the longest channel runs for.
    #[must_use]
    pub fn duration(&self) -> f32 {
        self.channels.iter().fold(0.0_f32, |longest, c| longest.max(c.duration()))
    }

    /// `true` when it drives nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.channels.iter().all(Channel::is_empty)
    }

    /// Wraps `time` into the clip's length, for looping playback.
    ///
    /// A zero-length clip returns zero rather than dividing by it.
    #[must_use]
    pub fn wrap(&self, time: f32) -> f32 {
        let duration = self.duration();
        if duration <= 0.0 || !time.is_finite() {
            return 0.0;
        }
        time.rem_euclid(duration)
    }
}

/// Cubic Hermite on three components.
fn hermite3(p0: Vec3, m0: Vec3, p1: Vec3, m1: Vec3, t: f32) -> Vec3 {
    let (h00, h10, h01, h11) = hermite_basis(t);
    p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11
}

/// Cubic Hermite on four components.
fn hermite4(p0: [f32; 4], m0: [f32; 4], p1: [f32; 4], m1: [f32; 4], t: f32) -> [f32; 4] {
    let (h00, h10, h01, h11) = hermite_basis(t);
    let mut out = [0.0; 4];
    for i in 0..4 {
        out[i] = p0[i] * h00 + m0[i] * h10 + p1[i] * h01 + m1[i] * h11;
    }
    out
}

fn scale4(v: [f32; 4], by: f32) -> [f32; 4] {
    [v[0] * by, v[1] * by, v[2] * by, v[3] * by]
}

/// The four Hermite basis functions at `t`.
fn hermite_basis(t: f32) -> (f32, f32, f32, f32) {
    let t2 = t * t;
    let t3 = t2 * t;
    (2.0 * t3 - 3.0 * t2 + 1.0, t3 - 2.0 * t2 + t, -2.0 * t3 + 3.0 * t2, t3 - t2)
}
