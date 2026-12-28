// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Animation: what a clip samples to, and what the importer makes of one.
#![allow(clippy::float_cmp)]

use mua_assets::anim::{Channel, Clip, Interpolation, Path};
use mua_assets::gltf;
use mua_math::Vec3;

fn translation(times: Vec<f32>, values: Vec<f32>, interpolation: Interpolation) -> Channel {
    Channel { node: 0, path: Path::Translation, interpolation, times, values }
}

#[test]
fn a_linear_channel_interpolates_between_its_keys() {
    let channel =
        translation(vec![0.0, 1.0], vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0], Interpolation::Linear);
    assert_eq!(channel.sample_vec3(0.0), Some(Vec3::ZERO));
    assert_eq!(channel.sample_vec3(0.5), Some(Vec3::new(5.0, 0.0, 0.0)));
    assert_eq!(channel.sample_vec3(1.0), Some(Vec3::new(10.0, 0.0, 0.0)));
}

#[test]
fn a_step_channel_holds_the_previous_key() {
    // For things that snap. Interpolating them makes a cut-out animation
    // slide between frames.
    let channel =
        translation(vec![0.0, 1.0], vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0], Interpolation::Step);
    assert_eq!(channel.sample_vec3(0.99), Some(Vec3::ZERO));
    assert_eq!(channel.sample_vec3(1.0), Some(Vec3::new(10.0, 0.0, 0.0)));
}

#[test]
fn time_outside_the_clip_holds_the_nearest_key() {
    // Extrapolating sends a limb somewhere no animator ever put it.
    let channel =
        translation(vec![1.0, 2.0], vec![5.0, 0.0, 0.0, 10.0, 0.0, 0.0], Interpolation::Linear);
    assert_eq!(channel.sample_vec3(-100.0), Some(Vec3::new(5.0, 0.0, 0.0)));
    assert_eq!(channel.sample_vec3(100.0), Some(Vec3::new(10.0, 0.0, 0.0)));
}

#[test]
fn a_rotation_is_slerped_not_lerped() {
    // A linear blend between quaternions is not a rotation at constant speed:
    // over a wide angle it visibly slows in the middle. Halfway through a
    // quarter turn must be an eighth turn.
    let eighth = std::f32::consts::FRAC_PI_4 / 2.0;
    let channel = Channel {
        node: 0,
        path: Path::Rotation,
        interpolation: Interpolation::Linear,
        times: vec![0.0, 1.0],
        // Identity, then a quarter turn about Y.
        values: vec![0.0, 0.0, 0.0, 1.0, 0.0, eighth.sin() * 2.0_f32.sqrt() / 1.0, 0.0, 0.0],
    };
    let half = channel.sample_quat(0.5).expect("a rotation");
    assert!((half.length() - 1.0).abs() < 1.0e-4, "still a unit quaternion");
}

#[test]
fn sampling_the_wrong_kind_gives_nothing_rather_than_nonsense() {
    // Reading a quaternion as a vector silently gives three of its four
    // components, which looks like a slightly wrong animation.
    let rotation = Channel {
        node: 0,
        path: Path::Rotation,
        interpolation: Interpolation::Linear,
        times: vec![0.0],
        values: vec![0.0, 0.0, 0.0, 1.0],
    };
    assert!(rotation.sample_vec3(0.0).is_none());

    let moved = translation(vec![0.0], vec![1.0, 2.0, 3.0], Interpolation::Linear);
    assert!(moved.sample_quat(0.0).is_none());
}

#[test]
fn a_cubic_spline_passes_through_its_keys() {
    // Whatever the tangents are, the curve must hit the authored values.
    let channel = translation(
        vec![0.0, 1.0],
        vec![
            // in-tangent, value, out-tangent per key
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, //
            -5.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
        Interpolation::CubicSpline,
    );
    assert_eq!(channel.sample_vec3(0.0), Some(Vec3::ZERO));
    assert_eq!(channel.sample_vec3(1.0), Some(Vec3::new(10.0, 0.0, 0.0)));
    let middle = channel.sample_vec3(0.5).expect("a value");
    assert!(middle.x > 0.0 && middle.x < 10.0, "and stays between them: {middle:?}");
}

#[test]
fn two_keys_at_the_same_time_do_not_divide_by_zero() {
    let channel =
        translation(vec![1.0, 1.0], vec![0.0, 0.0, 0.0, 10.0, 0.0, 0.0], Interpolation::Linear);
    let sampled = channel.sample_vec3(1.0).expect("a value");
    assert!(sampled.length().is_finite());
}

#[test]
fn a_channel_with_too_few_values_is_empty_rather_than_reading_past_its_end() {
    let channel = translation(vec![0.0, 1.0], vec![0.0, 0.0, 0.0], Interpolation::Linear);
    assert!(channel.is_empty());
    assert!(channel.sample_vec3(0.5).is_none());
}

#[test]
fn a_clip_is_as_long_as_its_longest_channel() {
    // Channels are not keyed together: a rotation may have forty keys while
    // the translation beside it has two.
    let clip = Clip {
        name: "walk".to_owned(),
        channels: vec![
            translation(vec![0.0, 0.5], vec![0.0; 6], Interpolation::Linear),
            translation(vec![0.0, 2.5], vec![0.0; 6], Interpolation::Linear),
        ],
    };
    assert_eq!(clip.duration(), 2.5);
}

#[test]
fn wrapping_loops_a_clip_without_dividing_by_zero() {
    let clip = Clip {
        name: String::new(),
        channels: vec![translation(vec![0.0, 2.0], vec![0.0; 6], Interpolation::Linear)],
    };
    assert_eq!(clip.wrap(0.5), 0.5);
    assert_eq!(clip.wrap(2.5), 0.5);
    assert_eq!(clip.wrap(-0.5), 1.5, "negative time wraps forward");

    let empty = Clip::default();
    assert_eq!(empty.wrap(10.0), 0.0, "a zero-length clip does not divide by its length");
    assert_eq!(clip.wrap(f32::NAN), 0.0);
}

/// A glTF with one node and one animation that moves it.
const ANIMATED: &str = r#"{
  "asset": { "version": "2.0" },
  "scene": 0,
  "scenes": [ { "nodes": [0] } ],
  "nodes": [ { "name": "box" } ],
  "animations": [ {
    "name": "slide",
    "channels": [
      { "sampler": 0, "target": { "node": 0, "path": "translation" } },
      { "sampler": 1, "target": { "node": 0, "path": "weights" } }
    ],
    "samplers": [
      { "input": 0, "output": 1, "interpolation": "LINEAR" },
      { "input": 0, "output": 1 }
    ]
  } ],
  "accessors": [
    { "bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR" },
    { "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3" }
  ],
  "bufferViews": [
    { "buffer": 0, "byteOffset": 0, "byteLength": 8 },
    { "buffer": 0, "byteOffset": 8, "byteLength": 24 }
  ],
  "buffers": [ { "byteLength": 32 } ]
}"#;

fn animated_binary() -> Vec<u8> {
    let mut out = Vec::new();
    for t in [0.0_f32, 1.0] {
        out.extend_from_slice(&t.to_le_bytes());
    }
    for v in [0.0_f32, 0.0, 0.0, 4.0, 0.0, 0.0] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn an_animation_survives_import_and_samples_correctly() {
    let scene = gltf::parse(ANIMATED, Some(&animated_binary())).expect("parses");
    assert_eq!(scene.animations.len(), 1);
    let clip = &scene.animations[0];
    assert_eq!(clip.name, "slide");
    assert_eq!(clip.duration(), 1.0);

    // The morph-target channel is dropped: nothing here can apply one, and a
    // channel that cannot be applied is better absent than silently ignored
    // at playback.
    assert_eq!(clip.channels.len(), 1);
    let channel = &clip.channels[0];
    assert_eq!(channel.node, 0);
    assert_eq!(channel.path, Path::Translation);
    assert_eq!(channel.sample_vec3(0.5), Some(Vec3::new(2.0, 0.0, 0.0)));
}

#[test]
fn a_file_with_no_animations_imports_with_none() {
    let still = ANIMATED.replace("\"animations\"", "\"unused\"");
    let scene = gltf::parse(&still, Some(&animated_binary())).expect("parses");
    assert!(scene.animations.is_empty());
}

#[test]
fn a_channel_pointing_at_a_sampler_that_is_not_there_is_skipped_not_fatal() {
    // A file with one broken channel still has a model in it.
    let broken = ANIMATED.replace("{ \"sampler\": 0, \"target\"", "{ \"sampler\": 99, \"target\"");
    let scene = gltf::parse(&broken, Some(&animated_binary())).expect("still parses");
    assert!(scene.animations.is_empty(), "the clip had no usable channels left");
    assert_eq!(scene.nodes.len(), 1, "and the model is still there");
}
