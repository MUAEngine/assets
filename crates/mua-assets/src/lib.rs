// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Mesh import for MUA Engine.
//!
//! # Which formats, and why
//!
//! | Format | Status | Reasoning |
//! |--------|--------|-----------|
//! | **OBJ** | **working** | Text, fully specified, no dependency. Every tool exports it. |
//! | **MTL** | **working** | OBJ's companion material format. |
//! | **glTF 2.0** | **working** | `.gltf` and `.glb`, node hierarchy, sparse accessors, metallic-roughness materials. The modern open standard, and what [non-goal N4] names. |
//! | FBX | **not planned** — see below | |
//! | **PNG** | **working** | Textures. Every colour type and bit depth except interlaced. |
//! | JPEG | not planned for now | Thousands of lines for a correct decoder; re-export as PNG. |
//! | USD | planned, later | |
//!
//! ## On FBX
//!
//! FBX is a **proprietary Autodesk format**. The binary form is undocumented;
//! every open implementation is reverse-engineered and breaks when Autodesk
//! changes the version. Using the official SDK means a closed-source binary
//! dependency, which is incompatible with this project being MIT.
//!
//! So FBX is not planned, and the honest recommendation is: **export to glTF
//! or OBJ**. Blender, Maya, 3ds Max and Houdini all do, and glTF carries more
//! than FBX does for a runtime — PBR materials, skins, animations — in a
//! format whose specification is public.
//!
//! Saying "FBX support is coming" would be the easy answer and would not be
//! true.
//!
//! [non-goal N4]: https://github.com/MUAEngine/docs/blob/main/analysis/01-goals-and-non-goals.md
//!
//! # Example
//!
//! ```
//! use mua_assets::obj;
//!
//! let source = "\
//! v 0 0 0
//! v 1 0 0
//! v 0 1 0
//! f 1 2 3
//! ";
//! let scene = obj::parse(source).unwrap();
//! assert_eq!(scene.meshes.len(), 1);
//! assert_eq!(scene.meshes[0].positions.len(), 3);
//! assert_eq!(scene.meshes[0].indices, vec![0, 1, 2]);
//! // No normals in the file, so they are generated.
//! assert_eq!(scene.meshes[0].normals.len(), 3);
//! ```

pub mod anim;
pub mod audio;
mod base64;
mod error;
pub mod gltf;
pub mod image;
mod inflate;
pub mod json;
mod mesh;
pub mod mtl;
pub mod obj;
pub mod ogg;
pub mod wav;

pub use anim::{Channel, Clip, Interpolation};
pub use error::{AssetError, Location};
pub use image::Texture;
pub use mesh::{
    generate_normals_by_position, Image, ImageSource, Material, Mesh, Node, Scene, Skin,
    JOINT_NOT_IMPORTED,
};
pub use wav::Audio;
