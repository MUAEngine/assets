// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Reading real files from disk, including MTL resolution.
//!
//! The unit tests parse strings. This exercises the part that only a
//! filesystem can: finding the MTL file next to the OBJ, and surviving when
//! it is not there.

use std::path::{Path, PathBuf};

use mua_assets::obj;

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

#[test]
fn a_cube_with_a_material_library_loads_completely() {
    let scene = obj::load(data("cube.obj")).expect("loads");
    assert_eq!(scene.validate(), None);

    assert_eq!(scene.triangle_count(), 12, "6 quads");
    assert_eq!(scene.materials.len(), 2);
    assert_eq!(scene.materials[0].name, "red");
    assert!(scene.materials[0].diffuse.x > 0.5, "red is red");

    // Two materials means two meshes, because a draw call has one material.
    assert_eq!(scene.meshes.len(), 2);
    assert_eq!(scene.meshes[0].material, Some(0));
    assert_eq!(scene.meshes[1].material, Some(1));

    let (lo, hi) = scene.bounds().expect("has bounds");
    assert!((hi.x - 0.5).abs() < 1e-6 && (lo.x + 0.5).abs() < 1e-6, "{lo:?} {hi:?}");
}

#[test]
fn every_cube_vertex_carries_the_face_normal_it_was_given() {
    let scene = obj::load(data("cube.obj")).expect("loads");
    for mesh in &scene.meshes {
        for n in &mesh.normals {
            // Per-face normals on an axis-aligned cube: exactly one axis.
            let axes = [n.x, n.y, n.z].iter().filter(|c| c.abs() > 0.5).count();
            assert_eq!(axes, 1, "not an axis-aligned face normal: {n:?}");
        }
    }
}

#[test]
fn a_missing_material_library_still_yields_geometry() {
    // Models routinely arrive without their MTL file. The triangles are the
    // part worth having.
    let dir = std::env::temp_dir().join("mua-assets-no-mtl");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let obj_path = dir.join("lonely.obj");
    std::fs::write(&obj_path, "mtllib gone.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl x\nf 1 2 3\n")
        .expect("write");

    let scene = obj::load(&obj_path).expect("loads despite the missing library");
    assert_eq!(scene.triangle_count(), 1);
    assert!(scene.materials.is_empty());
    assert_eq!(scene.meshes[0].material, None);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_missing_obj_file_is_an_error_naming_the_cause() {
    let e = obj::load(data("there-is-no-such-file.obj")).unwrap_err();
    assert!(e.to_string().contains("could not read"), "{e}");
}
