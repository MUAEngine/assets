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

// ---------------------------------------------------------------------------
// glTF 2.0
// ---------------------------------------------------------------------------

use mua_assets::{gltf, ImageSource};

/// Every fixture below is the same quad: four vertices, two triangles, UVs
/// stored as normalized `u16`, under a parent node that translates by
/// (1,2,3) and scales by 2, with a second child rotated a quarter turn.
fn check_quad(scene: &mua_assets::Scene) {
    assert_eq!(scene.validate(), None);

    // The hierarchy must be there: a parent that places two children, which is
    // what the fixture describes and what an importer that bakes transforms
    // into vertices would have thrown away.
    assert_eq!(scene.roots.len(), 1, "one root");
    assert_eq!(scene.nodes.len(), 3, "a parent and two children");
    assert_eq!(scene.nodes[scene.roots[0]].children.len(), 2);

    // Everything below is about placement, so it is checked on a flattened
    // copy — the same operation the renderer's lowering pass does per frame.
    let mut scene = scene.clone();
    scene.flatten();
    let scene = &scene;
    assert_eq!(scene.meshes.len(), 2, "two nodes share one mesh");
    assert_eq!(scene.triangle_count(), 4);
    assert_eq!(scene.materials.len(), 1);
    assert_eq!(scene.images.len(), 1);

    let m = &scene.meshes[0];
    assert_eq!(m.positions.len(), 4);
    // The quad spans ±0.5, scaled by 2 and moved to (1,2,3): x from 0 to 2.
    let (lo, hi) = m.bounds().expect("bounds");
    assert!((lo.x - 0.0).abs() < 1e-5 && (hi.x - 2.0).abs() < 1e-5, "{lo:?} {hi:?}");
    assert!((lo.z - 3.0).abs() < 1e-5, "z should be the parent's 3: {lo:?}");

    // Normalized u16 UVs must land in [0,1], not in the tens of thousands.
    for uv in &m.uvs {
        assert!((0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y), "{uv:?}");
    }
    assert!(m.uvs.iter().any(|uv| uv.x > 0.9), "a UV should reach 1: {:?}", m.uvs);

    // Uniform scale leaves the normal alone.
    for n in &m.normals {
        assert!((n.z - 1.0).abs() < 1e-4, "{n:?}");
    }

    let mat = &scene.materials[0];
    assert_eq!(mat.name, "painted");
    assert!((mat.diffuse.z - 0.8).abs() < 1e-5);
    assert!((mat.metallic - 0.25).abs() < 1e-5);
    assert!((mat.roughness - 0.75).abs() < 1e-5);
    assert_eq!(mat.diffuse_map, Some(0));

    // The rotated sibling: a quarter turn about Y puts the quad in the ZY
    // plane, so its X extent collapses.
    let spun = &scene.meshes[1];
    let (slo, shi) = spun.bounds().expect("bounds");
    assert!((shi.x - slo.x).abs() < 1e-4, "the rotated quad should be edge-on: {slo:?} {shi:?}");
}

#[test]
fn a_gltf_with_embedded_buffers_loads() {
    let scene = gltf::load(data("quad.gltf")).expect("loads");
    check_quad(&scene);
    // A data: URI image arrives as bytes, already in hand.
    match &scene.images[0].source {
        ImageSource::Embedded(bytes) => assert!(bytes.starts_with(b"\x89PNG")),
        other @ ImageSource::Path(_) => panic!("expected embedded bytes, got {other:?}"),
    }
}

#[test]
fn a_glb_loads_and_agrees_with_the_gltf_it_was_built_from() {
    // Same geometry, different container. If the BIN chunk were being read at
    // the wrong offset — the classic GLB bug, since chunks are four-byte
    // padded — the positions would differ.
    let from_glb = gltf::load(data("quad.glb")).expect("loads");
    check_quad(&from_glb);
    match &from_glb.images[0].source {
        ImageSource::Embedded(bytes) => assert!(bytes.starts_with(b"\x89PNG")),
        other @ ImageSource::Path(_) => panic!("expected embedded bytes, got {other:?}"),
    }

    let from_gltf = gltf::load(data("quad.gltf")).expect("loads");
    for (a, b) in from_glb.meshes.iter().zip(from_gltf.meshes.iter()) {
        assert_eq!(a.positions, b.positions, "GLB and glTF disagree");
        assert_eq!(a.indices, b.indices);
    }
}

#[test]
fn the_container_is_chosen_by_content_not_by_extension() {
    // A GLB named .gltf is a common mistake, and the magic number is
    // unambiguous, so there is no reason to fail on it.
    let dir = std::env::temp_dir().join("mua-assets-misnamed");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let misnamed = dir.join("actually-a-glb.gltf");
    std::fs::copy(data("quad.glb"), &misnamed).expect("copy");
    let scene = gltf::load(&misnamed).expect("loads despite the wrong extension");
    assert_eq!(scene.triangle_count(), 4);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn an_external_buffer_and_texture_resolve_relative_to_the_file() {
    // The buffer URI is percent-encoded ("quad%20data.bin") and the texture is
    // in a subfolder. Both are routine, and both break a loader that joins
    // paths without decoding.
    let scene = gltf::load(data("external.gltf")).expect("loads");
    check_quad(&scene);
    assert_eq!(
        scene.images[0].source,
        ImageSource::Path("textures/paint.png".to_owned()),
        "an external image stays a path until something decodes it"
    );
}

#[test]
fn a_missing_external_buffer_names_the_file_it_could_not_read() {
    let dir = std::env::temp_dir().join("mua-assets-no-bin");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let gltf_path = dir.join("lonely.gltf");
    std::fs::copy(data("external.gltf"), &gltf_path).expect("copy");
    // The .bin is deliberately not copied.
    let e = gltf::load(&gltf_path).unwrap_err();
    assert!(e.to_string().contains("quad data.bin"), "{e}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_truncated_glb_is_refused_rather_than_read_as_garbage() {
    let dir = std::env::temp_dir().join("mua-assets-truncated");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let whole = std::fs::read(data("quad.glb")).expect("read");
    let path = dir.join("cut.glb");
    std::fs::write(&path, &whole[..whole.len() / 2]).expect("write");
    assert!(gltf::load(&path).is_err(), "half a GLB must not parse");
    std::fs::remove_dir_all(&dir).ok();
}
