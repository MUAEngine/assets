// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! What an import produces.

use mua_math::{Vec2, Vec3};

/// A surface appearance.
///
/// Only the fields OBJ's MTL actually carries. A format with PBR materials
/// will need more, and adding them is a different change from this one.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    /// Name, as written in the MTL file.
    pub name: String,
    /// Diffuse colour, linear RGB in `[0, 1]`.
    pub diffuse: Vec3,
    /// Specular colour.
    pub specular: Vec3,
    /// Specular exponent.
    pub shininess: f32,
    /// Opacity in `[0, 1]`.
    pub opacity: f32,
    /// Diffuse texture path, relative to the MTL file.
    pub diffuse_map: Option<String>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".to_owned(),
            // Mid grey, not white: an unlit white surface is indistinguishable
            // from a blown-out one, and a missing material should look like a
            // missing material.
            diffuse: Vec3::new(0.7, 0.7, 0.7),
            specular: Vec3::ZERO,
            shininess: 0.0,
            opacity: 1.0,
            diffuse_map: None,
        }
    }
}

/// Triangle geometry, in the engine's structure-of-arrays form.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// Name, from the OBJ `o` or `g` statement.
    pub name: String,
    /// Vertex positions.
    pub positions: Vec<Vec3>,
    /// Vertex normals, unit length. Always the same length as `positions`.
    pub normals: Vec<Vec3>,
    /// Texture coordinates. Always the same length as `positions`.
    pub uvs: Vec<Vec2>,
    /// Triangle indices, three per triangle.
    pub indices: Vec<u32>,
    /// Index into [`Scene::materials`], if the mesh named one.
    pub material: Option<usize>,
}

impl Mesh {
    /// Number of vertices.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Axis-aligned bounds, or `None` when empty.
    #[must_use]
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let first = *self.positions.first()?;
        Some(self.positions.iter().fold((first, first), |(lo, hi), &p| (lo.min(p), hi.max(p))))
    }

    /// Checks internal consistency.
    ///
    /// Returns a description of the first problem, or `None`. An imported mesh
    /// comes from a file somebody else wrote, so this runs on every import
    /// rather than on request.
    #[must_use]
    pub fn validate(&self) -> Option<String> {
        let n = self.positions.len();
        if self.normals.len() != n {
            return Some(format!("{} normals for {n} positions", self.normals.len()));
        }
        if self.uvs.len() != n {
            return Some(format!("{} uvs for {n} positions", self.uvs.len()));
        }
        if self.indices.len() % 3 != 0 {
            return Some(format!("{} indices is not a multiple of 3", self.indices.len()));
        }
        if let Some(&bad) = self.indices.iter().find(|&&i| i as usize >= n) {
            return Some(format!("index {bad} is out of range for {n} vertices"));
        }
        if let Some((i, p)) = self
            .positions
            .iter()
            .enumerate()
            .find(|(_, p)| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
        {
            return Some(format!("position {i} is not finite: {p:?}"));
        }
        if let Some((i, v)) =
            self.normals.iter().enumerate().find(|(_, v)| (v.length() - 1.0).abs() > 1.0e-2)
        {
            return Some(format!("normal {i} is not unit length: {}", v.length()));
        }
        None
    }

    /// Scales and centres the mesh so its largest dimension is `size`.
    ///
    /// Models arrive in wildly different units — metres, centimetres, inches,
    /// whatever the artist's scene used — and OBJ records none of it. Without
    /// normalizing, a loaded model is either invisible or fills the screen.
    pub fn normalize_scale(&mut self, size: f32) {
        let Some((lo, hi)) = self.bounds() else { return };
        let centre = (lo + hi) * 0.5;
        let extent = hi - lo;
        let largest = extent.x.max(extent.y).max(extent.z);
        if largest <= 1.0e-6 {
            return;
        }
        let scale = size / largest;
        for p in &mut self.positions {
            *p = (*p - centre) * scale;
        }
    }
}

/// Everything one file contained.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scene {
    /// Meshes, in file order.
    pub meshes: Vec<Mesh>,
    /// Materials referenced by the meshes.
    pub materials: Vec<Material>,
}

impl Scene {
    /// Total vertices.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.meshes.iter().map(Mesh::vertex_count).sum()
    }

    /// Total triangles.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.meshes.iter().map(Mesh::triangle_count).sum()
    }

    /// Bounds across every mesh.
    #[must_use]
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        self.meshes
            .iter()
            .filter_map(Mesh::bounds)
            .reduce(|(alo, ahi), (blo, bhi)| (alo.min(blo), ahi.max(bhi)))
    }

    /// Validates every mesh, naming which one failed.
    #[must_use]
    pub fn validate(&self) -> Option<String> {
        for (i, m) in self.meshes.iter().enumerate() {
            if let Some(problem) = m.validate() {
                return Some(format!("mesh {i} ('{}'): {problem}", m.name));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle() -> Mesh {
        Mesh {
            name: "t".into(),
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::ZERO; 3],
            indices: vec![0, 1, 2],
            material: None,
        }
    }

    #[test]
    fn a_well_formed_mesh_validates() {
        assert_eq!(triangle().validate(), None);
        assert_eq!(triangle().triangle_count(), 1);
    }

    #[test]
    fn validation_catches_every_way_a_mesh_can_be_broken() {
        let mut m = triangle();
        m.indices.push(99);
        assert!(m.validate().is_some(), "out-of-range index");

        let mut m = triangle();
        m.normals.pop();
        assert!(m.validate().is_some(), "length mismatch");

        let mut m = triangle();
        m.indices.pop();
        assert!(m.validate().is_some(), "index count not a multiple of 3");

        let mut m = triangle();
        m.normals[0] = Vec3::new(5.0, 0.0, 0.0);
        assert!(m.validate().is_some(), "non-unit normal");

        let mut m = triangle();
        m.positions[0] = Vec3::new(f32::NAN, 0.0, 0.0);
        assert!(m.validate().is_some(), "non-finite position");
    }

    #[test]
    fn normalizing_centres_and_scales_to_the_requested_size() {
        // Models arrive in whatever unit the artist used, and OBJ records
        // none of it.
        let mut m = Mesh {
            positions: vec![
                Vec3::new(1000.0, 1000.0, 1000.0),
                Vec3::new(3000.0, 1000.0, 1000.0),
                Vec3::new(1000.0, 2000.0, 1000.0),
            ],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::ZERO; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        m.normalize_scale(2.0);
        let (lo, hi) = m.bounds().unwrap();
        let extent = hi - lo;
        assert!((extent.x.max(extent.y).max(extent.z) - 2.0).abs() < 1e-4, "{extent:?}");
        let centre = (lo + hi) * 0.5;
        assert!(centre.length() < 1e-4, "not centred: {centre:?}");
    }

    #[test]
    fn normalizing_a_degenerate_mesh_does_nothing_rather_than_dividing_by_zero() {
        let mut m = Mesh {
            positions: vec![Vec3::ZERO; 3],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::ZERO; 3],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        m.normalize_scale(2.0);
        assert!(m.positions.iter().all(|p| p.x.is_finite()));
    }

    #[test]
    fn an_empty_mesh_has_no_bounds_and_is_valid() {
        let m = Mesh::default();
        assert!(m.bounds().is_none());
        assert_eq!(m.validate(), None);
    }

    #[test]
    fn a_default_material_is_grey_not_white() {
        // An unlit white surface is indistinguishable from a blown-out one.
        let m = Material::default();
        assert!(m.diffuse.x < 0.9 && m.diffuse.x > 0.3, "{:?}", m.diffuse);
    }

    #[test]
    fn scene_bounds_span_every_mesh() {
        let mut far = triangle();
        for p in &mut far.positions {
            *p += Vec3::new(100.0, 0.0, 0.0);
        }
        let s = Scene { meshes: vec![triangle(), far], materials: Vec::new() };
        let (lo, hi) = s.bounds().unwrap();
        assert!(lo.x < 0.5 && hi.x > 100.0, "{lo:?} {hi:?}");
        assert_eq!(s.triangle_count(), 2);
    }
}
