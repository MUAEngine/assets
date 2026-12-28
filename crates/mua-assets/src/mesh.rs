// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! What an import produces.

use mua_math::{Mat4, Vec2, Vec3};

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
    /// How metallic the surface is, in `[0, 1]`. glTF's metallic-roughness
    /// model; OBJ has no equivalent and leaves it at zero.
    pub metallic: f32,
    /// Surface roughness in `[0, 1]`. 1 is fully diffuse.
    pub roughness: f32,
    /// Index into [`Scene::images`] for the base-colour texture.
    ///
    /// An index rather than a path, because glTF can embed an image in the
    /// file itself and MTL always names one on disk. Both become an
    /// [`Image`], so there is one way to say "this material's texture"
    /// instead of one per format.
    pub diffuse_map: Option<usize>,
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
            metallic: 0.0,
            // Fully rough, matching OBJ's unlit-ish look. A default of 0 would
            // make every untextured surface a mirror.
            roughness: 1.0,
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
    /// Four joint indices per vertex, into the skin's joint list.
    ///
    /// Empty for a mesh with no skin, which is almost all of them. Kept
    /// separate from the positions rather than interleaved, because the
    /// renderer's vertex format carries neither and
    /// [ADR-0014](https://github.com/MUAEngine/docs/blob/main/adr/0014-cpu-skinning.md)
    /// says why.
    pub joints: Vec<[u16; 4]>,
    /// Four weights per vertex, parallel to [`Mesh::joints`].
    pub weights: Vec<[f32; 4]>,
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

/// Where an image's bytes come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageSource {
    /// A path, relative to the file that named it. Not yet read.
    Path(String),
    /// Bytes carried inside the asset — a GLB chunk, or a `data:` URI.
    Embedded(Vec<u8>),
}

/// An image an asset refers to.
///
/// Importing does **not** decode it. Deciding that a file is a PNG and turning
/// it into pixels is [`crate::image`]'s job, and reading a path off the disk is
/// the caller's, because only the caller knows where the asset came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// Name, where the format gives one.
    pub name: String,
    /// Where the bytes are.
    pub source: ImageSource,
}

/// A joint the scene does not contain.
///
/// A file may define a skeleton whose joints no scene reaches. The joint is
/// kept in place rather than removed, because removing it would renumber every
/// joint after it and silently re-bind the mesh to the wrong bones.
pub const JOINT_NOT_IMPORTED: usize = usize::MAX;

/// A skeleton: which nodes are joints, and how each one undoes the bind pose.
///
/// A skin is **not** a hierarchy of its own. Its joints are ordinary nodes in
/// the scene, so animating them is animating the scene, and there is one place
/// a character's pose lives rather than two.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skin {
    /// Name, from the file.
    pub name: String,
    /// Indices into [`Scene::nodes`], in the order a mesh's joint indices use.
    pub joints: Vec<usize>,
    /// One matrix per joint, taking a vertex from model space into that
    /// joint's space at bind time.
    ///
    /// The specification allows these to be absent, meaning identity.
    pub inverse_bind: Vec<Mat4>,
}

/// A node in an imported hierarchy.
///
/// Carries its transform **relative to its parent**, and the meshes it draws.
/// A format with no hierarchy — OBJ — still produces one node per mesh with an
/// identity transform, so every importer yields the same shape and no consumer
/// needs two code paths.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// Name, from the file.
    pub name: String,
    /// Transform relative to the parent.
    ///
    /// A matrix rather than translation/rotation/scale, because that is what
    /// glTF may have written and decomposing it is lossy for shear. Authoring
    /// tools decompose when a human edits it; an importer should not lose
    /// information on the way in.
    pub local: Mat4,
    /// Index into [`Scene::nodes`], or `None` for a root.
    pub parent: Option<usize>,
    /// Indices into [`Scene::nodes`].
    pub children: Vec<usize>,
    /// The skin this node's meshes are deformed by, if any.
    pub skin: Option<usize>,
    /// Indices into [`Scene::meshes`] this node draws.
    pub meshes: Vec<usize>,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            skin: None,
            name: String::new(),
            local: Mat4::IDENTITY,
            parent: None,
            children: Vec::new(),
            meshes: Vec::new(),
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
    /// Images referenced by the materials.
    pub images: Vec<Image>,
    /// The node hierarchy, in file order.
    ///
    /// **Meshes are in node-local space**, not world space. Baking the
    /// hierarchy into vertices at import is the one thing an importer must not
    /// do: it is exactly the structure animation drives and an editor edits.
    /// [`Scene::flatten`] bakes it when a caller genuinely wants a static
    /// snapshot.
    pub nodes: Vec<Node>,
    /// Indices into [`Scene::nodes`] with no parent.
    pub roots: Vec<usize>,
    /// Skins the file carried, in file order.
    pub skins: Vec<Skin>,
    /// Animations the file carried, in file order.
    ///
    /// Channels index [`Scene::nodes`], so a clip is only meaningful against
    /// the scene it was imported with.
    pub animations: Vec<crate::anim::Clip>,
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

    /// The world transform of a node, by walking up to its root.
    ///
    /// `None` when the index does not exist, or when the hierarchy contains a
    /// cycle — which a malformed file can describe and which would otherwise
    /// loop forever.
    #[must_use]
    pub fn world_transform(&self, node: usize) -> Option<Mat4> {
        let mut chain = Vec::new();
        let mut current = Some(node);
        let mut guard = 0;
        while let Some(index) = current {
            if guard > self.nodes.len() {
                return None;
            }
            guard += 1;
            let node = self.nodes.get(index)?;
            chain.push(node.local);
            current = node.parent;
        }
        // Root first, so each child multiplies on the right.
        Some(chain.iter().rev().fold(Mat4::IDENTITY, |acc, local| acc.mul_mat4(local)))
    }

    /// Bakes the hierarchy into the meshes and discards it.
    ///
    /// Afterwards every mesh is in world space and the scene has one identity
    /// node per mesh. For a static prop that is what a renderer wants; for
    /// anything animated it throws away the structure the animation drives,
    /// which is why it is a method and not what the importer does.
    ///
    /// A mesh drawn by two nodes is **duplicated**, because after flattening
    /// there is no other way to place it twice.
    pub fn flatten(&mut self) {
        if self.nodes.is_empty() {
            return;
        }
        let mut meshes: Vec<Mesh> = Vec::with_capacity(self.meshes.len());
        for index in 0..self.nodes.len() {
            let Some(world) = self.world_transform(index) else {
                continue;
            };
            let normal_basis = normal_matrix(&world);
            for &mesh_index in &self.nodes[index].meshes {
                let Some(mesh) = self.meshes.get(mesh_index) else {
                    continue;
                };
                let mut copy = mesh.clone();
                for p in &mut copy.positions {
                    *p = world.transform_point3(*p);
                }
                for n in &mut copy.normals {
                    let transformed = Vec3::new(
                        normal_basis[0][0] * n.x
                            + normal_basis[1][0] * n.y
                            + normal_basis[2][0] * n.z,
                        normal_basis[0][1] * n.x
                            + normal_basis[1][1] * n.y
                            + normal_basis[2][1] * n.z,
                        normal_basis[0][2] * n.x
                            + normal_basis[1][2] * n.y
                            + normal_basis[2][2] * n.z,
                    );
                    *n = if transformed.length_squared() > 1.0e-12 {
                        transformed.normalize()
                    } else {
                        Vec3::Y
                    };
                }
                meshes.push(copy);
            }
        }
        self.meshes = meshes;
        self.nodes = (0..self.meshes.len())
            .map(|i| Node { name: self.meshes[i].name.clone(), meshes: vec![i], ..Node::default() })
            .collect();
        self.roots = (0..self.nodes.len()).collect();
    }

    /// Bounds across every mesh.
    #[must_use]
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        self.meshes
            .iter()
            .filter_map(Mesh::bounds)
            .reduce(|(alo, ahi), (blo, bhi)| (alo.min(blo), ahi.max(bhi)))
    }

    /// Validates every mesh and every cross-reference, naming what failed.
    #[must_use]
    pub fn validate(&self) -> Option<String> {
        for (i, m) in self.meshes.iter().enumerate() {
            if let Some(problem) = m.validate() {
                return Some(format!("mesh {i} ('{}'): {problem}", m.name));
            }
            if let Some(mat) = m.material {
                if mat >= self.materials.len() {
                    return Some(format!(
                        "mesh {i} ('{}') uses material {mat} of {}",
                        m.name,
                        self.materials.len()
                    ));
                }
            }
        }
        // An index into `images` that does not exist would panic at the point
        // the renderer binds a texture, which is far from the file that caused
        // it.
        for (i, mat) in self.materials.iter().enumerate() {
            if let Some(img) = mat.diffuse_map {
                if img >= self.images.len() {
                    return Some(format!(
                        "material {i} ('{}') uses image {img} of {}",
                        mat.name,
                        self.images.len()
                    ));
                }
            }
        }
        None
    }
}

/// Fills in a mesh's normals from its triangles, grouping by position.
///
/// Area-weighted, like [`crate::obj`]'s version, and for the same reason:
/// accumulating the *unnormalized* cross product gives a large triangle
/// proportionally more influence than a sliver.
///
/// The difference is how vertices are grouped. OBJ knows which file-level
/// vertex each corner came from, so it can group exactly. A format that has
/// already split its vertices — glTF, where a UV seam is simply two vertices —
/// has no such record, so this groups by the position **bits**. Exact equality
/// is the right test there: the two halves of a seam were written from one
/// number by the exporter, so they are bit-identical, while two genuinely
/// distinct points are not meant to share a normal.
pub fn generate_normals_by_position(mesh: &mut Mesh) {
    use std::collections::HashMap;

    /// `-0.0` and `0.0` are the same point with different bits.
    fn key(p: Vec3) -> (u32, u32, u32) {
        let norm = |v: f32| if v == 0.0 { 0.0_f32 } else { v };
        (norm(p.x).to_bits(), norm(p.y).to_bits(), norm(p.z).to_bits())
    }

    let mut accumulated: HashMap<(u32, u32, u32), Vec3> = HashMap::new();
    for t in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if a.max(b).max(c) >= mesh.positions.len() {
            continue;
        }
        let face =
            (mesh.positions[b] - mesh.positions[a]).cross(mesh.positions[c] - mesh.positions[a]);
        for &i in &[a, b, c] {
            *accumulated.entry(key(mesh.positions[i])).or_insert(Vec3::ZERO) += face;
        }
    }
    mesh.normals.resize(mesh.positions.len(), Vec3::ZERO);
    for (i, n) in mesh.normals.iter_mut().enumerate() {
        let sum = accumulated.get(&key(mesh.positions[i])).copied().unwrap_or(Vec3::ZERO);
        *n = if sum.length_squared() > 1.0e-12 { sum.normalize() } else { Vec3::Y };
    }
}

/// Inverse transpose of a matrix's upper 3×3, for transforming normals.
///
/// Non-uniform scale is why this is not the matrix itself: squash a sphere on
/// one axis with the basis and its normals tilt the wrong way, which reads as
/// broken lighting rather than broken geometry. A singular basis falls back to
/// the identity rather than producing `NaN`.
fn normal_matrix(m: &Mat4) -> [[f32; 3]; 3] {
    let c = m.to_cols_array();
    let basis = [[c[0], c[1], c[2]], [c[4], c[5], c[6]], [c[8], c[9], c[10]]];
    let cofactor = [
        [
            basis[1][1] * basis[2][2] - basis[1][2] * basis[2][1],
            basis[1][2] * basis[2][0] - basis[1][0] * basis[2][2],
            basis[1][0] * basis[2][1] - basis[1][1] * basis[2][0],
        ],
        [
            basis[0][2] * basis[2][1] - basis[0][1] * basis[2][2],
            basis[0][0] * basis[2][2] - basis[0][2] * basis[2][0],
            basis[0][1] * basis[2][0] - basis[0][0] * basis[2][1],
        ],
        [
            basis[0][1] * basis[1][2] - basis[0][2] * basis[1][1],
            basis[0][2] * basis[1][0] - basis[0][0] * basis[1][2],
            basis[0][0] * basis[1][1] - basis[0][1] * basis[1][0],
        ],
    ];
    let det =
        basis[0][0] * cofactor[0][0] + basis[0][1] * cofactor[0][1] + basis[0][2] * cofactor[0][2];
    if det.abs() < 1.0e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv = 1.0 / det;
    let mut out = [[0.0_f32; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            out[c][r] = cofactor[c][r] * inv;
        }
    }
    out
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
            ..Mesh::default()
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
    fn normals_generated_by_position_are_shared_across_a_seam() {
        // Two triangles forming a flat quad, with the shared corner duplicated
        // the way an exporter duplicates a UV seam. Both copies must come out
        // with the quad's normal.
        let mut m = Mesh {
            positions: vec![
                Vec3::ZERO,
                Vec3::X,
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0), // the seam's other half
                Vec3::Y,
            ],
            indices: vec![0, 1, 2, 0, 3, 4],
            ..Default::default()
        };
        generate_normals_by_position(&mut m);
        assert_eq!(m.normals.len(), 5);
        for n in &m.normals {
            assert!((n.z - 1.0).abs() < 1e-5, "creased at the seam: {n:?}");
        }
    }

    #[test]
    fn normals_by_position_treat_negative_zero_as_zero() {
        // Same point, different bits. Keying on the raw bits would split it.
        let mut m = Mesh {
            positions: vec![Vec3::new(-0.0, 0.0, 0.0), Vec3::X, Vec3::Y, Vec3::new(0.0, -0.0, 0.0)],
            indices: vec![0, 1, 2, 3, 1, 2],
            ..Default::default()
        };
        generate_normals_by_position(&mut m);
        assert!(m.normals[0].approx_eq(m.normals[3]), "{:?} {:?}", m.normals[0], m.normals[3]);
    }

    #[test]
    fn a_vertex_in_no_triangle_still_gets_a_unit_normal() {
        let mut m = Mesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::new(9.0, 9.0, 9.0)],
            indices: vec![0, 1, 2],
            ..Default::default()
        };
        generate_normals_by_position(&mut m);
        assert!((m.normals[3].length() - 1.0).abs() < 1e-5);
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
        let s = Scene { meshes: vec![triangle(), far], ..Scene::default() };
        let (lo, hi) = s.bounds().unwrap();
        assert!(lo.x < 0.5 && hi.x > 100.0, "{lo:?} {hi:?}");
        assert_eq!(s.triangle_count(), 2);
    }
    #[test]
    fn a_world_transform_composes_up_the_chain() {
        let scene = Scene {
            nodes: vec![
                Node {
                    name: "root".into(),
                    local: Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
                    children: vec![1],
                    ..Node::default()
                },
                Node {
                    name: "child".into(),
                    local: Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0)),
                    parent: Some(0),
                    ..Node::default()
                },
            ],
            roots: vec![0],
            ..Scene::default()
        };
        let world = scene.world_transform(1).expect("a transform");
        assert_eq!(world.transform_point3(Vec3::ZERO), Vec3::new(10.0, 5.0, 0.0));
        assert_eq!(scene.world_transform(9), None, "an index that does not exist");
    }

    #[test]
    fn a_cycle_in_the_hierarchy_is_refused_rather_than_looping_forever() {
        // A malformed file can describe one, and walking it would never return.
        let scene = Scene {
            nodes: vec![
                Node { parent: Some(1), ..Node::default() },
                Node { parent: Some(0), ..Node::default() },
            ],
            ..Scene::default()
        };
        assert_eq!(scene.world_transform(0), None);
    }

    #[test]
    fn flattening_bakes_the_hierarchy_and_leaves_identity_nodes() {
        let mut scene = Scene {
            meshes: vec![Mesh {
                name: "m".into(),
                positions: vec![Vec3::ZERO],
                normals: vec![Vec3::Y],
                uvs: vec![Vec2::ZERO],
                indices: Vec::new(),
                material: None,
                ..Mesh::default()
            }],
            nodes: vec![
                Node {
                    local: Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
                    children: vec![1],
                    ..Node::default()
                },
                Node {
                    local: Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)),
                    parent: Some(0),
                    meshes: vec![0],
                    ..Node::default()
                },
            ],
            roots: vec![0],
            ..Scene::default()
        };
        scene.flatten();
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].positions[0], Vec3::new(1.0, 2.0, 0.0));
        assert_eq!(scene.nodes.len(), 1);
        assert_eq!(scene.nodes[0].parent, None);
        assert_eq!(scene.roots, vec![0]);
    }

    #[test]
    fn flattening_duplicates_a_mesh_drawn_by_two_nodes() {
        // After flattening there is no other way to place it twice.
        let mut scene = Scene {
            meshes: vec![Mesh {
                positions: vec![Vec3::ZERO],
                normals: vec![Vec3::Y],
                uvs: vec![Vec2::ZERO],
                ..Mesh::default()
            }],
            nodes: vec![
                Node { local: Mat4::from_translation(Vec3::X), meshes: vec![0], ..Node::default() },
                Node { local: Mat4::from_translation(Vec3::Y), meshes: vec![0], ..Node::default() },
            ],
            roots: vec![0, 1],
            ..Scene::default()
        };
        scene.flatten();
        assert_eq!(scene.meshes.len(), 2, "one copy per placement");
        assert_eq!(scene.meshes[0].positions[0], Vec3::X);
        assert_eq!(scene.meshes[1].positions[0], Vec3::Y);
    }

    #[test]
    fn flattening_a_scene_with_no_hierarchy_does_nothing() {
        let mut scene = Scene { meshes: vec![triangle()], ..Scene::default() };
        let before = scene.clone();
        scene.flatten();
        assert_eq!(scene, before);
    }
}
