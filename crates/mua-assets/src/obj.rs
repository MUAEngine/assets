// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Wavefront OBJ.
//!
//! The format is a line-oriented text list of vertex attributes and faces. It
//! is thirty years old, has no formal specification, and every exporter writes
//! a slightly different dialect; the reference used here is the original
//! Wavefront Advanced Visualizer manual's file-format appendix, as circulated
//! at <http://www.martinreddy.net/gfx/3d/OBJ.spec>.
//!
//! What this parser accepts, beyond the obvious:
//!
//! - `v` with a fourth rational `w` component, which is ignored.
//! - `vt` with one, two or three components.
//! - Face vertices in all four reference forms: `v`, `v/vt`, `v//vn`,
//!   `v/vt/vn`.
//! - Negative (relative) indices, counting back from the end.
//! - N-gon faces, triangulated as a fan.
//! - `o`, `g`, `usemtl`, `mtllib`, `s`.
//! - Comments, blank lines, CRLF, and arbitrary interior whitespace.
//!
//! Unsupported statements (`curv`, `surf`, `vp`, …) are ignored rather than
//! rejected: they describe free-form geometry that this engine does not
//! render, and a file that happens to contain one is otherwise perfectly
//! usable.

use std::collections::HashMap;
use std::path::Path;

use mua_math::{Vec2, Vec3};

use crate::error::{AssetError, Location};
use crate::mesh::{Image, Mesh, Node, Scene};
use crate::mtl;

/// A face vertex, as written in the file: the triple that identifies one
/// corner. Two corners with the same triple are the same vertex, which is how
/// OBJ's separate attribute arrays collapse into one interleaved buffer.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Corner {
    position: u32,
    uv: Option<u32>,
    normal: Option<u32>,
}

/// One mesh under construction.
struct Builder {
    name: String,
    material: Option<usize>,
    /// Maps a file-level corner to an index in the mesh being built.
    seen: HashMap<Corner, u32>,
    mesh: Mesh,
    /// The OBJ position index each mesh vertex came from.
    ///
    /// Kept only to generate normals: two vertices split by a UV seam are the
    /// same point on the surface, and must end up with the same normal.
    source: Vec<u32>,
    /// `true` when no face in this mesh supplied a normal, so normals must be
    /// generated once the geometry is complete.
    needs_normals: bool,
}

impl Builder {
    fn new(name: String, material: Option<usize>) -> Self {
        Self {
            name: name.clone(),
            material,
            seen: HashMap::new(),
            mesh: Mesh { name, material, ..Mesh::default() },
            source: Vec::new(),
            needs_normals: false,
        }
    }

    fn is_empty(&self) -> bool {
        self.mesh.indices.is_empty()
    }
}

/// Everything accumulated while reading, before it becomes a [`Scene`].
struct Parser {
    positions: Vec<Vec3>,
    uvs: Vec<Vec2>,
    normals: Vec<Vec3>,
    finished: Vec<Builder>,
    current: Builder,
    /// MTL files named by `mtllib`, in order.
    libraries: Vec<String>,
    materials: Vec<crate::mesh::Material>,
    images: Vec<Image>,
    line: u32,
}

impl Parser {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            uvs: Vec::new(),
            normals: Vec::new(),
            finished: Vec::new(),
            // A file with faces but no `o` or `g` is legal and common.
            current: Builder::new(String::new(), None),
            libraries: Vec::new(),
            materials: Vec::new(),
            images: Vec::new(),
            line: 0,
        }
    }

    fn at(&self) -> Location {
        Location { line: self.line }
    }

    fn number(&self, text: &str) -> Result<f32, AssetError> {
        text.parse::<f32>()
            .map_err(|_| AssetError::BadNumber { at: self.at(), text: text.to_owned() })
    }

    fn arity(
        &self,
        keyword: &str,
        got: usize,
        ok: bool,
        expected: &'static str,
    ) -> Result<(), AssetError> {
        if ok {
            Ok(())
        } else {
            Err(AssetError::WrongArity {
                at: self.at(),
                keyword: keyword.to_owned(),
                expected,
                got,
            })
        }
    }

    /// Resolves an OBJ index against an array of `available` entries.
    ///
    /// OBJ indices are 1-based, and a negative index counts back from the end
    /// of whatever has been declared *so far* — not the end of the file. That
    /// is why resolution happens during the parse and not after it.
    fn resolve(&self, kind: &'static str, index: i64, available: usize) -> Result<u32, AssetError> {
        let count = i64::try_from(available).unwrap_or(i64::MAX);
        let zero_based = match index {
            // 0 is never valid; there is no vertex zero.
            0 => -1,
            i if i > 0 => i - 1,
            i => count + i,
        };
        if zero_based < 0 || zero_based >= count {
            return Err(AssetError::IndexOutOfRange { at: self.at(), kind, index, available });
        }
        Ok(zero_based as u32)
    }

    /// Starts a new mesh, keeping the old one if it has geometry.
    ///
    /// An `o` or `g` before any face just renames the mesh in progress, which
    /// is what exporters that emit `g default` at the top of the file expect.
    fn begin(&mut self, name: String) {
        let material = self.current.material;
        let old = std::mem::replace(&mut self.current, Builder::new(name, material));
        if !old.is_empty() {
            self.finished.push(old);
        }
    }

    /// Switches material.
    ///
    /// A mesh is the unit of drawing, and a draw call has one material, so a
    /// `usemtl` partway through geometry splits the mesh.
    fn use_material(&mut self, name: &str) {
        let id = self.materials.iter().position(|m| m.name == name);
        if self.current.is_empty() {
            self.current.material = id;
            self.current.mesh.material = id;
        } else {
            let base = self.current.name.clone();
            self.begin(base);
            self.current.material = id;
            self.current.mesh.material = id;
        }
    }

    fn corner(&mut self, token: &str) -> Result<Corner, AssetError> {
        let bad = || AssetError::BadFaceVertex { at: self.at(), text: token.to_owned() };
        let mut parts = token.split('/');
        let v = parts.next().ok_or_else(bad)?;
        let vt = parts.next();
        let vn = parts.next();
        if parts.next().is_some() {
            return Err(bad());
        }
        let parse_index = |s: &str| -> Result<i64, AssetError> {
            s.parse::<i64>()
                .map_err(|_| AssetError::BadFaceVertex { at: self.at(), text: token.to_owned() })
        };

        let position = self.resolve("vertex", parse_index(v)?, self.positions.len())?;
        // An empty field, as in `1//2`, means "absent", not "malformed".
        let uv = match vt.filter(|s| !s.is_empty()) {
            Some(s) => Some(self.resolve("texture coordinate", parse_index(s)?, self.uvs.len())?),
            None => None,
        };
        let normal = match vn.filter(|s| !s.is_empty()) {
            Some(s) => Some(self.resolve("normal", parse_index(s)?, self.normals.len())?),
            None => None,
        };
        Ok(Corner { position, uv, normal })
    }

    /// Appends a corner to the mesh being built, reusing an existing vertex
    /// when the same triple has been seen before.
    fn push_corner(&mut self, c: Corner) -> u32 {
        if let Some(&existing) = self.current.seen.get(&c) {
            return existing;
        }
        let m = &mut self.current.mesh;
        let index = m.positions.len() as u32;
        m.positions.push(self.positions[c.position as usize]);
        m.uvs.push(c.uv.map_or(Vec2::ZERO, |i| self.uvs[i as usize]));
        if let Some(i) = c.normal {
            m.normals.push(self.normals[i as usize]);
        } else {
            // Filled in by `generate_normals` once the mesh is complete;
            // a face normal is not known until its three corners are.
            m.normals.push(Vec3::ZERO);
            self.current.needs_normals = true;
        }
        self.current.source.push(c.position);
        self.current.seen.insert(c, index);
        index
    }

    fn face(&mut self, tokens: &[&str]) -> Result<(), AssetError> {
        if tokens.len() < 3 {
            return Err(AssetError::DegenerateFace { at: self.at(), vertices: tokens.len() });
        }
        let mut corners = Vec::with_capacity(tokens.len());
        for t in tokens {
            let c = self.corner(t)?;
            corners.push(self.push_corner(c));
        }
        // Fan triangulation. Correct for convex polygons, which is what
        // exporters emit; a concave n-gon would need ear clipping, and in
        // practice arrives already triangulated.
        for i in 1..corners.len() - 1 {
            let (a, b, c) = (corners[0], corners[i], corners[i + 1]);
            // Drop triangles that repeat a vertex: they have zero area, so
            // they contribute nothing to the image but do contribute NaN
            // normals.
            if a == b || b == c || a == c {
                continue;
            }
            self.current.mesh.indices.extend_from_slice(&[a, b, c]);
        }
        Ok(())
    }

    fn statement(&mut self, keyword: &str, args: &[&str]) -> Result<(), AssetError> {
        match keyword {
            "v" => {
                // A fourth component is a rational weight, used only by
                // free-form surfaces.
                self.arity("v", args.len(), (3..=4).contains(&args.len()), "3 or 4")?;
                let v =
                    Vec3::new(self.number(args[0])?, self.number(args[1])?, self.number(args[2])?);
                self.positions.push(v);
            }
            "vt" => {
                self.arity("vt", args.len(), (1..=3).contains(&args.len()), "1 to 3")?;
                let u = self.number(args[0])?;
                let v = if args.len() > 1 { self.number(args[1])? } else { 0.0 };
                self.uvs.push(Vec2::new(u, v));
            }
            "vn" => {
                self.arity("vn", args.len(), args.len() == 3, "3")?;
                let v =
                    Vec3::new(self.number(args[0])?, self.number(args[1])?, self.number(args[2])?);
                // Exporters do not always normalize, and a few write a zero
                // normal for a degenerate face.
                self.normals.push(if v.length_squared() > 1.0e-12 {
                    v.normalize()
                } else {
                    Vec3::Y
                });
            }
            "f" => self.face(args)?,
            "o" | "g" => self.begin(args.join(" ")),
            "usemtl" => self.use_material(&args.join(" ")),
            "mtllib" => {
                // One statement may name several libraries.
                self.libraries.extend(args.iter().map(|s| (*s).to_owned()));
            }
            // Smoothing groups, free-form geometry, point and line elements:
            // parsed past, deliberately.
            _ => {}
        }
        Ok(())
    }

    fn finish(mut self) -> Scene {
        self.begin(String::new());
        let mut meshes = self.finished;
        for (i, b) in meshes.iter_mut().enumerate() {
            if b.needs_normals {
                generate_normals(&mut b.mesh, &b.source);
            }
            if b.mesh.name.is_empty() {
                b.mesh.name = format!("mesh{i}");
            }
        }
        let meshes: Vec<Mesh> = meshes.into_iter().map(|b| b.mesh).collect();
        // OBJ has no hierarchy, so each mesh becomes a root node with an
        // identity transform. Uniformity is the point: a consumer never has to
        // ask whether this format produced nodes.
        let nodes: Vec<Node> = meshes
            .iter()
            .enumerate()
            .map(|(i, mesh)| Node { name: mesh.name.clone(), meshes: vec![i], ..Node::default() })
            .collect();
        let roots = (0..nodes.len()).collect();
        Scene {
            meshes,
            materials: self.materials,
            images: self.images,
            nodes,
            roots,
            // OBJ has neither skinning nor animation; the format predates
            // both ideas.
            skins: Vec::new(),
            animations: Vec::new(),
        }
    }
}

/// Fills in missing normals by averaging the faces that meet at each point.
///
/// Area weighting falls out of using the unnormalized cross product: a large
/// triangle contributes proportionally more than a sliver, which is what makes
/// the result stable under retriangulation.
///
/// Accumulation is keyed by `source` — the OBJ position index — not by the
/// mesh's own vertex index. A UV seam splits one point on the surface into two
/// vertices, and each would otherwise see only the faces on its own side of
/// the seam, creasing a surface that is actually smooth. On a UV-mapped torus
/// that crease runs the whole way round.
fn generate_normals(mesh: &mut Mesh, source: &[u32]) {
    let mut accumulated: HashMap<u32, Vec3> = HashMap::new();
    for t in mesh.indices.chunks_exact(3) {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let face =
            (mesh.positions[b] - mesh.positions[a]).cross(mesh.positions[c] - mesh.positions[a]);
        for &i in &[a, b, c] {
            *accumulated.entry(source[i]).or_insert(Vec3::ZERO) += face;
        }
    }
    for (n, point) in mesh.normals.iter_mut().zip(source) {
        let sum = accumulated.get(point).copied().unwrap_or(Vec3::ZERO);
        // A vertex used only by degenerate triangles, or by none at all, has
        // no defined normal. +Y keeps it unit length so nothing downstream
        // has to special-case it.
        *n = if sum.length_squared() > 1.0e-12 { sum.normalize() } else { Vec3::Y };
    }
}

/// Parses OBJ text.
///
/// Materials are not resolved: `usemtl` needs the MTL file, which this
/// function has no way to find. Use [`load`] for that.
///
/// # Errors
///
/// Returns the first malformed statement, with its line number.
pub fn parse(text: &str) -> Result<Scene, AssetError> {
    parse_with_materials(text, Vec::new(), Vec::new()).map(|(scene, _)| scene)
}

/// Parses OBJ text against a known material set.
///
/// Returns the scene and the `mtllib` names the file asked for, so a caller
/// that resolves paths itself can see what it was expected to supply. The
/// images are the ones those materials refer to by index.
///
/// # Errors
///
/// Returns the first malformed statement, with its line number.
pub fn parse_with_materials(
    text: &str,
    materials: Vec<crate::mesh::Material>,
    images: Vec<Image>,
) -> Result<(Scene, Vec<String>), AssetError> {
    let mut p = Parser::new();
    p.materials = materials;
    p.images = images;
    let mut tokens: Vec<&str> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        p.line = i as u32 + 1;
        // `#` starts a comment anywhere on the line.
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        tokens.clear();
        tokens.extend(line.split_whitespace());
        if let Some((keyword, args)) = tokens.split_first() {
            p.statement(keyword, args)?;
        }
    }
    let libraries = p.libraries.clone();
    Ok((p.finish(), libraries))
}

/// Reads an OBJ file and any MTL files it names.
///
/// A missing or malformed MTL file is not fatal: the geometry is still worth
/// having, and a model whose textures live elsewhere is a routine situation
/// rather than an error. Meshes that named a material it cannot find are left
/// with `material: None`.
///
/// # Errors
///
/// Returns an error when the OBJ file cannot be read or is malformed.
pub fn load(path: impl AsRef<Path>) -> Result<Scene, AssetError> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)?;
    // Materials must be known before the geometry is parsed, because `usemtl`
    // resolves to an index as it is read. So: parse once to discover the
    // libraries, load them, then parse again with the materials in hand.
    let (_, libraries) = parse_with_materials(&text, Vec::new(), Vec::new())?;
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut materials = Vec::new();
    let mut images = Vec::new();
    for lib in &libraries {
        if let Ok(mtl_text) = std::fs::read_to_string(dir.join(lib)) {
            if let Ok((found, found_images)) = mtl::parse(&mtl_text) {
                // Image indices in those materials are relative to their own
                // library, so they shift by however many images came before.
                let base = images.len();
                for mut m in found {
                    m.diffuse_map = m.diffuse_map.map(|i| i + base);
                    materials.push(m);
                }
                images.extend(found_images);
            }
        }
    }
    let (scene, _) = parse_with_materials(&text, materials, images)?;
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRIANGLE: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";

    fn one(text: &str) -> Mesh {
        let s = parse(text).expect("parses");
        assert_eq!(s.validate(), None, "invalid scene");
        assert_eq!(s.meshes.len(), 1, "expected one mesh");
        s.meshes.into_iter().next().unwrap()
    }

    #[test]
    fn a_triangle_round_trips() {
        let m = one(TRIANGLE);
        assert_eq!(m.positions.len(), 3);
        assert_eq!(m.indices, vec![0, 1, 2]);
    }

    #[test]
    fn all_four_face_vertex_forms_parse() {
        for face in ["f 1 2 3", "f 1/1 2/2 3/3", "f 1//1 2//1 3//1", "f 1/1/1 2/2/1 3/3/1"] {
            let text =
                format!("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nvn 0 0 1\n{face}\n");
            let m = one(&text);
            assert_eq!(m.triangle_count(), 1, "{face}");
        }
    }

    #[test]
    fn negative_indices_count_back_from_the_end() {
        let m = one("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n");
        assert_eq!(m.indices, vec![0, 1, 2]);
        assert_eq!(m.positions[0], Vec3::ZERO);
        assert_eq!(m.positions[2], Vec3::Y);
    }

    #[test]
    fn a_negative_index_resolves_against_what_is_declared_so_far() {
        // -1 means the last vertex *at that point*, not the last in the file.
        let m = one("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -1 -2 -3\nv 9 9 9\n");
        assert_eq!(m.positions[0], Vec3::Y, "{:?}", m.positions);
    }

    #[test]
    fn index_zero_is_rejected_because_obj_counts_from_one() {
        let e = parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n").unwrap_err();
        assert!(matches!(e, AssetError::IndexOutOfRange { index: 0, .. }), "{e:?}");
    }

    #[test]
    fn an_out_of_range_index_names_the_line_it_is_on() {
        let e = parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n").unwrap_err();
        match e {
            AssetError::IndexOutOfRange { at, index, available, .. } => {
                assert_eq!(at.line, 4);
                assert_eq!((index, available), (9, 3));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn an_n_gon_is_triangulated_as_a_fan() {
        let quad = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n";
        let m = one(quad);
        assert_eq!(m.triangle_count(), 2);
        assert_eq!(m.positions.len(), 4, "the fan shares the corner vertices");
        assert_eq!(m.indices, vec![0, 1, 2, 0, 2, 3]);
    }

    #[test]
    fn a_pentagon_becomes_three_triangles() {
        let text = "v 0 0 0\nv 1 0 0\nv 2 1 0\nv 1 2 0\nv 0 2 0\nf 1 2 3 4 5\n";
        assert_eq!(one(text).triangle_count(), 3);
    }

    #[test]
    fn a_face_with_two_vertices_is_rejected() {
        let e = parse("v 0 0 0\nv 1 0 0\nf 1 2\n").unwrap_err();
        assert!(matches!(e, AssetError::DegenerateFace { vertices: 2, .. }), "{e:?}");
    }

    #[test]
    fn a_triangle_that_repeats_a_vertex_is_dropped_not_emitted() {
        // Zero area contributes nothing to the image, but it does contribute
        // a NaN normal.
        let m = one("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 1 2\nf 1 2 3\n");
        assert_eq!(m.triangle_count(), 1);
    }

    #[test]
    fn identical_corners_share_one_vertex() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3\nf 2 4 3\n";
        let m = one(text);
        assert_eq!(m.positions.len(), 4, "two triangles over four vertices");
        assert_eq!(m.triangle_count(), 2);
    }

    #[test]
    fn a_uv_seam_does_not_create_a_shading_crease() {
        // The two vertices either side of a seam are the same point on the
        // surface. Accumulating per *vertex* would give each only the faces on
        // its own side, creasing a surface that is actually smooth.
        //
        // Two triangles forming a flat quad, with the shared corner split by a
        // seam: both copies must end up with the quad's normal.
        let text = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 1\n\
                    f 1/1 2/1 3/1\nf 1/1 3/2 4/1\n";
        let m = one(text);
        assert_eq!(m.positions.len(), 5, "the seam splits the shared corner");
        for n in &m.normals {
            assert!((n.z - 1.0).abs() < 1e-5, "creased at the seam: {n:?}");
        }
    }

    #[test]
    fn corners_differing_only_in_uv_stay_separate() {
        // A hard texture seam is exactly this: one position, two UVs.
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 1\n\
                    f 1/1 2/1 3/1\nf 1/2 2/1 3/1\n";
        let m = one(text);
        assert_eq!(m.positions.len(), 4, "the seam duplicates vertex 1");
    }

    #[test]
    fn missing_normals_are_generated_and_unit_length() {
        let m = one(TRIANGLE);
        assert_eq!(m.normals.len(), 3);
        for n in &m.normals {
            assert!((n.length() - 1.0).abs() < 1e-5, "{n:?}");
            // The triangle lies in the XY plane, wound counter-clockwise.
            assert!((n.z - 1.0).abs() < 1e-5, "{n:?}");
        }
    }

    #[test]
    fn supplied_normals_are_used_verbatim() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 1 0 0\nf 1//1 2//1 3//1\n";
        let m = one(text);
        assert!((m.normals[0].x - 1.0).abs() < 1e-5, "{:?}", m.normals[0]);
    }

    #[test]
    fn an_unnormalized_normal_in_the_file_is_normalized() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 7\nf 1//1 2//1 3//1\n";
        assert!((one(text).normals[0].length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn generated_normals_are_area_weighted_so_slivers_do_not_dominate() {
        // Two faces meeting at vertex 1: a big one in XY and a sliver in XZ.
        // Averaging without weighting would tilt the shared normal far more.
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 0.001\nf 1 2 3\nf 1 4 2\n";
        let m = one(text);
        let shared = m.normals[0];
        assert!(shared.z.abs() > 0.9, "the large face should dominate: {shared:?}");
    }

    #[test]
    fn o_and_g_split_the_file_into_meshes() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\n\
                    o first\nf 1 2 3\n\
                    o second\nf 3 2 1\n";
        let s = parse(text).expect("parses");
        assert_eq!(s.meshes.len(), 2);
        assert_eq!(s.meshes[0].name, "first");
        assert_eq!(s.meshes[1].name, "second");
        assert_eq!(s.triangle_count(), 2);
    }

    #[test]
    fn a_group_before_any_face_renames_rather_than_splits() {
        // Exporters routinely emit `g default` at the top of the file.
        let s = parse("g default\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").expect("parses");
        assert_eq!(s.meshes.len(), 1);
        assert_eq!(s.meshes[0].name, "default");
    }

    #[test]
    fn an_unnamed_mesh_gets_a_name() {
        // Downstream code logs and indexes by name; "" is useless there.
        assert_eq!(one(TRIANGLE).name, "mesh0");
    }

    #[test]
    fn indices_are_rebased_per_mesh() {
        // The second mesh's indices must address its own vertex array, not
        // the file's. Getting this wrong is the classic OBJ importer bug.
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 2 0 0\n\
                    o a\nf 1 2 3\n\
                    o b\nf 2 4 3\n";
        let s = parse(text).expect("parses");
        assert_eq!(s.validate(), None);
        assert_eq!(s.meshes[1].indices, vec![0, 1, 2]);
        assert_eq!(s.meshes[1].positions[0], Vec3::X);
    }

    #[test]
    fn usemtl_assigns_a_known_material() {
        let materials = vec![
            crate::mesh::Material { name: "red".into(), ..Default::default() },
            crate::mesh::Material { name: "blue".into(), ..Default::default() },
        ];
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl blue\nf 1 2 3\n";
        let (s, _) = parse_with_materials(text, materials, Vec::new()).expect("parses");
        assert_eq!(s.meshes[0].material, Some(1));
    }

    #[test]
    fn usemtl_partway_through_splits_the_mesh() {
        // A draw call has one material, so a mesh does too.
        let materials = vec![
            crate::mesh::Material { name: "red".into(), ..Default::default() },
            crate::mesh::Material { name: "blue".into(), ..Default::default() },
        ];
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\n\
                    usemtl red\nf 1 2 3\n\
                    usemtl blue\nf 3 2 1\n";
        let (s, _) = parse_with_materials(text, materials, Vec::new()).expect("parses");
        assert_eq!(s.meshes.len(), 2);
        assert_eq!(s.meshes[0].material, Some(0));
        assert_eq!(s.meshes[1].material, Some(1));
    }

    #[test]
    fn an_unknown_material_leaves_the_mesh_unmaterialed_rather_than_failing() {
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl nowhere\nf 1 2 3\n";
        assert_eq!(one(text).material, None);
    }

    #[test]
    fn mtllib_names_are_reported() {
        let text = "mtllib a.mtl b.mtl\nmtllib c.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        let (_, libs) = parse_with_materials(text, Vec::new(), Vec::new()).expect("parses");
        assert_eq!(libs, vec!["a.mtl", "b.mtl", "c.mtl"]);
    }

    #[test]
    fn comments_blank_lines_and_crlf_are_tolerated() {
        let text = "# a comment\r\n\r\nv 0 0 0\r\nv 1 0 0 # trailing\r\nv 0 1 0\r\n\r\nf 1 2 3\r\n";
        assert_eq!(one(text).triangle_count(), 1);
    }

    #[test]
    fn interior_whitespace_is_tolerated() {
        assert_eq!(one("v   0 0   0\n v 1 0 0\nv 0 1 0\n\tf  1   2  3  \n").triangle_count(), 1);
    }

    #[test]
    fn a_fourth_rational_component_on_v_is_ignored() {
        let m = one("v 0 0 0 1\nv 1 0 0 1\nv 0 1 0 1\nf 1 2 3\n");
        assert_eq!(m.positions[1], Vec3::X);
    }

    #[test]
    fn vt_accepts_one_two_or_three_components() {
        for vt in ["vt 0.5", "vt 0.5 0.25", "vt 0.5 0.25 0"] {
            let text = format!("v 0 0 0\nv 1 0 0\nv 0 1 0\n{vt}\nf 1/1 2/1 3/1\n");
            let m = one(&text);
            assert!((m.uvs[0].x - 0.5).abs() < 1e-6, "{vt}");
        }
    }

    #[test]
    fn unsupported_statements_are_ignored_not_rejected() {
        // Free-form geometry this engine does not render; the polygons in the
        // same file are still perfectly usable.
        let text = "v 0 0 0\nv 1 0 0\nv 0 1 0\ns 1\nvp 0 0\ncstype bezier\nf 1 2 3\n";
        assert_eq!(one(text).triangle_count(), 1);
    }

    #[test]
    fn a_non_numeric_coordinate_is_reported_with_its_line() {
        let e = parse("v 0 0 0\nv oops 0 0\n").unwrap_err();
        match e {
            AssetError::BadNumber { at, text } => {
                assert_eq!(at.line, 2);
                assert_eq!(text, "oops");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_short_vertex_statement_is_reported_as_wrong_arity() {
        let e = parse("v 0 0\n").unwrap_err();
        assert!(matches!(e, AssetError::WrongArity { got: 2, .. }), "{e:?}");
    }

    #[test]
    fn a_face_vertex_with_four_fields_is_rejected() {
        let e = parse("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1/1/1/1 2 3\n").unwrap_err();
        assert!(matches!(e, AssetError::BadFaceVertex { .. }), "{e:?}");
    }

    #[test]
    fn an_empty_file_yields_an_empty_scene() {
        let s = parse("").expect("parses");
        assert!(s.meshes.is_empty());
        assert_eq!(s.vertex_count(), 0);
    }

    #[test]
    fn a_file_with_vertices_but_no_faces_yields_no_meshes() {
        // Nothing to draw: a mesh with no triangles is not worth carrying.
        assert!(parse("v 0 0 0\nv 1 0 0\n").expect("parses").meshes.is_empty());
    }

    #[test]
    fn a_cube_parses_with_the_expected_shape() {
        let cube = "\
v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\n\
v -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n\
f 1 2 3 4\nf 5 8 7 6\nf 1 5 6 2\nf 2 6 7 3\nf 3 7 8 4\nf 4 8 5 1\n";
        let m = one(cube);
        assert_eq!(m.triangle_count(), 12, "6 quads");
        assert_eq!(m.positions.len(), 8, "corners are shared");
        let (lo, hi) = m.bounds().expect("has bounds");
        assert_eq!((lo, hi), (Vec3::new(-1.0, -1.0, -1.0), Vec3::ONE));
    }
}
