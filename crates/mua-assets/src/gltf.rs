// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! glTF 2.0 — `.gltf` and `.glb`.
//!
//! The specification is Khronos'
//! [glTF 2.0](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html),
//! which, unlike OBJ, is a real specification with a conformance suite. That
//! changes how this parser is written: where OBJ guesses at what exporters
//! meant, this one follows the document and says so when a file violates it.
//!
//! # What is read
//!
//! | Part | Status |
//! |---|---|
//! | `.gltf` with external, embedded or `data:` buffers | yes |
//! | `.glb` binary container | yes |
//! | Accessors: every component type, `byteStride`, `normalized` | yes |
//! | Sparse accessors | yes |
//! | Node hierarchy, `matrix` and TRS, flattened to world space | yes |
//! | `TRIANGLES`, `TRIANGLE_STRIP`, `TRIANGLE_FAN` | yes |
//! | Metallic-roughness materials, base-colour texture | yes |
//! | Images by URI, `data:` URI or buffer view | yes, undecoded |
//! | Points and lines | skipped — the RHI draws triangles |
//! | Skinning, animation, morph targets, cameras, lights | ignored |
//!
//! # Conventions
//!
//! glTF is right-handed, +Y up, -Z forward, counter-clockwise front faces, and
//! so is this engine. **Nothing is converted**, which is the main reason glTF
//! is a better fit here than a format that needs a handedness flip: a
//! conversion you cannot see is a conversion you will apply twice.
//!
//! # The node hierarchy is flattened
//!
//! [`Mesh`] has no transform, so each node's world matrix is baked into the
//! positions it produces, and the normals are transformed by the inverse
//! transpose of its upper 3×3 — which is not the same matrix whenever the node
//! has non-uniform scale. A flattened scene cannot be re-animated, which is why
//! this is a limitation rather than a design: when skinning arrives, `Scene`
//! grows nodes and this becomes an option rather than the only behaviour.

use std::path::Path;

use mua_math::{Vec2, Vec3};

use crate::base64;
use crate::error::{AssetError, Location};
use crate::json::{self, Json};
use crate::mesh::{Image, ImageSource, Material, Mesh, Scene};

/// glTF component types, as the specification numbers them.
const BYTE: usize = 5120;
const UNSIGNED_BYTE: usize = 5121;
const SHORT: usize = 5122;
const UNSIGNED_SHORT: usize = 5123;
const UNSIGNED_INT: usize = 5125;
const FLOAT: usize = 5126;

/// Primitive modes.
const TRIANGLES: usize = 4;
const TRIANGLE_STRIP: usize = 5;
const TRIANGLE_FAN: usize = 6;

/// The `.glb` magic, `"glTF"` little-endian.
const GLB_MAGIC: u32 = 0x4654_6C67;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;
const GLB_CHUNK_BIN: u32 = 0x004E_4942;

/// How deep the node hierarchy may go.
///
/// glTF permits a node to be its own ancestor, which no validator catches and
/// which turns a recursive walk into an infinite one. A limit is cheaper than
/// a visited set and gives a better message.
const MAX_NODE_DEPTH: u32 = 64;

fn bad(detail: impl Into<String>) -> AssetError {
    // glTF errors have no line number worth reporting: the JSON parsed, and
    // what failed is a reference inside it. Line 0 says "not a line".
    AssetError::BadGltf { at: Location { line: 0 }, detail: detail.into() }
}

/// Parses `.gltf` JSON whose buffers are all embedded.
///
/// `binary` is the `.glb` BIN chunk, or `None`. A buffer with an external file
/// URI is an error here, because this function cannot read files — use
/// [`load`] for that.
///
/// # Errors
///
/// Returns the first thing the file asks for that it does not contain.
pub fn parse(text: &str, binary: Option<&[u8]>) -> Result<Scene, AssetError> {
    parse_with(text, binary, &mut |uri| {
        Err(bad(format!("the external file '{uri}' needs load() or parse_with()")))
    })
}

/// Parses `.gltf` JSON, resolving external buffers through `read`.
///
/// For a caller whose files do not come from the filesystem — a virtual
/// filesystem, an archive, a network cache. `read` is given the buffer's URI,
/// percent-decoded, exactly as the file named it.
///
/// This exists because the asset system reads through a VFS, and the first
/// sample to put the two together could load a `.glb` and **not** a `.gltf`
/// with an external `.bin` beside it. Neither crate was wrong on its own; the
/// seam between them had no door in it.
///
/// # Errors
///
/// Returns the first thing the file asks for that cannot be supplied.
pub fn parse_with(
    text: &str,
    binary: Option<&[u8]>,
    read: &mut dyn FnMut(&str) -> Result<Vec<u8>, AssetError>,
) -> Result<Scene, AssetError> {
    let root = json::parse(text)?;
    let mut reader = Gltf { root: &root, buffers: Vec::new() };
    reader.resolve_buffers(binary, read)?;
    reader.build()
}

/// Reads a `.gltf` or `.glb` file, and whatever it references.
///
/// The container is chosen by content, not by extension: a `.glb` named
/// `.gltf` still loads, because that mistake is common and the magic number is
/// unambiguous.
///
/// # Errors
///
/// Returns an error when the file cannot be read or does not conform.
pub fn load(path: impl AsRef<Path>) -> Result<Scene, AssetError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)?;
    let dir = path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();

    let (text, binary) = if bytes.len() >= 4 && read_u32(&bytes, 0) == Some(GLB_MAGIC) {
        split_glb(&bytes)?
    } else {
        let text =
            String::from_utf8(bytes).map_err(|_| bad("the file is neither GLB nor UTF-8 JSON"))?;
        (text, None)
    };

    parse_with(&text, binary.as_deref(), &mut |uri| {
        std::fs::read(dir.join(uri)).map_err(|e| bad(format!("'{uri}': {e}")))
    })
}

fn read_u32(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Splits a GLB into its JSON and BIN chunks.
fn split_glb(bytes: &[u8]) -> Result<(String, Option<Vec<u8>>), AssetError> {
    let version = read_u32(bytes, 4).ok_or_else(|| bad("truncated GLB header"))?;
    if version != 2 {
        return Err(bad(format!("GLB version {version}; only version 2 exists")));
    }
    let total = read_u32(bytes, 8).ok_or_else(|| bad("truncated GLB header"))? as usize;
    if total > bytes.len() {
        return Err(bad(format!(
            "the GLB header says {total} bytes, the file has {}",
            bytes.len()
        )));
    }

    let mut json_text: Option<String> = None;
    let mut binary: Option<Vec<u8>> = None;
    let mut at = 12;
    while at + 8 <= total {
        let length = read_u32(bytes, at).ok_or_else(|| bad("truncated GLB chunk header"))? as usize;
        let kind = read_u32(bytes, at + 4).ok_or_else(|| bad("truncated GLB chunk header"))?;
        let start = at + 8;
        let end = start.checked_add(length).ok_or_else(|| bad("a GLB chunk length overflows"))?;
        if end > total {
            return Err(bad("a GLB chunk runs past the end of the file"));
        }
        match kind {
            GLB_CHUNK_JSON if json_text.is_none() => {
                json_text = Some(
                    String::from_utf8(bytes[start..end].to_vec())
                        .map_err(|_| bad("the GLB JSON chunk is not UTF-8"))?,
                );
            }
            GLB_CHUNK_BIN if binary.is_none() => binary = Some(bytes[start..end].to_vec()),
            // Unknown chunk types are to be ignored, says the specification —
            // that is how the format stays extensible.
            _ => {}
        }
        // Chunks are padded to a four-byte boundary.
        at = end + (4 - end % 4) % 4;
    }
    json_text.map(|t| (t, binary)).ok_or_else(|| bad("the GLB has no JSON chunk"))
}

struct Gltf<'a> {
    root: &'a Json,
    buffers: Vec<Vec<u8>>,
}

impl Gltf<'_> {
    fn array(&self, key: &str) -> &[Json] {
        self.root.get(key).and_then(Json::as_array).unwrap_or(&[])
    }

    /// Loads every buffer the file declares.
    fn resolve_buffers(
        &mut self,
        binary: Option<&[u8]>,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, AssetError>,
    ) -> Result<(), AssetError> {
        let declared: Vec<(Option<String>, usize)> = self
            .array("buffers")
            .iter()
            .map(|b| {
                (
                    b.get("uri").and_then(Json::as_str).map(str::to_owned),
                    b.get("byteLength").and_then(Json::as_index).unwrap_or(0),
                )
            })
            .collect();

        for (index, (uri, byte_length)) in declared.into_iter().enumerate() {
            let data = match uri {
                // No URI means the GLB's own BIN chunk, and only for buffer 0.
                None => {
                    if index != 0 {
                        return Err(bad(format!("buffer {index} has no URI and is not buffer 0")));
                    }
                    binary
                        .ok_or_else(|| bad("a buffer refers to the GLB chunk, but there is none"))?
                        .to_vec()
                }
                Some(uri) if uri.starts_with("data:") => {
                    let payload = uri
                        .split_once(";base64,")
                        .map(|(_, p)| p)
                        .ok_or_else(|| bad("only base64 data URIs are supported"))?;
                    base64::decode(payload)
                        .ok_or_else(|| bad(format!("buffer {index} has malformed base64")))?
                }
                Some(uri) => {
                    // The decoded name, not the URI: that is what the caller
                    // will look for, and "no such file: quad%20data.bin" sends
                    // a reader hunting for a file with a literal %20 in it.
                    let file = percent_decode(&uri);
                    read(&file).map_err(|e| bad(format!("buffer {index} ('{file}'): {e}")))?
                }
            };
            if byte_length > 0 && data.len() < byte_length {
                return Err(bad(format!(
                    "buffer {index} says {byte_length} bytes and has {}",
                    data.len()
                )));
            }
            self.buffers.push(data);
        }
        Ok(())
    }

    /// Resolves one accessor into `count` × `components` floats.
    ///
    /// Integer components are converted to float, and `normalized` ones are
    /// scaled to `[0, 1]` or `[-1, 1]` per the specification. That is where a
    /// quantized mesh — `KHR_mesh_quantization`, or just a UV stored as
    /// `u16` — either works or silently produces coordinates in the thousands.
    fn accessor_floats(&self, index: usize) -> Result<(Vec<f32>, usize), AssetError> {
        let accessor = self
            .array("accessors")
            .get(index)
            .ok_or_else(|| bad(format!("accessor {index} does not exist")))?;
        let count = accessor.get("count").and_then(Json::as_index).unwrap_or(0);
        let kind = accessor.get("type").and_then(Json::as_str).unwrap_or("");
        let components = match kind {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            // VEC4 and MAT2 are both four components; only their meaning
            // differs, and nothing here cares which.
            "VEC4" | "MAT2" => 4,
            "MAT3" => 9,
            "MAT4" => 16,
            other => return Err(bad(format!("accessor {index} has unknown type '{other}'"))),
        };
        let component_type = accessor.get("componentType").and_then(Json::as_index).unwrap_or(0);
        let normalized = accessor.get("normalized").and_then(Json::as_bool).unwrap_or(false);
        let size = component_size(component_type)
            .ok_or_else(|| bad(format!("accessor {index} has component type {component_type}")))?;

        // An accessor with no buffer view reads as zeros — that is the
        // specification, and it is how a sparse accessor supplies a base of
        // nothing.
        let mut out = vec![0.0_f32; count * components];
        if let Some(view_index) = accessor.get("bufferView").and_then(Json::as_index) {
            let (bytes, stride) = self.buffer_view(view_index)?;
            let offset = accessor.get("byteOffset").and_then(Json::as_index).unwrap_or(0);
            let element = stride.unwrap_or(size * components);
            for i in 0..count {
                let start = offset + i * element;
                for c in 0..components {
                    let at = start + c * size;
                    let slice = bytes.get(at..at + size).ok_or_else(|| {
                        bad(format!(
                            "accessor {index} reads past the end of buffer view {view_index}"
                        ))
                    })?;
                    out[i * components + c] = read_component(component_type, slice, normalized);
                }
            }
        }

        if let Some(sparse) = accessor.get("sparse") {
            self.apply_sparse(sparse, &mut out, components, index)?;
        }
        Ok((out, components))
    }

    /// Overwrites the elements a sparse accessor replaces.
    fn apply_sparse(
        &self,
        sparse: &Json,
        out: &mut [f32],
        components: usize,
        index: usize,
    ) -> Result<(), AssetError> {
        let count = sparse.get("count").and_then(Json::as_index).unwrap_or(0);
        let (Some(indices), Some(values)) = (sparse.get("indices"), sparse.get("values")) else {
            return Err(bad(format!("accessor {index} is sparse but has no indices or values")));
        };

        let index_view = indices.get("bufferView").and_then(Json::as_index).unwrap_or_default();
        let index_type = indices.get("componentType").and_then(Json::as_index).unwrap_or(0);
        let index_offset = indices.get("byteOffset").and_then(Json::as_index).unwrap_or(0);
        let index_size = component_size(index_type)
            .ok_or_else(|| bad(format!("accessor {index}: sparse index type {index_type}")))?;
        let (index_bytes, _) = self.buffer_view(index_view)?;

        let value_view = values.get("bufferView").and_then(Json::as_index).unwrap_or_default();
        let value_offset = values.get("byteOffset").and_then(Json::as_index).unwrap_or(0);
        let value_type = self
            .array("accessors")
            .get(index)
            .and_then(|a| a.get("componentType"))
            .and_then(Json::as_index)
            .unwrap_or(0);
        let value_size = component_size(value_type).unwrap_or(4);
        let normalized = self
            .array("accessors")
            .get(index)
            .and_then(|a| a.get("normalized"))
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let (value_bytes, _) = self.buffer_view(value_view)?;

        for i in 0..count {
            let at = index_offset + i * index_size;
            let slice = index_bytes.get(at..at + index_size).ok_or_else(|| {
                bad(format!("accessor {index}: sparse indices run past the view"))
            })?;
            let target = read_index(index_type, slice)
                .ok_or_else(|| bad(format!("accessor {index}: bad sparse index type")))?;
            for c in 0..components {
                let from = value_offset + (i * components + c) * value_size;
                let slice = value_bytes.get(from..from + value_size).ok_or_else(|| {
                    bad(format!("accessor {index}: sparse values run past the view"))
                })?;
                let slot = target * components + c;
                if slot >= out.len() {
                    return Err(bad(format!(
                        "accessor {index}: sparse index {target} is past its own count"
                    )));
                }
                out[slot] = read_component(value_type, slice, normalized);
            }
        }
        Ok(())
    }

    /// The bytes of a buffer view, and its stride if it declares one.
    fn buffer_view(&self, index: usize) -> Result<(&[u8], Option<usize>), AssetError> {
        let view = self
            .array("bufferViews")
            .get(index)
            .ok_or_else(|| bad(format!("buffer view {index} does not exist")))?;
        let buffer = view.get("buffer").and_then(Json::as_index).unwrap_or(0);
        let offset = view.get("byteOffset").and_then(Json::as_index).unwrap_or(0);
        let length = view.get("byteLength").and_then(Json::as_index).unwrap_or(0);
        let stride = view.get("byteStride").and_then(Json::as_index);
        let data = self
            .buffers
            .get(buffer)
            .ok_or_else(|| bad(format!("buffer view {index} refers to buffer {buffer}")))?;
        let end =
            offset.checked_add(length).ok_or_else(|| bad("a buffer view length overflows"))?;
        let bytes = data.get(offset..end).ok_or_else(|| {
            bad(format!("buffer view {index} runs past the end of buffer {buffer}"))
        })?;
        Ok((bytes, stride))
    }

    /// Reads indices as `u32`, whatever width they were stored at.
    fn index_values(&self, accessor: usize) -> Result<Vec<u32>, AssetError> {
        let (floats, components) = self.accessor_floats(accessor)?;
        if components != 1 {
            return Err(bad(format!("index accessor {accessor} is not SCALAR")));
        }
        Ok(floats.into_iter().map(|f| f as u32).collect())
    }

    fn build(&self) -> Result<Scene, AssetError> {
        let (materials, images) = self.materials()?;
        let mut scene = Scene { meshes: Vec::new(), materials, images };

        // Walk the default scene's roots. A file with no `scenes` is legal and
        // means "no renderable scene", not "an error" — the meshes are still
        // in the file, but nothing places them, so there is nothing to draw.
        let default = self.root.get("scene").and_then(Json::as_index).unwrap_or(0);
        let roots: Vec<usize> = self
            .array("scenes")
            .get(default)
            .and_then(|s| s.get("nodes"))
            .and_then(Json::as_array)
            .map(|n| n.iter().filter_map(Json::as_index).collect())
            .unwrap_or_default();

        for root in roots {
            self.walk_node(root, &Transform::IDENTITY, 0, &mut scene)?;
        }
        Ok(scene)
    }

    fn walk_node(
        &self,
        index: usize,
        parent: &Transform,
        depth: u32,
        scene: &mut Scene,
    ) -> Result<(), AssetError> {
        if depth > MAX_NODE_DEPTH {
            // glTF does not forbid a cycle, and no validator catches one.
            return Err(bad("the node hierarchy nests too deeply, or contains a cycle"));
        }
        let node = self
            .array("nodes")
            .get(index)
            .ok_or_else(|| bad(format!("node {index} does not exist")))?;
        let local = Transform::from_node(node);
        let world = parent.then(&local);

        if let Some(mesh_index) = node.get("mesh").and_then(Json::as_index) {
            let name = node
                .get("name")
                .and_then(Json::as_str)
                .map_or_else(|| format!("node{index}"), str::to_owned);
            self.emit_mesh(mesh_index, &world, &name, scene)?;
        }

        if let Some(children) = node.get("children").and_then(Json::as_array) {
            for child in children.iter().filter_map(Json::as_index) {
                self.walk_node(child, &world, depth + 1, scene)?;
            }
        }
        Ok(())
    }

    fn emit_mesh(
        &self,
        index: usize,
        world: &Transform,
        node_name: &str,
        scene: &mut Scene,
    ) -> Result<(), AssetError> {
        let mesh = self
            .array("meshes")
            .get(index)
            .ok_or_else(|| bad(format!("mesh {index} does not exist")))?;
        let mesh_name = mesh.get("name").and_then(Json::as_str).unwrap_or(node_name);
        let primitives = mesh.get("primitives").and_then(Json::as_array).unwrap_or(&[]);

        for (slot, primitive) in primitives.iter().enumerate() {
            // Default mode is TRIANGLES.
            let mode = primitive.get("mode").and_then(Json::as_index).unwrap_or(TRIANGLES);
            if !matches!(mode, TRIANGLES | TRIANGLE_STRIP | TRIANGLE_FAN) {
                // Points and lines: skipped rather than refused. The RHI draws
                // triangles, and a file containing a debug line is otherwise
                // perfectly usable.
                continue;
            }
            let attributes = primitive.get("attributes");
            let Some(position_accessor) =
                attributes.and_then(|a| a.get("POSITION")).and_then(Json::as_index)
            else {
                // POSITION is required by the specification.
                return Err(bad(format!("mesh {index} primitive {slot} has no POSITION")));
            };

            let (positions, components) = self.accessor_floats(position_accessor)?;
            if components != 3 {
                return Err(bad(format!("mesh {index} primitive {slot}: POSITION is not VEC3")));
            }
            let vertex_count = positions.len() / 3;

            let normals = match attributes.and_then(|a| a.get("NORMAL")).and_then(Json::as_index) {
                Some(a) => {
                    let (values, c) = self.accessor_floats(a)?;
                    if c != 3 {
                        return Err(bad(format!(
                            "mesh {index} primitive {slot}: NORMAL is not VEC3"
                        )));
                    }
                    Some(values)
                }
                None => None,
            };
            let uvs = match attributes.and_then(|a| a.get("TEXCOORD_0")).and_then(Json::as_index) {
                Some(a) => {
                    let (values, c) = self.accessor_floats(a)?;
                    if c != 2 {
                        return Err(bad(format!(
                            "mesh {index} primitive {slot}: TEXCOORD_0 is not VEC2"
                        )));
                    }
                    Some(values)
                }
                None => None,
            };

            let indices = match primitive.get("indices").and_then(Json::as_index) {
                Some(a) => self.index_values(a)?,
                // Without an index accessor the vertices are drawn in order.
                None => (0..vertex_count as u32).collect(),
            };
            let triangles = match mode {
                TRIANGLE_STRIP => strip_to_triangles(&indices),
                TRIANGLE_FAN => fan_to_triangles(&indices),
                _ => indices,
            };
            if let Some(&out_of_range) = triangles.iter().find(|&&i| i as usize >= vertex_count) {
                return Err(bad(format!(
                    "mesh {index} primitive {slot}: index {out_of_range} of {vertex_count} vertices"
                )));
            }

            let mut out = Mesh {
                name: if primitives.len() > 1 {
                    format!("{mesh_name}.{slot}")
                } else {
                    mesh_name.to_owned()
                },
                positions: Vec::with_capacity(vertex_count),
                normals: Vec::with_capacity(vertex_count),
                uvs: Vec::with_capacity(vertex_count),
                indices: triangles,
                material: primitive.get("material").and_then(Json::as_index),
            };
            for i in 0..vertex_count {
                let p = Vec3::new(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
                out.positions.push(world.point(p));
                let n = normals.as_ref().map_or(Vec3::ZERO, |values| {
                    Vec3::new(values[i * 3], values[i * 3 + 1], values[i * 3 + 2])
                });
                out.normals.push(world.normal(n));
                out.uvs.push(
                    uvs.as_ref()
                        .map_or(Vec2::ZERO, |values| Vec2::new(values[i * 2], values[i * 2 + 1])),
                );
            }
            if normals.is_none() {
                crate::mesh::generate_normals_by_position(&mut out);
            }
            if let Some(material) = out.material {
                if material >= scene.materials.len() {
                    return Err(bad(format!(
                        "mesh {index} primitive {slot} uses material {material} of {}",
                        scene.materials.len()
                    )));
                }
            }
            scene.meshes.push(out);
        }
        Ok(())
    }

    /// Reads the materials and the images they reference.
    fn materials(&self) -> Result<(Vec<Material>, Vec<Image>), AssetError> {
        let mut images: Vec<Image> = Vec::new();
        for (i, image) in self.array("images").iter().enumerate() {
            let name = image
                .get("name")
                .and_then(Json::as_str)
                .map_or_else(|| format!("image{i}"), str::to_owned);
            let source = if let Some(uri) = image.get("uri").and_then(Json::as_str) {
                if let Some((_, payload)) = uri.split_once(";base64,") {
                    ImageSource::Embedded(
                        base64::decode(payload)
                            .ok_or_else(|| bad(format!("image {i} has malformed base64")))?,
                    )
                } else {
                    ImageSource::Path(percent_decode(uri))
                }
            } else if let Some(view) = image.get("bufferView").and_then(Json::as_index) {
                let (bytes, _) = self.buffer_view(view)?;
                ImageSource::Embedded(bytes.to_vec())
            } else {
                return Err(bad(format!("image {i} has neither a URI nor a buffer view")));
            };
            images.push(Image { name, source });
        }

        // A texture points at an image through a sampler; this engine has no
        // sampler state yet, so only the image survives.
        let textures: Vec<Option<usize>> = self
            .array("textures")
            .iter()
            .map(|t| t.get("source").and_then(Json::as_index))
            .collect();

        let mut materials = Vec::new();
        for (i, material) in self.array("materials").iter().enumerate() {
            let mut out = Material {
                name: material
                    .get("name")
                    .and_then(Json::as_str)
                    .map_or_else(|| format!("material{i}"), str::to_owned),
                ..Material::default()
            };
            if let Some(pbr) = material.get("pbrMetallicRoughness") {
                if let Some(factor) = pbr.get("baseColorFactor").and_then(Json::as_array) {
                    let c: Vec<f32> = factor.iter().filter_map(Json::as_f32).collect();
                    if c.len() >= 3 {
                        out.diffuse = Vec3::new(c[0], c[1], c[2]);
                    }
                    if let Some(alpha) = c.get(3) {
                        out.opacity = alpha.clamp(0.0, 1.0);
                    }
                }
                out.metallic =
                    pbr.get("metallicFactor").and_then(Json::as_f32).unwrap_or(1.0).clamp(0.0, 1.0);
                out.roughness = pbr
                    .get("roughnessFactor")
                    .and_then(Json::as_f32)
                    .unwrap_or(1.0)
                    .clamp(0.0, 1.0);
                if let Some(texture) = pbr
                    .get("baseColorTexture")
                    .and_then(|t| t.get("index"))
                    .and_then(Json::as_index)
                {
                    out.diffuse_map =
                        textures.get(texture).copied().flatten().filter(|img| *img < images.len());
                }
            }
            materials.push(out);
        }
        Ok((materials, images))
    }
}

fn component_size(component_type: usize) -> Option<usize> {
    match component_type {
        BYTE | UNSIGNED_BYTE => Some(1),
        SHORT | UNSIGNED_SHORT => Some(2),
        UNSIGNED_INT | FLOAT => Some(4),
        _ => None,
    }
}

/// Reads one component as a float, applying `normalized` scaling.
fn read_component(component_type: usize, bytes: &[u8], normalized: bool) -> f32 {
    match component_type {
        FLOAT => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        UNSIGNED_BYTE => {
            let v = f32::from(bytes[0]);
            if normalized {
                v / 255.0
            } else {
                v
            }
        }
        BYTE => {
            let v = f32::from(i8::from_le_bytes([bytes[0]]));
            if normalized {
                // The specification's formula, which clamps -128 to -1 rather
                // than -1.008.
                (v / 127.0).max(-1.0)
            } else {
                v
            }
        }
        UNSIGNED_SHORT => {
            let v = f32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
            if normalized {
                v / 65535.0
            } else {
                v
            }
        }
        SHORT => {
            let v = f32::from(i16::from_le_bytes([bytes[0], bytes[1]]));
            if normalized {
                (v / 32767.0).max(-1.0)
            } else {
                v
            }
        }
        UNSIGNED_INT => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32,
        _ => 0.0,
    }
}

fn read_index(component_type: usize, bytes: &[u8]) -> Option<usize> {
    match component_type {
        UNSIGNED_BYTE => Some(bytes[0] as usize),
        UNSIGNED_SHORT => Some(u16::from_le_bytes([bytes[0], bytes[1]]) as usize),
        UNSIGNED_INT => Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize),
        _ => None,
    }
}

/// `a b c d` → `abc`, `cbd` — the winding of every other triangle is reversed,
/// which is what keeps a strip's faces all pointing the same way.
fn strip_to_triangles(indices: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for i in 0..indices.len().saturating_sub(2) {
        let (a, b, c) = (indices[i], indices[i + 1], indices[i + 2]);
        if i % 2 == 0 {
            out.extend_from_slice(&[a, b, c]);
        } else {
            out.extend_from_slice(&[b, a, c]);
        }
    }
    out
}

/// `a b c d` → `abc`, `acd`.
fn fan_to_triangles(indices: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for i in 1..indices.len().saturating_sub(1) {
        out.extend_from_slice(&[indices[0], indices[i], indices[i + 1]]);
    }
    out
}

/// Decodes `%20` and friends in a URI.
///
/// glTF URIs are percent-encoded, so a texture in a folder with a space in its
/// name arrives as `My%20Textures/wood.png` and does not exist on disk under
/// that name.
fn percent_decode(uri: &str) -> String {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
            if let Some(byte) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| uri.to_owned())
}

/// A node's transform, kept as a 4×3 affine plus the normal matrix.
///
/// A full 4×4 is not needed — glTF node transforms are affine — and keeping
/// the normal matrix alongside means the inverse transpose is computed once per
/// node rather than once per vertex.
#[derive(Clone, Copy, Debug)]
struct Transform {
    /// Column-major upper 3×3.
    basis: [[f32; 3]; 3],
    translation: Vec3,
    /// Inverse transpose of `basis`, for normals.
    normal_basis: [[f32; 3]; 3],
}

impl Transform {
    const IDENTITY: Self = Self {
        basis: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: Vec3::ZERO,
        normal_basis: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    fn new(basis: [[f32; 3]; 3], translation: Vec3) -> Self {
        Self { basis, translation, normal_basis: inverse_transpose(basis) }
    }

    fn from_node(node: &Json) -> Self {
        if let Some(m) = node.get("matrix").and_then(Json::as_array) {
            let v: Vec<f32> = m.iter().filter_map(Json::as_f32).collect();
            if v.len() == 16 {
                // glTF matrices are column-major, which is also this engine's
                // convention, so the columns map straight across.
                return Self::new(
                    [[v[0], v[1], v[2]], [v[4], v[5], v[6]], [v[8], v[9], v[10]]],
                    Vec3::new(v[12], v[13], v[14]),
                );
            }
        }
        // Otherwise TRS, applied in the specification's order: scale, then
        // rotate, then translate.
        let t = floats(node, "translation", [0.0, 0.0, 0.0]);
        let t = Vec3::new(t[0], t[1], t[2]);
        let s = floats(node, "scale", [1.0, 1.0, 1.0]);
        let s = Vec3::new(s[0], s[1], s[2]);
        // glTF stores a quaternion as xyzw, not wxyz. Reading it the other way
        // round produces a rotation that looks almost right, which is worse
        // than one that looks wrong.
        let r = floats(node, "rotation", [0.0, 0.0, 0.0, 1.0]);

        let [x, y, z, w] = r;
        let rotation = [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)],
            [2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)],
            [2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)],
        ];
        let basis = [
            [rotation[0][0] * s.x, rotation[0][1] * s.x, rotation[0][2] * s.x],
            [rotation[1][0] * s.y, rotation[1][1] * s.y, rotation[1][2] * s.y],
            [rotation[2][0] * s.z, rotation[2][1] * s.z, rotation[2][2] * s.z],
        ];
        Self::new(basis, t)
    }

    /// `self` followed by `child` — the child's transform applied in the
    /// parent's space.
    fn then(&self, child: &Self) -> Self {
        let mut basis = [[0.0_f32; 3]; 3];
        for (c, column) in basis.iter_mut().enumerate() {
            for (r, slot) in column.iter_mut().enumerate() {
                *slot = self.basis[0][r] * child.basis[c][0]
                    + self.basis[1][r] * child.basis[c][1]
                    + self.basis[2][r] * child.basis[c][2];
            }
        }
        let t = self.point(child.translation);
        Self::new(basis, t)
    }

    fn point(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.basis[0][0] * p.x
                + self.basis[1][0] * p.y
                + self.basis[2][0] * p.z
                + self.translation.x,
            self.basis[0][1] * p.x
                + self.basis[1][1] * p.y
                + self.basis[2][1] * p.z
                + self.translation.y,
            self.basis[0][2] * p.x
                + self.basis[1][2] * p.y
                + self.basis[2][2] * p.z
                + self.translation.z,
        )
    }

    /// Transforms a normal by the inverse transpose, and renormalizes.
    fn normal(&self, n: Vec3) -> Vec3 {
        if n == Vec3::ZERO {
            // Left for `generate_normals_by_position` to fill in.
            return Vec3::ZERO;
        }
        let m = &self.normal_basis;
        let out = Vec3::new(
            m[0][0] * n.x + m[1][0] * n.y + m[2][0] * n.z,
            m[0][1] * n.x + m[1][1] * n.y + m[2][1] * n.z,
            m[0][2] * n.x + m[1][2] * n.y + m[2][2] * n.z,
        );
        if out.length_squared() > 1.0e-12 {
            out.normalize()
        } else {
            Vec3::Y
        }
    }
}

/// Reads a fixed-length float array from a node, or the fallback.
///
/// A member of the wrong length is treated as absent rather than padded: a
/// `"translation": [1, 2]` is a malformed file, and inventing its third
/// component would move geometry somewhere nobody asked for.
fn floats<const N: usize>(node: &Json, key: &str, fallback: [f32; N]) -> [f32; N] {
    let Some(array) = node.get(key).and_then(Json::as_array) else {
        return fallback;
    };
    let values: Vec<f32> = array.iter().filter_map(Json::as_f32).collect();
    if values.len() == N {
        std::array::from_fn(|i| values[i])
    } else {
        fallback
    }
}

/// Inverse transpose of a 3×3, by the adjugate.
///
/// This is the matrix that transforms normals. Using the basis itself is
/// correct only without non-uniform scale: squash a sphere on one axis and its
/// normals tilt the wrong way, which looks like broken lighting rather than
/// broken geometry. A singular basis — scale zero on an axis — falls back to
/// the identity rather than producing `NaN`.
fn inverse_transpose(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let cofactor = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            m[1][2] * m[2][0] - m[1][0] * m[2][2],
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
        ],
        [
            m[0][2] * m[2][1] - m[0][1] * m[2][2],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            m[0][1] * m[2][0] - m[0][0] * m[2][1],
        ],
        [
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
            m[0][2] * m[1][0] - m[0][0] * m[1][2],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ];
    let det = m[0][0] * cofactor[0][0] + m[0][1] * cofactor[0][1] + m[0][2] * cofactor[0][2];
    if det.abs() < 1.0e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv = 1.0 / det;
    // The cofactor matrix divided by the determinant *is* the inverse
    // transpose: the adjugate is its transpose, so skipping that transpose is
    // the whole trick.
    let mut out = [[0.0_f32; 3]; 3];
    for c in 0..3 {
        for r in 0..3 {
            out[c][r] = cofactor[c][r] * inv;
        }
    }
    out
}

/// Test-only helper: `Result::unwrap_err`, but with a message.
#[cfg(test)]
trait UnwrapErrOr<T> {
    fn unwrap_err_or_else(self, f: impl FnOnce() -> AssetError) -> AssetError;
}

#[cfg(test)]
impl<T: std::fmt::Debug> UnwrapErrOr<T> for Result<T, AssetError> {
    fn unwrap_err_or_else(self, f: impl FnOnce() -> AssetError) -> AssetError {
        match self {
            Err(e) => e,
            Ok(_) => f(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest conforming document: one triangle, one embedded buffer.
    fn minimal(extra: &str) -> String {
        format!(
            r#"{{
              "asset": {{"version": "2.0"}},
              "scene": 0,
              "scenes": [{{"nodes": [0]}}],
              "nodes": [{{"mesh": 0}}],
              "meshes": [{{"primitives": [{{"attributes": {{"POSITION": 0}}}}]}}],
              "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}}
              ],
              "bufferViews": [{{"buffer": 0, "byteOffset": 0, "byteLength": 36}}],
              "buffers": [{{"byteLength": 36, "uri": "data:application/octet-stream;base64,{}"}}]
              {extra}
            }}"#,
            // Three vertices: (0,0,0), (1,0,0), (0,1,0).
            "AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"
        )
    }

    #[test]
    fn a_minimal_document_parses() {
        let scene = parse(&minimal(""), None).expect("parses");
        assert_eq!(scene.validate(), None);
        assert_eq!(scene.meshes.len(), 1);
        let m = &scene.meshes[0];
        assert_eq!(m.positions.len(), 3);
        assert_eq!(m.triangle_count(), 1);
        assert_eq!(m.positions[1], Vec3::X);
        // No index accessor means "draw the vertices in order".
        assert_eq!(m.indices, vec![0, 1, 2]);
        // No NORMAL means they are generated.
        assert!((m.normals[0].length() - 1.0).abs() < 1e-5);
        // No TEXCOORD_0 means zeros, not a missing array.
        assert_eq!(m.uvs.len(), 3);
    }

    #[test]
    fn a_missing_position_attribute_is_refused() {
        // POSITION is required by the specification, and a primitive without
        // one cannot be drawn at all.
        let text = minimal("").replace(r#""POSITION": 0"#, r#""COLOR_0": 0"#);
        let e = parse(&text, None).unwrap_err();
        assert!(e.to_string().contains("POSITION"), "{e}");
    }

    #[test]
    fn a_dangling_reference_is_named_rather_than_panicking() {
        for (from, to, expect) in [
            (
                r#""bufferView": 0, "componentType": 5126"#,
                r#""bufferView": 9, "componentType": 5126"#,
                "buffer view 9",
            ),
            (r#""POSITION": 0"#, r#""POSITION": 7"#, "accessor 7"),
            (r#""nodes": [{"mesh": 0}]"#, r#""nodes": [{"mesh": 4}]"#, "mesh 4"),
            (r#""scenes": [{"nodes": [0]}]"#, r#""scenes": [{"nodes": [6]}]"#, "node 6"),
            (r#""buffer": 0"#, r#""buffer": 3"#, "buffer 3"),
        ] {
            let text = minimal("").replace(from, to);
            let e =
                parse(&text, None).unwrap_err_or_else(|| panic!("{to} should have been refused"));
            assert!(e.to_string().contains(expect), "wanted {expect:?}, got {e}");
        }
    }

    #[test]
    fn an_accessor_that_reads_past_its_view_is_refused() {
        // Truncating the view rather than the buffer: the accessor still says
        // three vertices.
        let text = minimal("").replace(r#""byteLength": 36}]"#, r#""byteLength": 12}]"#);
        let e = parse(&text, None).unwrap_err();
        assert!(e.to_string().contains("past the end"), "{e}");
    }

    #[test]
    fn an_out_of_range_index_is_refused_before_it_reaches_the_gpu() {
        // Indices [0, 1, 99] over three vertices. Caught here rather than at
        // the draw call, which is where it would otherwise surface — far from
        // the file that caused it.
        let text = minimal("")
            .replace(
                r#""attributes": {"POSITION": 0}"#,
                r#""attributes": {"POSITION": 0}, "indices": 1"#,
            )
            .replace(
                r#"{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}"#,
                r#"{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                   {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}"#,
            )
            .replace(
                r#""bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}]"#,
                r#""bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                                   {"buffer": 1, "byteOffset": 0, "byteLength": 6}]"#,
            )
            .replace(
                r#""buffers": [{"byteLength": 36,"#,
                r#""buffers": [{"byteLength": 6, "uri": "data:application/octet-stream;base64,AAABAGMA"}, {"byteLength": 36,"#,
            )
            // The second buffer is now index 1, so the position view must keep
            // pointing at it.
            .replace(
                r#""bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},"#,
                r#""bufferViews": [{"buffer": 1, "byteOffset": 0, "byteLength": 36},"#,
            )
            .replace(
                r#"{"buffer": 1, "byteOffset": 0, "byteLength": 6}]"#,
                r#"{"buffer": 0, "byteOffset": 0, "byteLength": 6}]"#,
            );
        let e = parse(&text, None).unwrap_err();
        assert!(e.to_string().contains("index 99"), "{e}");
    }

    #[test]
    fn an_external_buffer_cannot_be_read_by_parse_and_says_so() {
        // `parse` has no filesystem. The error names the file and the remedy
        // rather than reporting a missing buffer.
        let text = minimal("").replace(
            r#""uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA""#,
            r#""uri": "geometry.bin""#,
        );
        let e = parse(&text, None).unwrap_err();
        assert!(e.to_string().contains("geometry.bin"), "{e}");
        assert!(e.to_string().contains("parse_with()"), "{e}");
    }

    #[test]
    fn parse_with_resolves_external_buffers_through_the_caller() {
        // What the VFS needs: the same file, with the buffer supplied by
        // whoever owns the content.
        let text = minimal("").replace(
            r#""uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA""#,
            r#""uri": "geometry.bin""#,
        );
        let mut asked: Vec<String> = Vec::new();
        let scene = parse_with(&text, None, &mut |uri| {
            asked.push(uri.to_owned());
            // Three vertices: (0,0,0), (1,0,0), (0,1,0).
            let mut bytes = vec![0_u8; 36];
            bytes[12..16].copy_from_slice(&1.0_f32.to_le_bytes());
            bytes[28..32].copy_from_slice(&1.0_f32.to_le_bytes());
            Ok(bytes)
        })
        .expect("parses");
        assert_eq!(asked, ["geometry.bin"], "the caller is asked for exactly what the file names");
        assert_eq!(scene.meshes[0].positions[1], Vec3::X);
    }

    #[test]
    fn parse_with_reports_what_the_caller_could_not_supply() {
        let text = minimal("").replace(
            r#""uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA""#,
            r#""uri": "geometry.bin""#,
        );
        let e = parse_with(&text, None, &mut |uri| {
            Err(AssetError::Io { detail: format!("no such mount for '{uri}'") })
        })
        .unwrap_err();
        assert!(e.to_string().contains("geometry.bin"), "{e}");
        assert!(e.to_string().contains("no such mount"), "{e}");
    }

    #[test]
    fn a_node_cycle_is_refused_rather_than_recursing_forever() {
        // glTF does not forbid a node being its own ancestor, and no validator
        // catches it.
        let text = minimal("").replace(
            r#""nodes": [{"mesh": 0}]"#,
            r#""nodes": [{"mesh": 0, "children": [1]}, {"children": [0]}]"#,
        );
        let e = parse(&text, None).unwrap_err();
        assert!(e.to_string().contains("cycle") || e.to_string().contains("deeply"), "{e}");
    }

    #[test]
    fn transforms_compose_down_the_hierarchy() {
        // Parent translates by (10,0,0) and scales by 2; the child translates
        // by (1,0,0). The vertex at the origin must land at 10 + 2*1 = 12.
        let text = minimal("").replace(
            r#""nodes": [{"mesh": 0}]"#,
            r#""nodes": [
                 {"translation": [10,0,0], "scale": [2,2,2], "children": [1]},
                 {"mesh": 0, "translation": [1,0,0]}
               ]"#,
        );
        let scene = parse(&text, None).expect("parses");
        assert_eq!(scene.meshes[0].positions[0], Vec3::new(12.0, 0.0, 0.0));
        // And the scaled unit vector along X: 10 + 2*(1+1) = 14.
        assert_eq!(scene.meshes[0].positions[1], Vec3::new(14.0, 0.0, 0.0));
    }

    #[test]
    fn a_quarter_turn_about_y_moves_x_onto_minus_z() {
        // Right-handed, +Y up: this is the convention check. If the quaternion
        // were read as wxyz, or the handedness flipped, this lands elsewhere.
        let text = minimal("").replace(
            r#""nodes": [{"mesh": 0}]"#,
            r#""nodes": [{"mesh": 0, "rotation": [0, 0.7071068, 0, 0.7071068]}]"#,
        );
        let scene = parse(&text, None).expect("parses");
        let p = scene.meshes[0].positions[1];
        assert!((p.x).abs() < 1e-4 && (p.z + 1.0).abs() < 1e-4, "{p:?}");
    }

    #[test]
    fn a_matrix_node_is_read_column_major() {
        // The same translation written as a matrix. Row-major would put the
        // translation in the wrong place and this would fail.
        let text = minimal("").replace(
            r#""nodes": [{"mesh": 0}]"#,
            r#""nodes": [{"mesh": 0, "matrix":
                 [1,0,0,0, 0,1,0,0, 0,0,1,0, 5,6,7,1]}]"#,
        );
        let scene = parse(&text, None).expect("parses");
        assert_eq!(scene.meshes[0].positions[0], Vec3::new(5.0, 6.0, 7.0));
    }

    #[test]
    fn non_uniform_scale_tilts_normals_the_right_way() {
        // Squashing on Y must not leave a normal that was (0,0,1) pointing
        // somewhere else, and must tilt a diagonal normal *against* the squash.
        // Using the basis instead of its inverse transpose gets this backwards,
        // which looks like broken lighting rather than broken geometry.
        let m = [[1.0, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 1.0]];
        let t = Transform::new(m, Vec3::ZERO);
        let flat = t.normal(Vec3::Z);
        assert!((flat.z - 1.0).abs() < 1e-5, "{flat:?}");

        let diagonal = t.normal(Vec3::new(0.0, 1.0, 1.0).normalize());
        // Squashing Y by 4 makes the surface flatter, so its normal tilts
        // *towards* Y, not away.
        assert!(diagonal.y > 0.9, "the normal did not tilt towards Y: {diagonal:?}");
    }

    #[test]
    fn a_singular_transform_does_not_produce_nan_normals() {
        // Scale zero on an axis — a flattened node, which exporters do emit.
        let t = Transform::new([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], Vec3::ZERO);
        let n = t.normal(Vec3::Z);
        assert!(n.x.is_finite() && n.y.is_finite() && n.z.is_finite(), "{n:?}");
        assert!((n.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_triangle_strip_alternates_winding() {
        // Without the flip, every other triangle in a strip faces backwards and
        // back-face culling punches holes in it.
        assert_eq!(strip_to_triangles(&[0, 1, 2, 3, 4]), vec![0, 1, 2, 2, 1, 3, 2, 3, 4]);
        assert!(strip_to_triangles(&[0, 1]).is_empty());
    }

    #[test]
    fn a_triangle_fan_shares_its_first_vertex() {
        assert_eq!(fan_to_triangles(&[0, 1, 2, 3, 4]), vec![0, 1, 2, 0, 2, 3, 0, 3, 4]);
        assert!(fan_to_triangles(&[0, 1]).is_empty());
    }

    #[test]
    fn normalized_integer_components_scale_to_the_unit_range() {
        // A UV stored as u16 either works or silently produces coordinates in
        // the thousands.
        assert!((read_component(UNSIGNED_SHORT, &[0xff, 0xff], true) - 1.0).abs() < 1e-6);
        assert!((read_component(UNSIGNED_BYTE, &[255], true) - 1.0).abs() < 1e-6);
        assert!((read_component(SHORT, &[0xff, 0x7f], true) - 1.0).abs() < 1e-6);
        // And the specification's clamp: -32768/32767 is -1, not -1.00003.
        assert!((read_component(SHORT, &[0x00, 0x80], true) + 1.0).abs() < 1e-6);
        assert!((read_component(BYTE, &[0x80], true) + 1.0).abs() < 1e-6);
        // Unnormalized stays as written.
        assert!((read_component(UNSIGNED_SHORT, &[0xff, 0xff], false) - 65535.0).abs() < 1.0);
    }

    #[test]
    fn percent_escapes_in_uris_decode() {
        // A texture in a folder with a space arrives as My%20Textures and does
        // not exist on disk under that name.
        assert_eq!(percent_decode("My%20Textures/wood.png"), "My Textures/wood.png");
        assert_eq!(percent_decode("plain.png"), "plain.png");
        assert_eq!(percent_decode("100%"), "100%", "a trailing % is left alone");
        assert_eq!(percent_decode("%zz"), "%zz", "invalid hex is left alone");
    }

    #[test]
    fn a_glb_with_a_bad_header_is_refused() {
        assert!(split_glb(b"glTF").is_err(), "truncated");
        let wrong_version = {
            let mut v = Vec::new();
            v.extend_from_slice(&GLB_MAGIC.to_le_bytes());
            v.extend_from_slice(&1_u32.to_le_bytes());
            v.extend_from_slice(&12_u32.to_le_bytes());
            v
        };
        let e = split_glb(&wrong_version).unwrap_err();
        assert!(e.to_string().contains("version 1"), "{e}");
    }

    #[test]
    fn a_glb_chunk_running_past_the_end_is_refused() {
        let mut v = Vec::new();
        v.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        v.extend_from_slice(&2_u32.to_le_bytes());
        v.extend_from_slice(&24_u32.to_le_bytes());
        v.extend_from_slice(&999_u32.to_le_bytes()); // chunk length
        v.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        v.extend_from_slice(b"{}  ");
        let e = split_glb(&v).unwrap_err();
        assert!(e.to_string().contains("past the end"), "{e}");
    }

    #[test]
    fn material_factors_are_read_and_clamped() {
        let text = minimal(
            r#", "materials": [{"name": "m", "pbrMetallicRoughness": {
                 "baseColorFactor": [0.1, 0.2, 0.3, 0.5],
                 "metallicFactor": 5.0, "roughnessFactor": -1.0}}]"#,
        );
        let scene = parse(&text, None).expect("parses");
        let m = &scene.materials[0];
        assert!((m.diffuse.x - 0.1).abs() < 1e-6);
        assert!((m.opacity - 0.5).abs() < 1e-6);
        assert!((m.metallic - 1.0).abs() < 1e-6, "clamped");
        assert!((m.roughness - 0.0).abs() < 1e-6, "clamped");
    }

    #[test]
    fn a_material_with_no_pbr_block_gets_the_defaults() {
        let scene = parse(&minimal(r#", "materials": [{"name": "bare"}]"#), None).expect("parses");
        assert_eq!(scene.materials[0], Material { name: "bare".into(), ..Material::default() });
    }

    #[test]
    fn a_file_with_no_scenes_yields_no_meshes() {
        // Legal, and means "nothing places these meshes" rather than an error.
        let text = minimal("").replace(r#""scenes": [{"nodes": [0]}],"#, "");
        let scene = parse(&text, None).expect("parses");
        assert!(scene.meshes.is_empty());
    }

    #[test]
    fn points_and_lines_are_skipped_not_refused() {
        // The RHI draws triangles. A file with a debug line in it is otherwise
        // perfectly usable.
        let text = minimal("").replace(
            r#""attributes": {"POSITION": 0}}]"#,
            r#""attributes": {"POSITION": 0}, "mode": 1}]"#,
        );
        let scene = parse(&text, None).expect("parses");
        assert!(scene.meshes.is_empty());
    }
}
