<!--
  SPDX-License-Identifier: MIT
  Copyright (c) 2026 Maifee Ul Asad
-->

# MUA Engine — assets

> Author: **Maifee Ul Asad** · License: **MIT**

Mesh import: turning files other programs wrote into geometry this engine can
draw.

---

## Why this is a separate repository

The engine is **programming-first**: geometry comes from
[procedural generation](https://github.com/MUAEngine/docs/blob/main/analysis/09-procedural-generation.md),
and that is the path the core is built around. But "programming-first" is not
"programming-only" — a terrain generator still needs a rock to scatter, and
nobody writes a rock as a vertex list.

Import belongs outside the core for the same reason physics does: file formats
are somebody else's decisions, changing on somebody else's schedule. The core
knows about [`Mesh`](crates/mua-assets/src/mesh.rs) — positions, normals, UVs,
indices. It does not know what an OBJ file is, and when the next format
arrives it still will not need to.

## What it does

| Format | Status | Notes |
|---|---|---|
| OBJ | **working** | Geometry, groups, n-gons, negative indices, generated normals |
| MTL | **working** | Diffuse, specular, shininess, opacity, diffuse map path |
| glTF 2.0 | **working** | `.gltf` and `.glb`, node hierarchy, sparse accessors, metallic-roughness materials |
| PNG | **working** | Every colour type and bit depth except interlaced; decoded to 8-bit RGBA |
| JPEG | **not planned for now** | Thousands of lines for a correct decoder; re-export as PNG |
| FBX | **not planned** | See below |

```rust
use mua_assets::obj;

let scene = obj::load("model.obj")?;
println!("{} triangles in {} meshes", scene.triangle_count(), scene.meshes.len());
# Ok::<(), mua_assets::AssetError>(())
```

**159 tests.**

```bash
make test
```

### glTF, in detail

glTF 2.0 is a **real specification** with a conformance suite, which changes how
the parser is written: where the OBJ reader guesses at what exporters meant,
this one follows the document and says so when a file violates it.

Read: `.gltf` and `.glb`, external / embedded / `data:` buffers, every accessor
component type with `byteStride` and `normalized`, **sparse accessors**, the
node hierarchy with both `matrix` and TRS, `TRIANGLES` / `TRIANGLE_STRIP` /
`TRIANGLE_FAN`, metallic-roughness materials, and images by URI, `data:` URI or
buffer view.

Decisions worth knowing:

**Nothing is converted.** glTF is right-handed, +Y up, -Z forward, with
counter-clockwise front faces — and so is this engine. That is the main reason
glTF fits here better than a format needing a handedness flip: *a conversion you
cannot see is a conversion you will apply twice.*

**The node hierarchy is kept.** Meshes come out in **node-local space**, with
the hierarchy in `Scene::nodes`.

An earlier version baked each node's world matrix into its vertices at import.
That is right for a static prop and destroys exactly the structure animation
drives and an editor edits — a rigid segmented character arrives welded into one
pose. The [Mitsuba 3 teardown](https://github.com/MUAEngine/study/blob/main/teardowns/mitsuba3.md)
is where that was finally named: hierarchy is an *authoring* structure, and it
is flattened on the way to the renderer, not on the way in from the file.

`Scene::flatten` still does the baking — the same operation, at a time the
caller chooses. Normals go through the **inverse transpose** of the upper 3×3,
not the matrix itself: squash a sphere on one axis with the wrong one and its
normals tilt the wrong way, which reads as broken lighting rather than broken
geometry. A mesh drawn by two nodes is duplicated, because afterwards there is
no other way to place it twice.

OBJ has no hierarchy and still produces one identity node per mesh, so every
importer yields the same shape and no consumer needs two code paths.

**Buffers can come from anywhere.** `gltf::load` reads from the filesystem;
`gltf::parse_with` takes a closure, so a virtual filesystem, an archive or a
network cache can answer instead. That entry point exists because the first
sample to put this crate together with the engine's asset system could load a
`.glb` and **not** a `.gltf` with an external `.bin` beside it. Neither crate
was wrong on its own; the seam between them had no door in it.

**The container is chosen by content, not extension.** A `.glb` named `.gltf`
loads, because that mistake is common and the magic number is unambiguous.

**A node cycle is refused.** glTF does not forbid a node being its own
ancestor and no validator catches it; a recursive walk would never return.

**Normalized integers are scaled.** A UV stored as `u16` either works or
silently produces coordinates in the thousands. The specification's clamp is
applied too, so `-32768/32767` is `-1`, not `-1.00003`.

### OBJ, in detail

The format is thirty years old, has no formal specification, and every
exporter writes a slightly different dialect. The reference used here is the
original Wavefront Advanced Visualizer manual's file-format appendix, as
circulated at <http://www.martinreddy.net/gfx/3d/OBJ.spec>.

Accepted beyond the obvious:

- A fourth rational `w` on `v`, which is ignored.
- `vt` with one, two or three components.
- All four face-vertex forms: `v`, `v/vt`, `v//vn`, `v/vt/vn`.
- **Negative indices**, counting back from the end of what has been declared
  *so far* — which is why resolution happens during the parse, not after it.
- N-gon faces, fan-triangulated.
- Unsupported statements (`curv`, `surf`, `vp`, smoothing groups) are parsed
  past rather than rejected. They describe free-form geometry this engine does
  not render, and a file that contains one is otherwise perfectly usable.

Three decisions worth knowing about:

**One mesh, one material.** A `usemtl` partway through geometry splits the
mesh. A draw call has one material, so a mesh does too; doing the split at
import time means the renderer never has to.

**Corners are deduplicated by the `(v, vt, vn)` triple.** OBJ stores positions,
UVs and normals in separate arrays indexed independently; GPUs want one
interleaved vertex buffer. Two corners with the same triple become one vertex,
and a hard texture seam — one position, two UVs — correctly stays two.

**Missing normals are generated, area-weighted, across UV seams.** Accumulating
the *unnormalized* cross product per face gives large triangles proportionally
more influence than slivers, which keeps the result stable under
retriangulation. Accumulation is keyed by the **OBJ position index**, not the
output vertex index: the two vertices either side of a seam are the same point
on the surface, and keying by vertex would give each only the faces on its own
side — a shading crease down a surface that is actually smooth. On a UV-mapped
torus that crease runs the whole way round.

### Textures: PNG, decoded here

glTF carries PNG, and PNG is zlib-compressed, so there is no reading textures
without DEFLATE. Both are in this crate, for the same reason the JSON reader is:
this is the code that walks over attacker-controlled data, and `unsafe_code =
"forbid"` plus something a person can read in one sitting is worth more here
than a few percent of throughput.

| Supported | Not supported |
|---|---|
| Colour types 0, 2, 3, 4, 6 | Interlacing (Adam7) — refused **by name** |
| Bit depths 1, 2, 4, 8, 16 | 16-bit precision (reduced to 8) |
| All five row filters | Gamma, ICC profiles |
| `tRNS` transparency | JPEG, WebP, KTX, DDS — each named in the error |

Details that are easy to get wrong, each with a test:

- **The average filter needs a 9-bit intermediate.** `(left + up) / 2` in `u8`
  wraps and corrupts the row, visibly.
- **Paeth's tie-breaking order is part of the specification.** Left beats up,
  up beats up-left. Get it wrong and the image is subtly, survivably wrong.
- **Scaling a 4-bit sample is a multiply, not a shift.** `0b1111 << 4` is 240 —
  a white that is not quite white.
- **An overlapping back-reference must be copied one byte at a time.** Distance
  1, length 300 is how DEFLATE writes a run; a block copy reads stale bytes.
- **The zlib checksum is verified.** A PNG whose pixels are subtly corrupt is
  far harder to diagnose from the image than from a message.
- **The header is checked before anything is allocated.** Eight bytes can claim
  four billion pixels a side; the allocation is the attack, not the decoding.

There is a deterministic sweep over 2,000 malformed inputs asserting the
decompressor never panics and never exceeds its output cap, and a test that
truncates a real PNG at *every* length.

## Errors name the line

A mesh importer that says "parse failed" and nothing else makes a
200,000-line OBJ unusable. Every parse error carries a
[`Location`](crates/mua-assets/src/error.rs), and the messages explain the
things about OBJ that actually surprise people:

```text
line 412: vertex index 0 is out of range; the file has 8184. OBJ indices are
1-based, and negative means counting back from the end.
```

### A missing MTL file is not an error

Models routinely arrive without their material library. `load` reads whatever
MTL files it finds next to the OBJ, ignores the ones it cannot read or parse,
and leaves the affected meshes with `material: None`. The triangles are the
part worth having.

## What it does not do

- **No image decoding yet.** `Material::diffuse_map` indexes `Scene::images`,
  and an `Image` is either a path or the bytes the file carried. Turning those
  into pixels is the next piece of work.
- **No skinning, animation or morph targets.** The data is in the glTF and this
  reader ignores it; a flattened scene has nowhere to put it.
- **No animation sampling.** The hierarchy is imported; glTF's animation
  channels that drive it are not read yet.
- **No unsafe code.** `unsafe_code = "forbid"` at the workspace root: parsing
  untrusted files is exactly where it must not appear.

### Why FBX is not planned

FBX is a proprietary Autodesk format with no published specification. The
binary layout is undocumented and has changed across versions; every
open-source reader is reverse-engineered and breaks on files from a newer
exporter. Autodesk's own SDK is a closed-source binary with a licence
incompatible with MIT, so it cannot be a dependency of this engine.

The practical answer: **export to glTF or OBJ.** Blender, Maya, 3ds Max,
Houdini and Unity all do it, and glTF was designed for exactly this handoff.
Reverse-engineering FBX would mean maintaining a parser that breaks whenever
Autodesk changes something, for a format the industry is already migrating
away from.

## Rendering an imported mesh

[`samples/obj_viewer`](https://github.com/MUAEngine/samples) loads an OBJ,
normalizes its scale, and renders it through the RHI — the same validated path
the procedural samples use.

`Mesh::normalize_scale` exists because models arrive in whatever unit the
artist's scene used — metres, centimetres, inches — and **OBJ records none of
it.** Without normalizing, a loaded model is either invisible or fills the
screen, which looks exactly like a broken importer.

## Layout

```
crates/mua-assets/
  src/error.rs   AssetError, Location — every error names its line
  src/mesh.rs    Mesh, Material, Scene, validate(), normalize_scale()
  src/obj.rs     Wavefront OBJ
  src/mtl.rs     Wavefront MTL
  tests/         Loading real files from disk
```

## Related

- [docs](https://github.com/MUAEngine/docs) — analysis, ADRs, guides
- [core](https://github.com/MUAEngine/core) — ECS, math, procedural generation
- [render](https://github.com/MUAEngine/render) — RHI and frame graph
- [samples](https://github.com/MUAEngine/samples) — runnable examples
