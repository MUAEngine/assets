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
| glTF 2.0 | planned | The modern interchange format; skinning and PBR materials |
| FBX | **not planned** | See below |

```rust
use mua_assets::obj;

let scene = obj::load("model.obj")?;
println!("{} triangles in {} meshes", scene.triangle_count(), scene.meshes.len());
# Ok::<(), mua_assets::AssetError>(())
```

**66 tests.**

```bash
make test
```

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

### Errors name the line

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

- **No textures are loaded.** `Material::diffuse_map` is a path; decoding image
  files is a separate concern, and the renderer has no texture path yet.
- **No scene graph.** OBJ has no transforms, so there is nothing to build one
  from. glTF does, and will need `Scene` to grow nodes.
- **No skinning, animation or PBR materials.** Also glTF's department.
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
