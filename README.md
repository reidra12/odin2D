# mesh2d

Data-oriented 2D mesh deformation pipeline rewritten in Odin with Structure-of-Arrays (SoA) pools and zero heap allocations in the per-frame evaluation path.

## Structure

- `core/mesh` — `Mesh_Vertex_Pool`, base reset, interleaved `[X, Y, U, V]` GPU output marshalling, vertex picking, and structural/finiteness validation.
- `core/parameters` — 1D and 2D parameter matrix solver (`solve_parameters`) with row-major 2D weight accumulation.
- `core/morph` — `Keyframe_Delta_Pool`, 4-wide unrolled morph delta blending, and editor inverse delta write-back.
- `core/ffd` — Warp grid pools, quad cell indexing, bilinear forward evaluation (additive, absolute, and post-morph modes), and 2D Newton-Raphson inverse bilinear solving.
- `core/hierarchy` — Up to 4-layer parent-before-child hierarchy validation (cycles, depth, sort order, binding lengths) and single-pass propagation.
- `core/pipeline` — Full 4-stage pipeline controller (`reset -> morph -> warp -> marshal GPU output`).
- `test/` — Unit and integration tests for parameters, morphing, validation, FFD inverse/forward math, hierarchy propagation, and full pipeline composition.
- `examples/` — Runnable example animating a morphed quad inside a 2-layer warp hierarchy.
- `benchmark/` — Steady-state deformation pipeline benchmark.

## Commands

Run from `mesh2d/`:

```sh
odin run .
odin run examples

# Tests and benchmark
odin test test -all-packages
odin run benchmark -o:speed
