# Codebase Audit Report

## Summary

Reviewed the mesh, parameter, morph, FFD, hierarchy, pipeline, example, benchmark, and test code. Fixed the failing hierarchy validation test behavior and two documentation/example command issues.

## Findings and fixes

### Hierarchy errors depended on missing bindings

`validate_warp_hierarchy` checked topology and child bindings in a single pass. An incomplete child could therefore return `Missing_Control_Bindings` before the validator reached a deeper hierarchy violation. The existing five-layer test expected topology errors to take precedence.

**Fix:** Split validation into two passes: validate parent references, cycles, depth, and sort order first; then validate child binding presence and lengths. Added a regression assertion that a valid-depth child still reports missing bindings.

### Example imports pointed outside the workspace

`examples/main.odin` used `../../core/...`, but its package is one directory below the workspace root. As a result, the documented example command did not compile.

**Fix:** Changed the imports to `../core/...`.

### README paths and commands were stale

The README referred to nonexistent `tests/` and `examples/deform_mesh` paths, and included `//test`, which is not a shell comment.

**Fix:** Updated the structure and commands to match the existing `test/`, `examples/`, and `benchmark/` directories.

## Remaining robustness considerations

- `parameters.solve_parameters` indexes caller-provided configs, input arrays, coordinate arrays, and weight arrays without validating offsets or lengths. Callers must currently provide internally consistent configs and buffers; invalid inputs can trigger bounds failures.
- Several deformation operations rely on assert-checked preconditions, such as completed mesh/grid bindings and valid hierarchy ordering. Callers should validate and bind data before invoking the pipeline.

These are API-hardening opportunities; changing their error-reporting contracts was outside the focused fixes above.

## Verification

- `odin test test -all-packages` — passed; 10 tests.
- `odin run .` — passed.
- `odin run examples` — passed.
- `odin run benchmark -o:speed` — passed; reported 0 steady-state allocations across measured sizes up to 100,000 vertices.
