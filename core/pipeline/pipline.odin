package pipeline

import "../mesh"
import "../morph"
import "../ffd"
import "../hierarchy"
import "../parameters"

Deformation_Pipeline_Context :: struct {
	meshes:            []mesh.Mesh_Vertex_Pool,
	warps:             []ffd.Warp_Grid_Pool,

	// mesh_deformer_map[m] yields the controlling warp index in warps, or -1 for none.
	mesh_deformer_map: []i32,
}

// Resolves warp hierarchy once, then runs the per-mesh deformation pipeline.
evaluate_deformation_pipeline :: proc(
	ctx: ^Deformation_Pipeline_Context,
	solver: ^parameters.Parameter_Matrix_Solver,
	delta_pool: ^morph.Keyframe_Delta_Pool,
) {
	assert(ctx != nil)
	hierarchy.resolve_warp_grid_hierarchy(ctx.warps)
	evaluate_deformation_pipeline_no_resolve(ctx, solver, delta_pool)
}

// Fast path when the caller has already called hierarchy.resolve_warp_grid_hierarchy.
evaluate_deformation_pipeline_no_resolve :: proc(
	ctx: ^Deformation_Pipeline_Context,
	solver: ^parameters.Parameter_Matrix_Solver,
	delta_pool: ^morph.Keyframe_Delta_Pool,
) {
	assert(ctx != nil)

	for m_idx in 0..<len(ctx.meshes) {
		m := &ctx.meshes[m_idx]

		// Step 1: Reset to base pose
		mesh.reset_mesh_to_base(m)

		// Step 2: Accumulate linear morph deltas (optional when solver/delta_pool are nil)
		if solver != nil && delta_pool != nil {
			morph.apply_morph_deltas(m, solver, delta_pool)
		}

		// Step 3: Apply forward warp grid deformer
		if m_idx < len(ctx.mesh_deformer_map) {
			def_idx := ctx.mesh_deformer_map[m_idx]
			if def_idx >= 0 && int(def_idx) < len(ctx.warps) {
				ffd.evaluate_warp_grid_forward(m, &ctx.warps[def_idx])
			}
		}

		// Step 4: Marshal interleaved GPU output buffer
		if len(m.gpu_output) >= int(m.vertex_count) * 4 {
			mesh.marshal_gpu_output(m)
		}
	}
}