package main

import "core:fmt"
import "../../core/mesh"
import "../../core/morph"
import "../../core/parameters"
import "../../core/ffd"
import "../../core/hierarchy"
import "../../core/pipeline"

main :: proc() {
	// 1. Quad mesh
	quad := mesh.init_mesh(4)
	defer mesh.destroy_mesh(&quad)
	mesh.allocate_gpu_output_buffer(&quad)

	quad.base_x[0], quad.base_y[0], quad.texture_u[0], quad.texture_v[0] = -10, -10, 0, 0
	quad.base_x[1], quad.base_y[1], quad.texture_u[1], quad.texture_v[1] =  10, -10, 1, 0
	quad.base_x[2], quad.base_y[2], quad.texture_u[2], quad.texture_v[2] = -10,  10, 0, 1
	quad.base_x[3], quad.base_y[3], quad.texture_u[3], quad.texture_v[3] =  10,  10, 1, 1

	// 2. 1D stretch morph parameter: [0.0, 1.0]
	coords := []f32{0.0, 1.0}
	solver := parameters.init_solver(1, 2, coords)
	defer parameters.destroy_solver(&solver)
	configs := []parameters.Parameter_Config{
		{
			min_value                = 0.0,
			max_value                = 1.0,
			keyframe_count           = 2,
			global_weight_offset     = 0,
			coordinate_values_offset = 0,
			input_values_offset      = 0,
			parameter_dim            = 1,
		},
	}

	deltas := morph.init_delta_pool(2, 4)
	defer morph.destroy_delta_pool(&deltas)
	morph.set_keyframe_delta(&deltas, 1, 0, -2, -1)
	morph.set_keyframe_delta(&deltas, 1, 1,  2, -1)
	morph.set_keyframe_delta(&deltas, 1, 2, -2,  1)
	morph.set_keyframe_delta(&deltas, 1, 3,  2,  1)

	// 3. Two-layer warp hierarchy: root -> child -> quad
	warps: [2]ffd.Warp_Grid_Pool
	warps[0] = ffd.init_warp_grid_rect(2, 2, -20, -20, 20, 20, parent_warp_index = -1)
	warps[1] = ffd.init_warp_grid_rect(2, 2, -15, -15, 15, 15, parent_warp_index = 0)
	defer {
		ffd.destroy_warp_grid(&warps[0])
		ffd.destroy_warp_grid(&warps[1])
	}

	assert(ffd.bind_child_to_parent_grid(&warps[1], &warps[0], 0))
	assert(ffd.bind_mesh_to_grid(&warps[1], &quad))

	err, bad_idx := hierarchy.validate_warp_hierarchy(warps[:])
	if err != .None {
		fmt.eprintf("hierarchy error %v at warp %d\n", err, bad_idx)
		return
	}

	meshes := []mesh.Mesh_Vertex_Pool{quad}
	deformer_map := []i32{1}
	ctx := pipeline.Deformation_Pipeline_Context{
		meshes            = meshes,
		warps             = warps[:],
		mesh_deformer_map = deformer_map,
	}

	// 4. Evaluate frames with morph + root translation
	steps := []f32{0.0, 0.5, 1.0}
	for t in steps {
		ffd.reset_warp_grid_controls(&warps[0])
		shift_x := t * 20.0
		for i in 0..<len(warps[0].control_x) {
			warps[0].control_x[i] += shift_x
		}

		inputs := []f32{t}
		parameters.solve_parameters(&solver, configs, inputs)
		pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)

		fmt.printf("t = %.1f (root shift_x = %.1f)\n", t, shift_x)
		out := meshes[0].gpu_output
		for v in 0..<4 {
			b := v * 4
			fmt.printf("  v%d: pos=(%.2f, %.2f) uv=(%.2f, %.2f)\n", v, out[b+0], out[b+1], out[b+2], out[b+3])
		}
	}
}