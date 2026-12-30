package test_pipeline

import "core:math"
import "core:testing"
import "../../core/ffd"
import "../../core/hierarchy"
import "../../core/mesh"
import "../../core/morph"
import "../../core/parameters"
import "../../core/pipeline"

@(private)
near :: proc(a, b: f32, eps: f32 = 1e-4) -> bool {
	return math.abs(a - b) <= eps
}

@(test)
test_4x4_pipeline_intermediate_and_repeatability :: proc(t: ^testing.T) {
	// 4x4 mesh at x = col*10, y = row*10
	m := mesh.init_mesh(16)
	defer mesh.destroy_mesh(&m)
	mesh.allocate_gpu_output_buffer(&m)

	orig_x: [16]f32
	orig_y: [16]f32
	for r in 0..<4 {
		for c in 0..<4 {
			i := r*4 + c
			m.base_x[i] = f32(c * 10)
			m.base_y[i] = f32(r * 10)
			m.texture_u[i] = f32(c) / 3.0
			m.texture_v[i] = f32(r) / 3.0
			orig_x[i] = m.base_x[i]
			orig_y[i] = m.base_y[i]
		}
	}

	// 1D morph moving column 1 (vertices 1, 5, 9, 13) by +10 X at w = 1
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
	deltas := morph.init_delta_pool(2, 16)
	defer morph.destroy_delta_pool(&deltas)
	for r in 0..<4 {
		morph.set_keyframe_delta(&deltas, 1, u32(r*4 + 1), 10.0, 0.0)
	}

	// Parent [-10, 40] -> child [0, 30].
	// Shifting parent right side (+20 X) moves child left (u=0.2) by +4 and right (u=0.8) by +16.
	warps: [2]ffd.Warp_Grid_Pool
	warps[0] = ffd.init_warp_grid_rect(2, 2, -10, -10, 40, 40, parent_warp_index = -1)
	warps[1] = ffd.init_warp_grid_rect(2, 2, 0, 0, 30, 30, parent_warp_index = 0)
	defer {
		ffd.destroy_warp_grid(&warps[0])
		ffd.destroy_warp_grid(&warps[1])
	}
	testing.expect(t, ffd.bind_child_to_parent_grid(&warps[1], &warps[0], 0))
	testing.expect(t, ffd.bind_mesh_to_grid(&warps[1], &m))

	err, bad := hierarchy.validate_warp_hierarchy(warps[:])
	testing.expect_value(t, err, hierarchy.Hierarchy_Error.None)
	testing.expect_value(t, bad, -1)

	warps[0].control_x[1] += 20.0
	warps[0].control_x[3] += 20.0

	inputs := []f32{1.0}
	parameters.solve_parameters(&solver, configs, inputs)

	// Intermediate Stage A: morph alone
	mesh.reset_mesh_to_base(&m)
	morph.apply_morph_deltas(&m, &solver, &deltas)
	for r in 0..<4 {
		for c in 0..<4 {
			i := r*4 + c
			expected_morph_x := orig_x[i] + (10.0 if c == 1 else 0.0)
			testing.expect(t, near(m.curr_x[i], expected_morph_x), "intermediate morph x")
			testing.expect(t, near(m.curr_y[i], orig_y[i]), "intermediate morph y")
		}
	}

	// Intermediate Stage B: hierarchy propagation
	hierarchy.resolve_warp_grid_hierarchy(warps[:])
	testing.expect(t, near(warps[1].control_x[0], 4.0) && near(warps[1].control_x[2], 4.0), "child left x=4")
	testing.expect(t, near(warps[1].control_x[1], 46.0) && near(warps[1].control_x[3], 46.0), "child right x=46")

	// Full pipeline: additive warp shift per col is [4, 8, 12, 16]
	// Final expected X per col: [4, 10+10+8=28, 20+12=32, 30+16=46]
	// (Note: evaluate_warp_grid_forward_post_morph would yield col 1 = 32 instead of 28.)
	meshes := []mesh.Mesh_Vertex_Pool{m}
	deformer_map := []i32{1}
	ctx := pipeline.Deformation_Pipeline_Context{
		meshes            = meshes,
		warps             = warps[:],
		mesh_deformer_map = deformer_map,
	}

	pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)

	expected_col_x := [4]f32{4.0, 28.0, 32.0, 46.0}
	first_pass_gpu: [64]f32
	copy(first_pass_gpu[:], meshes[0].gpu_output)

	for r in 0..<4 {
		for c in 0..<4 {
			i := r*4 + c
			testing.expect(t, near(meshes[0].base_x[i], orig_x[i], 0), "base_x mutated")
			testing.expect(t, near(meshes[0].base_y[i], orig_y[i], 0), "base_y mutated")
			testing.expect(t, near(meshes[0].curr_x[i], expected_col_x[c]), "final pipeline x")
			testing.expect(t, near(meshes[0].curr_y[i], orig_y[i]), "final pipeline y")
			testing.expect(t, near(meshes[0].gpu_output[i*4 + 0], expected_col_x[c]), "gpu x")
			testing.expect(t, near(meshes[0].gpu_output[i*4 + 2], meshes[0].texture_u[i]), "gpu u")
		}
	}

	// Repeatability: calling twice must produce bit-identical output (no drift/accumulation)
	pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)
	for i in 0..<64 {
		testing.expect_value(t, meshes[0].gpu_output[i], first_pass_gpu[i])
	}
}