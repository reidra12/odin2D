package tests

import "core:math"
import "core:testing"
import "../core/mesh"
import "../core/morph"
import "../core/parameters"
import "../core/ffd"
import "../core/hierarchy"
import "../core/pipeline"

@(test)
test_hierarchy_chain_propagation :: proc(t: ^testing.T) {
	warps: [3]ffd.Warp_Grid_Pool
	warps[0] = ffd.init_warp_grid_rect(2, 2, -20, -20, 20, 20, parent_warp_index = -1)
	warps[1] = ffd.init_warp_grid_rect(2, 2, -15, -15, 15, 15, parent_warp_index = 0)
	warps[2] = ffd.init_warp_grid_rect(2, 2, -10, -10, 10, 10, parent_warp_index = 1)
	defer {
		for i in 0..<3 {
			ffd.destroy_warp_grid(&warps[i])
		}
	}

	testing.expect(t, ffd.bind_child_to_parent_grid(&warps[1], &warps[0], 0), "child binds to root")
	testing.expect(t, ffd.bind_child_to_parent_grid(&warps[2], &warps[1], 1), "grandchild binds to child")

	err, bad_idx := hierarchy.validate_warp_hierarchy(warps[:])
	testing.expect_value(t, err, hierarchy.Hierarchy_Error.None)
	testing.expect_value(t, bad_idx, -1)

	for i in 0..<len(warps[0].control_x) {
		warps[0].control_x[i] += 10
	}

	hierarchy.resolve_warp_grid_hierarchy(warps[:])

	for i in 0..<len(warps[2].control_x) {
		expected_x := warps[2].control_x_base[i] + 10
		testing.expect(t, math.abs(warps[2].control_x[i] - expected_x) < 1e-4, "grandchild propagates root X shift")
	}
}

@(test)
test_hierarchy_validation_rules :: proc(t: ^testing.T) {
	// 5 layers violates MAX_HIERARCHY_DEPTH == 4
	deep: [5]ffd.Warp_Grid_Pool
	deep[0].parent_warp_index = -1
	deep[1].parent_warp_index = 0
	deep[2].parent_warp_index = 1
	deep[3].parent_warp_index = 2
	deep[4].parent_warp_index = 3
	err, idx := hierarchy.validate_warp_hierarchy(deep[:])
	testing.expect_value(t, err, hierarchy.Hierarchy_Error.Max_Depth_Exceeded)
	testing.expect_value(t, idx, 4)

	// 2-node cycle
	cyclic: [2]ffd.Warp_Grid_Pool
	cyclic[0].parent_warp_index = 1
	cyclic[1].parent_warp_index = 0
	err, idx = hierarchy.validate_warp_hierarchy(cyclic[:])
	testing.expect_value(t, err, hierarchy.Hierarchy_Error.Cycle_Detected)
	testing.expect_value(t, idx, 0)

	// Unsorted parent (child before parent)
	unsorted: [2]ffd.Warp_Grid_Pool
	unsorted[0].parent_warp_index = 1
	unsorted[1].parent_warp_index = -1
	err, idx = hierarchy.validate_warp_hierarchy(unsorted[:])
	testing.expect_value(t, err, hierarchy.Hierarchy_Error.Unsorted_Parent)
	testing.expect_value(t, idx, 0)

	missing_bindings: [2]ffd.Warp_Grid_Pool
	missing_bindings[0].parent_warp_index = -1
	missing_bindings[1].parent_warp_index = 0
	err, idx = hierarchy.validate_warp_hierarchy(missing_bindings[:])
	testing.expect_value(t, err, hierarchy.Hierarchy_Error.Missing_Control_Bindings)
	testing.expect_value(t, idx, 1)
}

@(test)
test_pipeline_morph_plus_warp_composition :: proc(t: ^testing.T) {
	m := mesh.init_mesh(2)
	defer mesh.destroy_mesh(&m)
	mesh.allocate_gpu_output_buffer(&m)
	m.base_x[0], m.base_y[0] = -5, 0
	m.base_x[1], m.base_y[1] = 5, 0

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

	deltas := morph.init_delta_pool(2, 2)
	defer morph.destroy_delta_pool(&deltas)
	morph.set_keyframe_delta(&deltas, 1, 0, 2.0, 0.0)
	morph.set_keyframe_delta(&deltas, 1, 1, 2.0, 0.0)

	warps: [2]ffd.Warp_Grid_Pool
	warps[0] = ffd.init_warp_grid_rect(2, 2, -20, -20, 20, 20, parent_warp_index = -1)
	warps[1] = ffd.init_warp_grid_rect(2, 2, -10, -10, 10, 10, parent_warp_index = 0)
	defer {
		ffd.destroy_warp_grid(&warps[0])
		ffd.destroy_warp_grid(&warps[1])
	}
	ffd.bind_child_to_parent_grid(&warps[1], &warps[0], 0)
	ffd.bind_mesh_to_grid(&warps[1], &m)

	for i in 0..<len(warps[0].control_x) {
		warps[0].control_x[i] += 10.0
	}

	inputs := []f32{1.0}
	parameters.solve_parameters(&solver, configs, inputs)

	meshes := []mesh.Mesh_Vertex_Pool{m}
	deformer_map := []i32{1}
	ctx := pipeline.Deformation_Pipeline_Context{
		meshes            = meshes,
		warps             = warps[:],
		mesh_deformer_map = deformer_map,
	}

	pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)

	// base (-5, 5) + morph (+2) + warp (+10) = (7, 17)
	testing.expect(t, math.abs(meshes[0].curr_x[0] - 7.0) < 1e-4, "v0 morph+warp")
	testing.expect(t, math.abs(meshes[0].curr_x[1] - 17.0) < 1e-4, "v1 morph+warp")
	testing.expect(t, math.abs(meshes[0].gpu_output[0] - 7.0) < 1e-4, "gpu_output v0")
	testing.expect(t, math.abs(meshes[0].gpu_output[4] - 17.0) < 1e-4, "gpu_output v1")
}