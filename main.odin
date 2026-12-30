package main

import "core:fmt"
import "core/mesh"
import "core/morph"
import "core/parameters"
import "core/ffd"
import "core/hierarchy"
import "core/pipeline"

main :: proc() {
	m := mesh.init_mesh(3)
	defer mesh.destroy_mesh(&m)
	mesh.allocate_gpu_output_buffer(&m)

	m.base_x[0], m.base_y[0] = -4, -4
	m.base_x[1], m.base_y[1] =  4, -4
	m.base_x[2], m.base_y[2] =  0,  4

	if err, idx := mesh.validate_mesh(&m); err != .None {
		fmt.eprintf("mesh validation failed: %v at vertex %d\n", err, idx)
		return
	}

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

	deltas := morph.init_delta_pool(2, 3)
	defer morph.destroy_delta_pool(&deltas)
	morph.set_keyframe_delta(&deltas, 1, 2, 0, 2)

	warps: [1]ffd.Warp_Grid_Pool
	warps[0] = ffd.init_warp_grid_rect(2, 2, -10, -10, 10, 10)
	defer ffd.destroy_warp_grid(&warps[0])
	assert(ffd.bind_mesh_to_grid(&warps[0], &m))

	if err, idx := hierarchy.validate_warp_hierarchy(warps[:]); err != .None {
		fmt.eprintf("hierarchy validation failed: %v at warp %d\n", err, idx)
		return
	}

	inputs := []f32{0.5}
	parameters.solve_parameters(&solver, configs, inputs)

	meshes := []mesh.Mesh_Vertex_Pool{m}
	deformer_map := []i32{0}
	ctx := pipeline.Deformation_Pipeline_Context{
		meshes            = meshes,
		warps             = warps[:],
		mesh_deformer_map = deformer_map,
	}

	pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)
	fmt.printf("mesh2d ready: %d vertices evaluated, v2 = (%.2f, %.2f)\n",
		m.vertex_count, meshes[0].gpu_output[8], meshes[0].gpu_output[9])
}