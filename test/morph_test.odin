package tests

import "core:math"
import "core:testing"
import "../core/mesh"
import "../core/morph"
import "../core/parameters"

@(private)
approx_eq :: proc(a, b: f32, eps: f32 = 1e-4) -> bool {
	return math.abs(a - b) <= eps
}

@(test)
test_1d_parameter_interpolation :: proc(t: ^testing.T) {
	coords := []f32{-1.0, 0.0, 1.0}
	solver := parameters.init_solver(1, 3, coords)
	defer parameters.destroy_solver(&solver)

	configs := []parameters.Parameter_Config{
		{
			min_value                = -1.0,
			max_value                = 1.0,
			keyframe_count           = 3,
			global_weight_offset     = 0,
			coordinate_values_offset = 0,
			input_values_offset      = 0,
			parameter_dim            = 1,
		},
	}

	inputs := []f32{0.5}
	parameters.solve_parameters(&solver, configs, inputs)
	testing.expect(t, approx_eq(solver.global_keyframe_weights[0], 0.0), "w[0] should be 0")
	testing.expect(t, approx_eq(solver.global_keyframe_weights[1], 0.5), "w[1] should be 0.5")
	testing.expect(t, approx_eq(solver.global_keyframe_weights[2], 0.5), "w[2] should be 0.5")

	// Clamping above max_value
	inputs[0] = 5.0
	parameters.solve_parameters(&solver, configs, inputs)
	testing.expect(t, approx_eq(solver.global_keyframe_weights[0], 0.0), "clamped w[0]")
	testing.expect(t, approx_eq(solver.global_keyframe_weights[1], 0.0), "clamped w[1]")
	testing.expect(t, approx_eq(solver.global_keyframe_weights[2], 1.0), "clamped w[2]")
}

@(test)
test_2d_parameter_3x3_weights :: proc(t: ^testing.T) {
	// X: [-1, 0, 1] at offset 0, Y: [-1, 0, 1] at offset 3
	coords := []f32{-1.0, 0.0, 1.0, -1.0, 0.0, 1.0}
	solver := parameters.init_solver(1, 9, coords)
	defer parameters.destroy_solver(&solver)

	configs := []parameters.Parameter_Config{
		{
			min_value                  = -1.0,
			max_value                  = 1.0,
			keyframe_count             = 3,
			secondary_keyframe_count   = 3,
			global_weight_offset       = 0,
			coordinate_values_offset   = 0,
			coordinate_values_offset_y = 3,
			input_values_offset        = 0,
			parameter_dim              = 2,
		},
	}

	// x = 0.5 (halfway between col 1 and col 2), y = 1.0 (row 2 boundary)
	// Row-major indices: row 2 * 3 + col 1 = 7, row 2 * 3 + col 2 = 8
	inputs := []f32{0.5, 1.0}
	parameters.solve_parameters(&solver, configs, inputs)

	for i in 0..<7 {
		testing.expect(t, approx_eq(solver.global_keyframe_weights[i], 0.0), "inactive 2D slot should be 0")
	}
	testing.expect(t, approx_eq(solver.global_keyframe_weights[7], 0.5), "w[7] should be 0.5")
	testing.expect(t, approx_eq(solver.global_keyframe_weights[8], 0.5), "w[8] should be 0.5")
}

@(test)
test_morph_delta_accumulation_and_editor_update :: proc(t: ^testing.T) {
	// 5 vertices exercises both the 4-wide unrolled loop and the scalar tail.
	m := mesh.init_mesh(5)
	defer mesh.destroy_mesh(&m)
	mesh.allocate_gpu_output_buffer(&m)

	for i in 0..<5 {
		m.base_x[i] = f32(i)
		m.base_y[i] = f32(i * 2)
		m.texture_u[i] = f32(i) * 0.25
		m.texture_v[i] = 0.5
	}

	coords := []f32{0.0, 1.0}
	solver := parameters.init_solver(1, 2, coords)
	defer parameters.destroy_solver(&solver)
	solver.global_keyframe_weights[0] = 0.5
	solver.global_keyframe_weights[1] = 0.5

	deltas := morph.init_delta_pool(2, 5)
	defer morph.destroy_delta_pool(&deltas)

	for v in u32(0)..<5 {
		morph.set_keyframe_delta(&deltas, 0, v, 2.0, -4.0)
		morph.set_keyframe_delta(&deltas, 1, v, 6.0, 2.0)
	}

	mesh.reset_mesh_to_base(&m)
	morph.apply_morph_deltas(&m, &solver, &deltas)
	mesh.marshal_gpu_output(&m)

	// Expected delta: 0.5*(2, -4) + 0.5*(6, 2) = (4, -1)
	for i in 0..<5 {
		testing.expect(t, approx_eq(m.curr_x[i], f32(i) + 4.0), "morphed curr_x")
		testing.expect(t, approx_eq(m.curr_y[i], f32(i*2) - 1.0), "morphed curr_y")
		testing.expect(t, approx_eq(m.gpu_output[i*4 + 0], m.curr_x[i]), "gpu_output x")
		testing.expect(t, approx_eq(m.gpu_output[i*4 + 2], m.texture_u[i]), "gpu_output u")
	}

	// Editor inverse delta write-back on keyframe 1 (weight = 0.5)
	morph.update_keyframe_delta_from_editor(&deltas, &m, &solver, 1, 4, 14.0, 18.0)
	idx := 1*5 + 4
	testing.expect(t, approx_eq(deltas.delta_x[idx], (14.0 - 4.0) / 0.5), "editor delta_x")
	testing.expect(t, approx_eq(deltas.delta_y[idx], (18.0 - 8.0) / 0.5), "editor delta_y")
}

@(test)
test_mesh_validation :: proc(t: ^testing.T) {
	m := mesh.init_mesh(2)
	defer mesh.destroy_mesh(&m)

	err, idx := mesh.validate_mesh(&m)
	testing.expect_value(t, err, mesh.Mesh_Validation_Error.None)
	testing.expect_value(t, idx, -1)

	m.base_x[1] = transmute(f32)u32(0x7fc0_0000) // quiet NaN
	err, idx = mesh.validate_mesh(&m)
	testing.expect_value(t, err, mesh.Mesh_Validation_Error.Non_Finite_Base_Position)
	testing.expect_value(t, idx, 1)
}