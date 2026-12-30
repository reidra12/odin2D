package parameters

import "core:mem"

Parameter_Config :: struct {
	min_value:                  f32,
	max_value:                  f32,

	// For 1D: keyframe count along the axis. For 2D: X-axis count.
	keyframe_count:             u32,
	secondary_keyframe_count:   u32, // Y-axis count for 2D parameters

	global_weight_offset:       u32,
	coordinate_values_offset:   u32,
	coordinate_values_offset_y: u32,
	input_values_offset:        u32,

	// 1 = 1D parameter, 2 = 2D parameter
	parameter_dim:              u8,
}

Parameter_Matrix_Solver :: struct {
	total_parameters:            u32,
	total_keyframes:             u32,
	global_keyframe_coordinates: []f32,
	global_keyframe_weights:     []f32,

	is_edit_mode:                bool,
	active_edit_keyframe:        i32,
}

init_solver :: proc(
	total_parameters: u32,
	total_keyframes: u32,
	coordinates: []f32,
	allocator := context.allocator,
) -> Parameter_Matrix_Solver {
	coords_copy := make([]f32, len(coordinates), allocator)
	copy(coords_copy, coordinates)

	return Parameter_Matrix_Solver{
		total_parameters            = total_parameters,
		total_keyframes             = total_keyframes,
		global_keyframe_coordinates = coords_copy,
		global_keyframe_weights     = make([]f32, int(total_keyframes), allocator),
		active_edit_keyframe        = -1,
	}
}

destroy_solver :: proc(solver: ^Parameter_Matrix_Solver, allocator := context.allocator) {
	if solver == nil {
		return
	}
	delete(solver.global_keyframe_coordinates, allocator)
	delete(solver.global_keyframe_weights, allocator)
	solver^ = {}
}

@(private)
find_bucket_index :: proc(coords: []f32, value: f32) -> u32 {
	index := u32(0)
	for i := u32(1); i < u32(len(coords)); i += 1 {
		if value >= coords[i] {
			index = i
		} else {
			break
		}
	}
	return index
}

@(private)
interpolate_weight :: proc(value, left_value, right_value: f32) -> f32 {
	span := right_value - left_value
	if span <= 0 {
		return 0
	}
	return clamp((value - left_value) / span, 0, 1)
}

// Evaluates all 1D and 2D parameter configs into solver.global_keyframe_weights.
// Zero-allocation per frame.
solve_parameters :: proc(
	solver: ^Parameter_Matrix_Solver,
	configs: []Parameter_Config,
	input_values: []f32,
) {
	assert(solver != nil)

	// Step 1: Clear all weights.
	for i in 0..<len(solver.global_keyframe_weights) {
		solver.global_keyframe_weights[i] = 0
	}

	// Step 2: Evaluate each parameter config.
	for cfg in configs {
		w_off := cfg.global_weight_offset
		x_off := cfg.coordinate_values_offset
		in_off := cfg.input_values_offset

		x_in := clamp(input_values[in_off], cfg.min_value, cfg.max_value)

		if cfg.parameter_dim == 2 {
			// Note: shares [min_value, max_value] with X to match original ParameterConfig layout.
			y_in := clamp(input_values[in_off + 1], cfg.min_value, cfg.max_value)
			x_count := cfg.keyframe_count
			y_count := cfg.secondary_keyframe_count
			if x_count == 0 || y_count == 0 {
				continue
			}

			y_off := cfg.coordinate_values_offset_y
			x_coords := solver.global_keyframe_coordinates[x_off : x_off + x_count]
			y_coords := solver.global_keyframe_coordinates[y_off : y_off + y_count]

			x_left := find_bucket_index(x_coords, x_in)
			x_right := x_left + 1 if x_left + 1 < x_count else x_left
			y_left := find_bucket_index(y_coords, y_in)
			y_right := y_left + 1 if y_left + 1 < y_count else y_left

			tx := interpolate_weight(x_in, x_coords[x_left], x_coords[x_right])
			ty := interpolate_weight(y_in, y_coords[y_left], y_coords[y_right])

			// Row-major 2D addressing with += handles boundary clamping and 1xN/Nx1 grids cleanly.
			solver.global_keyframe_weights[w_off + y_left  * x_count + x_left]  += (1 - tx) * (1 - ty)
			solver.global_keyframe_weights[w_off + y_left  * x_count + x_right] += tx       * (1 - ty)
			solver.global_keyframe_weights[w_off + y_right * x_count + x_left]  += (1 - tx) * ty
			solver.global_keyframe_weights[w_off + y_right * x_count + x_right] += tx       * ty
		} else {
			count := cfg.keyframe_count
			if count == 0 {
				continue
			}
			if count == 1 {
				solver.global_keyframe_weights[w_off] = 1
				continue
			}

			x_coords := solver.global_keyframe_coordinates[x_off : x_off + count]
			left_idx := find_bucket_index(x_coords, x_in)
			right_idx := left_idx + 1 if left_idx + 1 < count else left_idx

			if right_idx == left_idx {
				solver.global_keyframe_weights[w_off + left_idx] = 1
				continue
			}

			t := interpolate_weight(x_in, x_coords[left_idx], x_coords[right_idx])
			solver.global_keyframe_weights[w_off + left_idx] = 1 - t
			solver.global_keyframe_weights[w_off + right_idx] = t
		}
	}
}