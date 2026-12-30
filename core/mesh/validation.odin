package mesh

Mesh_Validation_Error :: enum {
	None,
	Nil_Mesh,
	Zero_Vertex_Count,
	Mismatched_Buffer_Lengths,
	Invalid_GPU_Output_Length,
	Non_Finite_Base_Position,
	Non_Finite_UV,
	Non_Finite_Current_Position,
}

@(private)
is_finite_f32 :: proc(v: f32) -> bool {
	return v >= -max(f32) && v <= max(f32)
}

// Validates pool integrity and finiteness. Returns (.None, -1) when valid,
// or the error kind and offending vertex index (-1 for structural errors).
validate_mesh :: proc(m: ^Mesh_Vertex_Pool) -> (Mesh_Validation_Error, int) {
	if m == nil {
		return .Nil_Mesh, -1
	}
	if m.vertex_count == 0 {
		return .Zero_Vertex_Count, -1
	}

	n := int(m.vertex_count)
	if len(m.base_x) != n || len(m.base_y) != n ||
	   len(m.texture_u) != n || len(m.texture_v) != n ||
	   len(m.curr_x) != n || len(m.curr_y) != n {
		return .Mismatched_Buffer_Lengths, -1
	}

	if len(m.gpu_output) != 0 && len(m.gpu_output) < n * 4 {
		return .Invalid_GPU_Output_Length, -1
	}

	for i in 0..<n {
		if !is_finite_f32(m.base_x[i]) || !is_finite_f32(m.base_y[i]) {
			return .Non_Finite_Base_Position, i
		}
		if !is_finite_f32(m.texture_u[i]) || !is_finite_f32(m.texture_v[i]) {
			return .Non_Finite_UV, i
		}
		if !is_finite_f32(m.curr_x[i]) || !is_finite_f32(m.curr_y[i]) {
			return .Non_Finite_Current_Position, i
		}
	}

	return .None, -1
}