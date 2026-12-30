package ffd

import "../mesh"

bilerp_quad :: proc(
	x00, y00, x10, y10, x01, y01, x11, y11: f32,
	u, v: f32,
) -> (f32, f32) {
	omu := 1 - u
	omv := 1 - v
	w00 := omu * omv
	w10 := u * omv
	w01 := omu * v
	w11 := u * v

	x := x00*w00 + x10*w10 + x01*w01 + x11*w11
	y := y00*w00 + y10*w10 + y01*w01 + y11*w11
	return x, y
}

evaluate_binding :: proc(
	cx, cy: []f32,
	indices: [4]u32,
	u, v: f32,
) -> (f32, f32) {
	i00 := indices[0]
	i10 := indices[1]
	i01 := indices[2]
	i11 := indices[3]
	return bilerp_quad(
		cx[i00], cy[i00],
		cx[i10], cy[i10],
		cx[i01], cy[i01],
		cx[i11], cy[i11],
		u, v,
	)
}

// Fast zero-allocation forward warp that composes additively with prior morph deltas:
// curr += bilerp(control, u, v) - bilerp(control_base, u, v).
// Matches exact bilerp(control, u, v) when morph delta is zero.
evaluate_warp_grid_forward :: proc(m: ^mesh.Mesh_Vertex_Pool, grid: ^Warp_Grid_Pool) {
	assert(m != nil && grid != nil)
	n := int(m.vertex_count)
	assert(len(grid.vertex_bindings) == n)

	for i in 0..<n {
		b := grid.vertex_bindings[i]
		bx, by := evaluate_binding(grid.control_x_base, grid.control_y_base, b.control_indices, b.u_weight, b.v_weight)
		wx, wy := evaluate_binding(grid.control_x, grid.control_y, b.control_indices, b.u_weight, b.v_weight)
		m.curr_x[i] += wx - bx
		m.curr_y[i] += wy - by
	}
}

// Replaces curr_x/curr_y directly with the bilinearly warped positions (ignores prior morph deltas).
evaluate_warp_grid_forward_absolute :: proc(m: ^mesh.Mesh_Vertex_Pool, grid: ^Warp_Grid_Pool) {
	assert(m != nil && grid != nil)
	n := int(m.vertex_count)
	assert(len(grid.vertex_bindings) == n)

	for i in 0..<n {
		b := grid.vertex_bindings[i]
		m.curr_x[i], m.curr_y[i] = evaluate_binding(
			grid.control_x,
			grid.control_y,
			b.control_indices,
			b.u_weight,
			b.v_weight,
		)
	}
}

// Re-binds each post-morph vertex inside the base grid before warping so nonlinear
// grid rotations/scales deform morph deltas properly. Falls back to additive displacement
// when a morphed vertex moves outside the base grid.
evaluate_warp_grid_forward_post_morph :: proc(m: ^mesh.Mesh_Vertex_Pool, grid: ^Warp_Grid_Pool) {
	assert(m != nil && grid != nil)
	n := int(m.vertex_count)

	for i in 0..<n {
		binding, ok := find_binding_for_point(grid, m.curr_x[i], m.curr_y[i], use_base = true)
		if ok {
			m.curr_x[i], m.curr_y[i] = evaluate_binding(
				grid.control_x,
				grid.control_y,
				binding.control_indices,
				binding.u_weight,
				binding.v_weight,
			)
		} else if len(grid.vertex_bindings) == n {
			b := grid.vertex_bindings[i]
			bx, by := evaluate_binding(grid.control_x_base, grid.control_y_base, b.control_indices, b.u_weight, b.v_weight)
			wx, wy := evaluate_binding(grid.control_x, grid.control_y, b.control_indices, b.u_weight, b.v_weight)
			m.curr_x[i] += wx - bx
			m.curr_y[i] += wy - by
		}
	}
}