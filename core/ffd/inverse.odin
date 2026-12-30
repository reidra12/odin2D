package ffd

INVERSE_MAX_ITERATIONS :: 16
INVERSE_EPSILON        :: f64(1e-6)
INVERSE_DET_EPSILON    :: f64(1e-12)

// Solves P(u, v) = (px, py) on a general convex quad [p00, p10, p01, p11] via 2D Newton-Raphson.
// Uses f64 internally for Jacobian precision and does not clamp (u, v) to [0, 1].
inverse_bilinear_quad :: proc(
	x00, y00, x10, y10, x01, y01, x11, y11: f32,
	px, py: f32,
) -> (u: f32, v: f32, ok: bool) {
	ax := f64(x00)
	ay := f64(y00)
	bx := f64(x10 - x00)
	by := f64(y10 - y00)
	cx := f64(x01 - x00)
	cy := f64(y01 - y00)
	dx := f64(x00 - x10 - x01 + x11)
	dy := f64(y00 - y10 - y01 + y11)

	tx := f64(px)
	ty := f64(py)
	eps_sq := INVERSE_EPSILON * INVERSE_EPSILON

	uu := 0.5
	vv := 0.5
	converged := false

	for _ in 0..<INVERSE_MAX_ITERATIONS {
		fx := ax + bx*uu + cx*vv + dx*uu*vv - tx
		fy := ay + by*uu + cy*vv + dy*uu*vv - ty
		if fx*fx + fy*fy <= eps_sq {
			converged = true
			break
		}

		j00 := bx + dx*vv
		j01 := cx + dx*uu
		j10 := by + dy*vv
		j11 := cy + dy*uu
		det := j00*j11 - j01*j10

		if det > -INVERSE_DET_EPSILON && det < INVERSE_DET_EPSILON {
			return 0, 0, false
		}

		inv_det := 1.0 / det
		du := -(fx*j11 - fy*j01) * inv_det
		dv := -(j00*fy - j10*fx) * inv_det
		uu += du
		vv += dv

		if du*du + dv*dv <= eps_sq {
			fx2 := ax + bx*uu + cx*vv + dx*uu*vv - tx
			fy2 := ay + by*uu + cy*vv + dy*uu*vv - ty
			converged = (fx2*fx2 + fy2*fy2) <= 1e-10
			break
		}
	}

	if !converged {
		fx := ax + bx*uu + cx*vv + dx*uu*vv - tx
		fy := ay + by*uu + cy*vv + dy*uu*vv - ty
		converged = (fx*fx + fy*fy) <= 1e-8
	}

	return f32(uu), f32(vv), converged
}

// Searches the grid's quad cells for an enclosing cell and returns clamped (u, v) weights.
find_binding_for_point :: proc(
	grid: ^Warp_Grid_Pool,
	px, py: f32,
	use_base: bool = true,
	tolerance: f32 = 1e-4,
) -> (Warp_Grid_Vertex_Binding, bool) {
	if grid == nil || grid.cols < 2 || grid.rows < 2 {
		return Warp_Grid_Vertex_Binding{}, false
	}

	cx := grid.control_x_base if use_base else grid.control_x
	cy := grid.control_y_base if use_base else grid.control_y

	for r in 0..<(grid.rows - 1) {
		for c in 0..<(grid.cols - 1) {
			idx := quad_control_indices(grid, c, r)
			u, v, ok := inverse_bilinear_quad(
				cx[idx[0]], cy[idx[0]],
				cx[idx[1]], cy[idx[1]],
				cx[idx[2]], cy[idx[2]],
				cx[idx[3]], cy[idx[3]],
				px, py,
			)
			if !ok {
				continue
			}
			if u >= -tolerance && u <= 1 + tolerance &&
			   v >= -tolerance && v <= 1 + tolerance {
				return Warp_Grid_Vertex_Binding{
					control_indices = idx,
					u_weight        = clamp(u, 0, 1),
					v_weight        = clamp(v, 0, 1),
				}, true
			}
		}
	}

	return Warp_Grid_Vertex_Binding{}, false
}

// Maps a point from deformed warp space back into base (undeformed) space.
inverse_warp_point :: proc(
	grid: ^Warp_Grid_Pool,
	deformed_x, deformed_y: f32,
) -> (base_x: f32, base_y: f32, ok: bool) {
	binding, found := find_binding_for_point(grid, deformed_x, deformed_y, use_base = false)
	if !found {
		return 0, 0, false
	}
	base_x, base_y = evaluate_binding(
		grid.control_x_base,
		grid.control_y_base,
		binding.control_indices,
		binding.u_weight,
		binding.v_weight,
	)
	return base_x, base_y, true
}