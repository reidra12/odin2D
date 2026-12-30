package test_ffd

import "core:math"
import "core:testing"
import "../../core/ffd"
import "../../core/mesh"

@(test)
test_inverse_forward_roundtrip_and_corners :: proc(t: ^testing.T) {
	// General skewed convex quad
	x00, y00 := f32(0), f32(0)
	x10, y10 := f32(12), f32(1)
	x01, y01 := f32(-1), f32(10)
	x11, y11 := f32(11), f32(13)

	coords := []f32{0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999}
	for v in coords {
		for u in coords {
			px, py := ffd.bilerp_quad(x00, y00, x10, y10, x01, y01, x11, y11, u, v)
			gu, gv, ok := ffd.inverse_bilinear_quad(x00, y00, x10, y10, x01, y01, x11, y11, px, py)
			testing.expect(t, ok, "solver failed to converge on convex quad")

			rx, ry := ffd.bilerp_quad(x00, y00, x10, y10, x01, y01, x11, y11, gu, gv)
			err := math.hypot(rx - px, ry - py)
			testing.expect(t, err < 1e-4, "position roundtrip error exceeded tolerance")
			testing.expect(t, near(gu, u, 1e-4) && near(gv, v, 1e-4), "uv roundtrip mismatch")
		}
	}
}

@(test)
test_inverse_cell_boundaries :: proc(t: ^testing.T) {
	grid := ffd.init_warp_grid_rect(3, 3, 0, 0, 20, 20)
	defer ffd.destroy_warp_grid(&grid)

	boundary_pts := [][2]f32{
		{0, 0}, {20, 0}, {0, 20}, {20, 20}, // outer corners
		{10, 0}, {10, 10}, {10, 20},        // shared vertical edge
		{0, 10}, {20, 10},                  // shared horizontal edge
	}

	for p in boundary_pts {
		b, ok := ffd.find_binding_for_point(&grid, p[0], p[1], use_base = true)
		testing.expect(t, ok, "boundary point should bind cleanly")
		rx, ry := ffd.evaluate_binding(grid.control_x_base, grid.control_y_base, b.control_indices, b.u_weight, b.v_weight)
		testing.expect(t, math.hypot(rx - p[0], ry - p[1]) < 1e-4, "boundary reconstruction error")
	}
}

@(test)
test_inverse_degenerate_and_nearly_singular :: proc(t: ^testing.T) {
	// Collapsed to a single point
	_, _, ok := ffd.inverse_bilinear_quad(5, 5, 5, 5, 5, 5, 5, 5, 5, 5)
	testing.expect(t, !ok, "point-degenerate quad must fail safely")

	// Collinear segment
	_, _, ok = ffd.inverse_bilinear_quad(0, 0, 5, 0, 10, 0, 15, 0, 5, 0)
	testing.expect(t, !ok, "collinear quad must fail safely")

	// Extremely thin strip below INVERSE_DET_EPSILON (det ~ 1e-13)
	_, _, ok = ffd.inverse_bilinear_quad(0, 0, 10, 0, 0, 1e-14, 10, 1e-14, 5, 0)
	testing.expect(t, !ok, "near-zero-det quad must fail safely")

	// Thin but invertible quad (det = 1e-3)
	gu, gv, thin_ok := ffd.inverse_bilinear_quad(0, 0, 10, 0, 0, 1e-4, 10, 1e-4, 2.5, 0.5e-4)
	testing.expect(t, thin_ok, "thin valid quad should converge")
	testing.expect(t, near(gu, 0.25, 1e-3) && near(gv, 0.5, 1e-3), "thin valid quad uv")

	// Collapsed top edge (triangle) queried at degenerate apex: must not return NaN/Inf
	tu, tv, tri_ok := ffd.inverse_bilinear_quad(0, 0, 10, 0, 5, 10, 5, 10, 5, 10)
	if tri_ok {
		testing.expect(t, !math.is_nan(tu) && !math.is_nan(tv), "triangle apex must not yield NaN")
	}
}

@(test)
test_inverse_points_outside_grid :: proc(t: ^testing.T) {
	grid := ffd.init_warp_grid_rect(3, 3, 0, 0, 20, 20)
	defer ffd.destroy_warp_grid(&grid)

	outside := [][2]f32{{-5, 5}, {25, 5}, {5, -5}, {5, 25}, {-0.5, -0.5}}
	for p in outside {
		_, ok := ffd.find_binding_for_point(&grid, p[0], p[1], use_base = true)
		testing.expect(t, !ok, "outside point must not bind")
		_, _, inv_ok := ffd.inverse_warp_point(&grid, p[0], p[1])
		testing.expect(t, !inv_ok, "inverse_warp_point must reject outside point")
	}
}

@(test)
test_inverse_warped_grid_roundtrip :: proc(t: ^testing.T) {
	grid := ffd.init_warp_grid_rect(3, 3, 0, 0, 20, 20)
	defer ffd.destroy_warp_grid(&grid)

	// Mild non-uniform bulge on right side
	grid.control_x[2] += 4
	grid.control_x[5] += 8
	grid.control_y[5] += 2
	grid.control_x[8] += 4

	m := mesh.init_mesh(3)
	defer mesh.destroy_mesh(&m)
	m.base_x[0], m.base_y[0] = 3.5, 4.0
	m.base_x[1], m.base_y[1] = 14.0, 9.0
	m.base_x[2], m.base_y[2] = 17.5, 16.0

	testing.expect(t, ffd.bind_mesh_to_grid(&grid, &m))
	mesh.reset_mesh_to_base(&m)
	ffd.evaluate_warp_grid_forward(&m, &grid)

	for i in 0..<3 {
		bx, by, ok := ffd.inverse_warp_point(&grid, m.curr_x[i], m.curr_y[i])
		testing.expect(t, ok, "deformed point should invert")
		testing.expect(t, math.hypot(bx - m.base_x[i], by - m.base_y[i]) < 1e-3, "base recovery error")
	}
}