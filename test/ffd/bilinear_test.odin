package test_ffd

import "core:math"
import "core:testing"
import "../../core/ffd"
import "../../core/mesh"

@(private)
near :: proc(a, b: f32, eps: f32 = 1e-4) -> bool {
	return math.abs(a - b) <= eps
}

@(test)
test_bilerp_quad_cardinal_and_weighted :: proc(t: ^testing.T) {
	// P00=(0,0), P10=(10,0), P01=(0,10), P11=(10,10)
	cases := [][4]f32{
		// u, v, expected_x, expected_y
		{0.00, 0.00, 0.0, 0.0},
		{1.00, 0.00, 10.0, 0.0},
		{0.00, 1.00, 0.0, 10.0},
		{1.00, 1.00, 10.0, 10.0},
		{0.50, 0.50, 5.0, 5.0},
		{0.25, 0.75, 2.5, 7.5},
	}

	for c in cases {
		x, y := ffd.bilerp_quad(0, 0, 10, 0, 0, 10, 10, 10, c[0], c[1])
		testing.expect(t, near(x, c[2]) && near(y, c[3]), "unexpected bilinear result")
	}
}

@(test)
test_undeformed_grid_is_identity :: proc(t: ^testing.T) {
	grid := ffd.init_warp_grid_rect(3, 3, 0, 0, 20, 20)
	defer ffd.destroy_warp_grid(&grid)

	m := mesh.init_mesh(9)
	defer mesh.destroy_mesh(&m)

	pts := [9][2]f32{
		{0, 0}, {10, 0}, {20, 0},
		{0, 10}, {5, 12.5}, {20, 10},
		{0, 20}, {15, 7.5}, {20, 20},
	}
	for p, i in pts {
		m.base_x[i] = p[0]
		m.base_y[i] = p[1]
	}

	testing.expect(t, ffd.bind_mesh_to_grid(&grid, &m), "all points should bind")

	mesh.reset_mesh_to_base(&m)
	ffd.evaluate_warp_grid_forward(&m, &grid)
	for i in 0..<9 {
		testing.expect(t, near(m.curr_x[i], m.base_x[i], 1e-5), "additive identity x")
		testing.expect(t, near(m.curr_y[i], m.base_y[i], 1e-5), "additive identity y")
	}

	mesh.reset_mesh_to_base(&m)
	ffd.evaluate_warp_grid_forward_absolute(&m, &grid)
	for i in 0..<9 {
		testing.expect(t, near(m.curr_x[i], m.base_x[i], 1e-5), "absolute identity x")
		testing.expect(t, near(m.curr_y[i], m.base_y[i], 1e-5), "absolute identity y")
	}
}