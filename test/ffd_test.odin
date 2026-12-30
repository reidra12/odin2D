package tests

import "core:math"
import "core:testing"
import "../core/mesh"
import "../core/ffd"

@(test)
test_bilinear_corners_and_center :: proc(t: ^testing.T) {
	x, y := ffd.bilerp_quad(0, 0, 10, 0, 0, 20, 10, 20, 0, 0)
	testing.expect(t, math.abs(x - 0) < 1e-4 && math.abs(y - 0) < 1e-4, "p00")

	x, y = ffd.bilerp_quad(0, 0, 10, 0, 0, 20, 10, 20, 1, 0)
	testing.expect(t, math.abs(x - 10) < 1e-4 && math.abs(y - 0) < 1e-4, "p10")

	x, y = ffd.bilerp_quad(0, 0, 10, 0, 0, 20, 10, 20, 0, 1)
	testing.expect(t, math.abs(x - 0) < 1e-4 && math.abs(y - 20) < 1e-4, "p01")

	x, y = ffd.bilerp_quad(0, 0, 10, 0, 0, 20, 10, 20, 0.5, 0.5)
	testing.expect(t, math.abs(x - 5) < 1e-4 && math.abs(y - 10) < 1e-4, "center")
}

@(test)
test_inverse_bilinear_warped_quad :: proc(t: ^testing.T) {
	// Trapezoid
	x00, y00 := f32(0.0), f32(0.0)
	x10, y10 := f32(2.0), f32(0.0)
	x01, y01 := f32(0.5), f32(1.0)
	x11, y11 := f32(1.5), f32(1.0)

	target_u := f32(0.2)
	target_v := f32(0.8)
	px, py := ffd.bilerp_quad(x00, y00, x10, y10, x01, y01, x11, y11, target_u, target_v)

	got_u, got_v, ok := ffd.inverse_bilinear_quad(x00, y00, x10, y10, x01, y01, x11, y11, px, py)
	testing.expect(t, ok, "inverse bilinear should converge")
	testing.expect(t, math.abs(got_u - target_u) < 1e-4, "recovered u")
	testing.expect(t, math.abs(got_v - target_v) < 1e-4, "recovered v")
}

@(test)
test_warp_grid_forward_and_inverse_point :: proc(t: ^testing.T) {
	grid := ffd.init_warp_grid_rect(3, 3, -10, -10, 10, 10)
	defer ffd.destroy_warp_grid(&grid)

	m := mesh.init_mesh(2)
	defer mesh.destroy_mesh(&m)
	m.base_x[0], m.base_y[0] = -5, 5
	m.base_x[1], m.base_y[1] = 2.5, -2.5

	bound := ffd.bind_mesh_to_grid(&grid, &m)
	testing.expect(t, bound, "all vertices should bind")

	// Shift entire grid by (+4, -3)
	for i in 0..<len(grid.control_x) {
		grid.control_x[i] += 4
		grid.control_y[i] -= 3
	}

	mesh.reset_mesh_to_base(&m)
	ffd.evaluate_warp_grid_forward(&m, &grid)

	testing.expect(t, math.abs(m.curr_x[0] - (-1)) < 1e-4, "v0 x warped")
	testing.expect(t, math.abs(m.curr_y[0] - 2) < 1e-4, "v0 y warped")

	bx, by, ok := ffd.inverse_warp_point(&grid, m.curr_x[1], m.curr_y[1])
	testing.expect(t, ok, "inverse_warp_point should succeed")
	testing.expect(t, math.abs(bx - m.base_x[1]) < 1e-3, "recovered base_x")
	testing.expect(t, math.abs(by - m.base_y[1]) < 1e-3, "recovered base_y")
}