package test_property

import "core:math"
import "core:testing"
import "../../core/ffd"
import "../../core/mesh"
import "../../core/morph"
import "../../core/parameters"
import "../../core/pipeline"

@(private)
Rng :: struct {
	state: u64,
}

@(private)
rng_next :: proc(r: ^Rng) -> u64 {
	x := r.state
	x ~= x << 13
	x ~= x >> 7
	x ~= x << 17
	r.state = x
	return x
}

@(private)
rng_01 :: proc(r: ^Rng) -> f32 {
	return f32(rng_next(r) >> 40) / f32(1 << 24)
}

@(private)
rng_range :: proc(r: ^Rng, lo, hi: f32) -> f32 {
	return lo + (hi - lo) * rng_01(r)
}

@(test)
test_prop_identity_and_reset :: proc(t: ^testing.T) {
	rng := Rng{state = 0x9E37_79B9_7F4A_7C15}

	for _ in 0..<50 {
		n := u32(4 + (rng_next(&rng) % 24))
		m := mesh.init_mesh(n)
		defer mesh.destroy_mesh(&m)
		mesh.allocate_gpu_output_buffer(&m)

		for i in 0..<int(n) {
			m.base_x[i] = rng_range(&rng, -90, 90)
			m.base_y[i] = rng_range(&rng, -90, 90)
			// Corrupt current positions before reset
			m.curr_x[i] = rng_range(&rng, -5000, 5000)
			m.curr_y[i] = rng_range(&rng, -5000, 5000)
		}

		// Reset consistency
		mesh.reset_mesh_to_base(&m)
		for i in 0..<int(n) {
			testing.expect_value(t, m.curr_x[i], m.base_x[i])
			testing.expect_value(t, m.curr_y[i], m.base_y[i])
		}

		// Identity deformation (zero deltas, untouched warp grid)
		coords := []f32{0.0, 1.0}
		solver := parameters.init_solver(1, 2, coords)
		defer parameters.destroy_solver(&solver)
		deltas := morph.init_delta_pool(2, n)
		defer morph.destroy_delta_pool(&deltas)

		warps: [1]ffd.Warp_Grid_Pool
		warps[0] = ffd.init_warp_grid_rect(3, 3, -100, -100, 100, 100)
		defer ffd.destroy_warp_grid(&warps[0])
		testing.expect(t, ffd.bind_mesh_to_grid(&warps[0], &m))

		meshes := []mesh.Mesh_Vertex_Pool{m}
		dmap := []i32{0}
		ctx := pipeline.Deformation_Pipeline_Context{meshes = meshes, warps = warps[:], mesh_deformer_map = dmap}
		pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)

		for i in 0..<int(n) {
			testing.expect(t, math.abs(meshes[0].curr_x[i] - meshes[0].base_x[i]) < 1e-4, "identity x")
			testing.expect(t, math.abs(meshes[0].curr_y[i] - meshes[0].base_y[i]) < 1e-4, "identity y")
		}
	}
}

@(test)
test_prop_determinism :: proc(t: ^testing.T) {
	rng := Rng{state = 0xD1B5_4A32_D192_ED03}

	for _ in 0..<50 {
		n := u32(16)
		m := mesh.init_mesh(n)
		defer mesh.destroy_mesh(&m)
		mesh.allocate_gpu_output_buffer(&m)
		for i in 0..<int(n) {
			m.base_x[i] = rng_range(&rng, -40, 40)
			m.base_y[i] = rng_range(&rng, -40, 40)
		}

		coords := []f32{0.0, 1.0}
		solver := parameters.init_solver(1, 2, coords)
		defer parameters.destroy_solver(&solver)
		w := rng_01(&rng)
		solver.global_keyframe_weights[0] = 1 - w
		solver.global_keyframe_weights[1] = w

		deltas := morph.init_delta_pool(2, n)
		defer morph.destroy_delta_pool(&deltas)
		for v in 0..<n {
			morph.set_keyframe_delta(&deltas, 0, v, rng_range(&rng, -5, 5), rng_range(&rng, -5, 5))
			morph.set_keyframe_delta(&deltas, 1, v, rng_range(&rng, -5, 5), rng_range(&rng, -5, 5))
		}

		warps: [1]ffd.Warp_Grid_Pool
		warps[0] = ffd.init_warp_grid_rect(3, 3, -50, -50, 50, 50)
		defer ffd.destroy_warp_grid(&warps[0])
		testing.expect(t, ffd.bind_mesh_to_grid(&warps[0], &m))
		for i in 0..<len(warps[0].control_x) {
			warps[0].control_x[i] += rng_range(&rng, -3, 3)
			warps[0].control_y[i] += rng_range(&rng, -3, 3)
		}

		meshes := []mesh.Mesh_Vertex_Pool{m}
		dmap := []i32{0}
		ctx := pipeline.Deformation_Pipeline_Context{meshes = meshes, warps = warps[:], mesh_deformer_map = dmap}

		pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)
		snap: [64]f32
		copy(snap[:], meshes[0].gpu_output)

		pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)
		for i in 0..<64 {
			testing.expect_value(t, meshes[0].gpu_output[i], snap[i])
		}
	}
}

@(test)
test_prop_inverse_consistency :: proc(t: ^testing.T) {
	rng := Rng{state = 0x94D0_49BB_1331_11EB}

	for _ in 0..<200 {
		// Perturb a 10x10 quad by <= 1.5 per corner so convexity is guaranteed.
		x00 := 0.0 + rng_range(&rng, -1.5, 1.5)
		y00 := 0.0 + rng_range(&rng, -1.5, 1.5)
		x10 := 10.0 + rng_range(&rng, -1.5, 1.5)
		y10 := 0.0 + rng_range(&rng, -1.5, 1.5)
		x01 := 0.0 + rng_range(&rng, -1.5, 1.5)
		y01 := 10.0 + rng_range(&rng, -1.5, 1.5)
		x11 := 10.0 + rng_range(&rng, -1.5, 1.5)
		y11 := 10.0 + rng_range(&rng, -1.5, 1.5)

		u := rng_range(&rng, 0.01, 0.99)
		v := rng_range(&rng, 0.01, 0.99)
		px, py := ffd.bilerp_quad(x00, y00, x10, y10, x01, y01, x11, y11, u, v)

		gu, gv, ok := ffd.inverse_bilinear_quad(x00, y00, x10, y10, x01, y01, x11, y11, px, py)
		testing.expect(t, ok, "random convex quad failed to invert")

		rx, ry := ffd.bilerp_quad(x00, y00, x10, y10, x01, y01, x11, y11, gu, gv)
		testing.expect(t, math.hypot(rx - px, ry - py) < 1e-3, "random inverse residual too large")
	}
}

@(test)
test_prop_morph_linearity :: proc(t: ^testing.T) {
	rng := Rng{state = 0x2545_F491_4F6C_DD1D}
	n := u32(32)

	m := mesh.init_mesh(n)
	defer mesh.destroy_mesh(&m)
	coords := []f32{0.0, 1.0}
	solver := parameters.init_solver(1, 2, coords)
	defer parameters.destroy_solver(&solver)
	deltas := morph.init_delta_pool(2, n)
	defer morph.destroy_delta_pool(&deltas)

	m0_x, m0_y, m25_x, m25_y, m75_x, m75_y: [32]f32

	for _ in 0..<25 {
		for i in 0..<int(n) {
			m.base_x[i] = rng_range(&rng, -100, 100)
			m.base_y[i] = rng_range(&rng, -100, 100)
			morph.set_keyframe_delta(&deltas, 1, u32(i), rng_range(&rng, -50, 50), rng_range(&rng, -50, 50))
		}

		solver.global_keyframe_weights[0] = 0
		solver.global_keyframe_weights[1] = 0.0
		mesh.reset_mesh_to_base(&m)
		morph.apply_morph_deltas(&m, &solver, &deltas)
		copy(m0_x[:], m.curr_x); copy(m0_y[:], m.curr_y)

		solver.global_keyframe_weights[1] = 0.25
		mesh.reset_mesh_to_base(&m)
		morph.apply_morph_deltas(&m, &solver, &deltas)
		copy(m25_x[:], m.curr_x); copy(m25_y[:], m.curr_y)

		solver.global_keyframe_weights[1] = 0.75
		mesh.reset_mesh_to_base(&m)
		morph.apply_morph_deltas(&m, &solver, &deltas)
		copy(m75_x[:], m.curr_x); copy(m75_y[:], m.curr_y)

		for i in 0..<int(n) {
			lhs_x := m25_x[i] + m75_x[i] - 2*m0_x[i]
			lhs_y := m25_y[i] + m75_y[i] - 2*m0_y[i]
			dx := deltas.delta_x[int(n) + i]
			dy := deltas.delta_y[int(n) + i]
			testing.expect(t, math.abs(lhs_x - dx) < 1e-3, "morph linearity x")
			testing.expect(t, math.abs(lhs_y - dy) < 1e-3, "morph linearity y")
		}
	}
}