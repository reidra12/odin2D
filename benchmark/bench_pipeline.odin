package main

import "core:fmt"
import "core:mem"
import "core:slice"
import "core:time"
import "../core/ffd"
import "../core/hierarchy"
import "../core/mesh"
import "../core/morph"
import "../core/parameters"
import "../core/pipeline"

Counting_State :: struct {
	backing:         mem.Allocator,
	alloc_calls:     int,
	bytes_allocated: int,
}

counting_alloc_proc :: proc(
	data: rawptr,
	mode: mem.Allocator_Mode,
	size, alignment: int,
	old_memory: rawptr,
	old_size: int,
	loc := #caller_location,
) -> ([]byte, mem.Allocator_Error) {
	s := (^Counting_State)(data)
	#partial switch mode {
	case .Alloc, .Alloc_Non_Zeroed:
		s.alloc_calls += 1
		s.bytes_allocated += size
	case .Resize, .Resize_Non_Zeroed:
		s.alloc_calls += 1
		if size > old_size {
			s.bytes_allocated += size - old_size
		}
	}
	return s.backing.procedure(s.backing.data, mode, size, alignment, old_memory, old_size, loc)
}

median_p95_us :: proc(samples_us: []f64) -> (median, p95: f64) {
	slice.sort(samples_us)
	n := len(samples_us)
	median = samples_us[n / 2]
	p95_idx := (n * 95) / 100
	if p95_idx >= n {
		p95_idx = n - 1
	}
	p95 = samples_us[p95_idx]
	return
}

run_scale :: proc(vertex_count: u32, iters: int) {
	m := mesh.init_mesh(vertex_count)
	defer mesh.destroy_mesh(&m)
	mesh.allocate_gpu_output_buffer(&m)

	for i in 0..<int(vertex_count) {
		t := f32(i % 100)
		row := f32((i / 100) % 100)
		m.base_x[i] = t
		m.base_y[i] = row
		m.texture_u[i] = t * 0.01
		m.texture_v[i] = row * 0.01
	}

	// 8 keyframes total, 2 active (exercises weight-epsilon skip path)
	total_kf := u32(8)
	coords := []f32{0, 1, 2, 3, 4, 5, 6, 7}
	solver := parameters.init_solver(1, total_kf, coords)
	defer parameters.destroy_solver(&solver)
	solver.global_keyframe_weights[1] = 0.4
	solver.global_keyframe_weights[5] = 0.6

	deltas := morph.init_delta_pool(total_kf, vertex_count)
	defer morph.destroy_delta_pool(&deltas)
	for v in 0..<vertex_count {
		morph.set_keyframe_delta(&deltas, 1, v, 1.5, -0.5)
		morph.set_keyframe_delta(&deltas, 5, v, -1.0, 2.0)
	}

	// 2-layer hierarchy: 2x2 root -> 4x4 child
	warps: [2]ffd.Warp_Grid_Pool
	warps[0] = ffd.init_warp_grid_rect(2, 2, -20, -20, 120, 120, parent_warp_index = -1)
	warps[1] = ffd.init_warp_grid_rect(4, 4, -10, -10, 110, 110, parent_warp_index = 0)
	defer {
		ffd.destroy_warp_grid(&warps[0])
		ffd.destroy_warp_grid(&warps[1])
	}
	assert(ffd.bind_child_to_parent_grid(&warps[1], &warps[0], 0))
	assert(ffd.bind_mesh_to_grid(&warps[1], &m))
	warps[0].control_x[1] += 10
	warps[0].control_x[3] += 10

	meshes := []mesh.Mesh_Vertex_Pool{m}
	dmap := []i32{1}
	ctx := pipeline.Deformation_Pipeline_Context{meshes = meshes, warps = warps[:], mesh_deformer_map = dmap}

	t_morph := make([]f64, iters); defer delete(t_morph)
	t_ffd := make([]f64, iters); defer delete(t_ffd)
	t_hier := make([]f64, iters); defer delete(t_hier)
	t_gpu := make([]f64, iters); defer delete(t_gpu)
	t_full := make([]f64, iters); defer delete(t_full)

	// Warmup
	for _ in 0..<10 {
		pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)
	}

	// Verify 0-byte steady-state allocation across all measured stages
	backing := context.allocator
	c_state := Counting_State{backing = backing}
	context.allocator = mem.Allocator{procedure = counting_alloc_proc, data = &c_state}

	for i in 0..<iters {
		s := time.tick_now()
		hierarchy.resolve_warp_grid_hierarchy(ctx.warps)
		t_hier[i] = time.duration_microseconds(time.tick_diff(s, time.tick_now()))

		mesh.reset_mesh_to_base(&ctx.meshes[0])
		s = time.tick_now()
		morph.apply_morph_deltas(&ctx.meshes[0], &solver, &deltas)
		t_morph[i] = time.duration_microseconds(time.tick_diff(s, time.tick_now()))

		s = time.tick_now()
		ffd.evaluate_warp_grid_forward(&ctx.meshes[0], &ctx.warps[1])
		t_ffd[i] = time.duration_microseconds(time.tick_diff(s, time.tick_now()))

		s = time.tick_now()
		mesh.marshal_gpu_output(&ctx.meshes[0])
		t_gpu[i] = time.duration_microseconds(time.tick_diff(s, time.tick_now()))

		s = time.tick_now()
		pipeline.evaluate_deformation_pipeline(&ctx, &solver, &deltas)
		t_full[i] = time.duration_microseconds(time.tick_diff(s, time.tick_now()))
	}

	context.allocator = backing

	hm, _ := median_p95_us(t_hier)
	mm, _ := median_p95_us(t_morph)
	fm, _ := median_p95_us(t_ffd)
	gm, _ := median_p95_us(t_gpu)
	pm, pp := median_p95_us(t_full)

	fmt.printf("%7d v | morph=%7.1f | ffd=%7.1f | hier=%5.2f | gpu=%6.1f | full med=%7.1f p95=%7.1f us | alloc=%dB (%d calls)\n",
		vertex_count, mm, fm, hm, gm, pm, pp, c_state.bytes_allocated, c_state.alloc_calls)
}

main :: proc() {
	scales := [][2]int{
		{100, 500},
		{500, 500},
		{2_500, 300},
		{10_000, 100},
		{25_000, 50},
		{100_000, 20},
	}
	fmt.println("mesh2d steady-state benchmark (microseconds, median unless noted):")
	for sc in scales {
		run_scale(u32(sc[0]), sc[1])
	}
}