package mesh

import "core:mem"

// SoA vertex storage and optional interleaved GPU staging buffer [X, Y, U, V, ...].
Mesh_Vertex_Pool :: struct {
	vertex_count: u32,

	// Bind-pose geometry (read-only during playback)
	base_x:       []f32,
	base_y:       []f32,
	texture_u:    []f32,
	texture_v:    []f32,

	// Deformed per-frame positions
	curr_x:       []f32,
	curr_y:       []f32,

	// Interleaved [X0, Y0, U0, V0, ...] output buffer (len == vertex_count * 4 when allocated)
	gpu_output:   []f32,
}

init_mesh :: proc(vertex_count: u32, allocator := context.allocator) -> Mesh_Vertex_Pool {
	n := int(vertex_count)
	if n <= 0 {
		return Mesh_Vertex_Pool{}
	}
	return Mesh_Vertex_Pool{
		vertex_count = vertex_count,
		base_x       = make([]f32, n, allocator),
		base_y       = make([]f32, n, allocator),
		texture_u    = make([]f32, n, allocator),
		texture_v    = make([]f32, n, allocator),
		curr_x       = make([]f32, n, allocator),
		curr_y       = make([]f32, n, allocator),
	}
}

destroy_mesh :: proc(m: ^Mesh_Vertex_Pool, allocator := context.allocator) {
	if m == nil {
		return
	}
	delete(m.base_x, allocator)
	delete(m.base_y, allocator)
	delete(m.texture_u, allocator)
	delete(m.texture_v, allocator)
	delete(m.curr_x, allocator)
	delete(m.curr_y, allocator)
	delete(m.gpu_output, allocator)
	m^ = {}
}

reset_mesh_to_base :: proc(m: ^Mesh_Vertex_Pool) {
	assert(m != nil)
	copy(m.curr_x, m.base_x)
	copy(m.curr_y, m.base_y)
}

allocate_gpu_output_buffer :: proc(m: ^Mesh_Vertex_Pool, allocator := context.allocator) -> []f32 {
	assert(m != nil)
	if m.gpu_output != nil {
		delete(m.gpu_output, allocator)
		m.gpu_output = nil
	}
	if m.vertex_count == 0 {
		return nil
	}
	m.gpu_output = make([]f32, int(m.vertex_count) * 4, allocator)
	return m.gpu_output
}

free_gpu_output_buffer :: proc(m: ^Mesh_Vertex_Pool, allocator := context.allocator) {
	if m == nil || m.gpu_output == nil {
		return
	}
	delete(m.gpu_output, allocator)
	m.gpu_output = nil
}

// Writes deformed [curr_x, curr_y, texture_u, texture_v] into gpu_output.
marshal_gpu_output :: proc(m: ^Mesh_Vertex_Pool) {
	assert(m != nil)
	n := int(m.vertex_count)
	assert(len(m.curr_x) >= n && len(m.curr_y) >= n)
	assert(len(m.texture_u) >= n && len(m.texture_v) >= n)
	assert(len(m.gpu_output) >= n * 4)

	out := m.gpu_output
	for i in 0..<n {
		base := i * 4
		out[base + 0] = m.curr_x[i]
		out[base + 1] = m.curr_y[i]
		out[base + 2] = m.texture_u[i]
		out[base + 3] = m.texture_v[i]
	}
}

// Returns the closest vertex index inside radius using world-space distance-squared, or -1.
pick_vertex :: proc(gpu_output: []f32, mouse_x, mouse_y, radius: f32) -> int {
	if radius <= 0 || len(gpu_output) < 4 {
		return -1
	}
	vertex_count := len(gpu_output) / 4
	closest_idx := -1
	closest_dist_sq := radius * radius

	for i in 0..<vertex_count {
		base := i * 4
		dx := gpu_output[base + 0] - mouse_x
		dy := gpu_output[base + 1] - mouse_y
		dist_sq := dx * dx + dy * dy
		if dist_sq < closest_dist_sq {
			closest_dist_sq = dist_sq
			closest_idx = i
		}
	}
	return closest_idx
}