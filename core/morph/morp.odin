package morph

import "core:mem"
import "../mesh"
import "../parameters"

MORPH_WEIGHT_EPSILON :: f32(0.00001)

// Flat 2D array indexed by [keyframe_index * vertex_count + vertex_index].
Keyframe_Delta_Pool :: struct {
	total_keyframes: u32,
	vertex_count:    u32,
	delta_x:         []f32,
	delta_y:         []f32,
}

init_delta_pool :: proc(
	total_keyframes: u32,
	vertex_count: u32,
	allocator := context.allocator,
) -> Keyframe_Delta_Pool {
	total := int(total_keyframes) * int(vertex_count)
	return Keyframe_Delta_Pool{
		total_keyframes = total_keyframes,
		vertex_count    = vertex_count,
		delta_x         = make([]f32, total, allocator),
		delta_y         = make([]f32, total, allocator),
	}
}

destroy_delta_pool :: proc(pool: ^Keyframe_Delta_Pool, allocator := context.allocator) {
	if pool == nil {
		return
	}
	delete(pool.delta_x, allocator)
	delete(pool.delta_y, allocator)
	pool^ = {}
}

set_keyframe_delta :: proc(pool: ^Keyframe_Delta_Pool, keyframe_index, vertex_index: u32, dx, dy: f32) {
	assert(pool != nil)
	assert(keyframe_index < pool.total_keyframes)
	assert(vertex_index < pool.vertex_count)
	idx := int(keyframe_index) * int(pool.vertex_count) + int(vertex_index)
	pool.delta_x[idx] = dx
	pool.delta_y[idx] = dy
}

apply_morph_deltas :: proc(
	m: ^mesh.Mesh_Vertex_Pool,
	solver: ^parameters.Parameter_Matrix_Solver,
	delta_pool: ^Keyframe_Delta_Pool,
) {
	assert(m != nil && solver != nil && delta_pool != nil)
	assert(m.vertex_count == delta_pool.vertex_count)

	vertex_count := int(m.vertex_count)
	total_keyframes := int(solver.total_keyframes)
	assert(total_keyframes <= int(delta_pool.total_keyframes))

	dest_x := m.curr_x
	dest_y := m.curr_y

	for k in 0..<total_keyframes {
		w := solver.global_keyframe_weights[k]
		if w <= MORPH_WEIGHT_EPSILON {
			continue
		}

		offset := k * vertex_count
		key_dx := delta_pool.delta_x[offset : offset + vertex_count]
		key_dy := delta_pool.delta_y[offset : offset + vertex_count]

		v := 0
		for ; v + 3 < vertex_count; v += 4 {
			dest_x[v]     += key_dx[v]     * w
			dest_y[v]     += key_dy[v]     * w
			dest_x[v + 1] += key_dx[v + 1] * w
			dest_y[v + 1] += key_dy[v + 1] * w
			dest_x[v + 2] += key_dx[v + 2] * w
			dest_y[v + 2] += key_dy[v + 2] * w
			dest_x[v + 3] += key_dx[v + 3] * w
			dest_y[v + 3] += key_dy[v + 3] * w
		}
		for ; v < vertex_count; v += 1 {
			dest_x[v] += key_dx[v] * w
			dest_y[v] += key_dy[v] * w
		}
	}
}

// Writes back an edited vertex position for the active keyframe.
// Matches the single-keyframe isolation assumption from the C++ editor update path.
update_keyframe_delta_from_editor :: proc(
	delta_pool: ^Keyframe_Delta_Pool,
	m: ^mesh.Mesh_Vertex_Pool,
	solver: ^parameters.Parameter_Matrix_Solver,
	keyframe_index: u32,
	vertex_index: u32,
	editor_x, editor_y: f32,
) {
	assert(delta_pool != nil && m != nil && solver != nil)
	assert(keyframe_index < solver.total_keyframes)
	assert(keyframe_index < delta_pool.total_keyframes)
	assert(vertex_index < m.vertex_count)
	assert(m.vertex_count == delta_pool.vertex_count)

	weight := solver.global_keyframe_weights[keyframe_index]
	if weight <= MORPH_WEIGHT_EPSILON {
		return
	}

	idx := int(keyframe_index) * int(m.vertex_count) + int(vertex_index)
	delta_pool.delta_x[idx] = (editor_x - m.base_x[vertex_index]) / weight
	delta_pool.delta_y[idx] = (editor_y - m.base_y[vertex_index]) / weight
}