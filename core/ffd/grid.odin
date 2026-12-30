package ffd

import "core:mem"
import "../mesh"

// Control indices follow row-major quad corner order: [p00, p10, p01, p11].
Warp_Grid_Vertex_Binding :: struct {
	control_indices: [4]u32,
	u_weight:        f32,
	v_weight:        f32,
}

Warp_Grid_Control_Binding :: struct {
	control_indices: [4]u32,
	u_weight:        f32,
	v_weight:        f32,
}

Warp_Grid_Pool :: struct {
	cols:                   u32,
	rows:                   u32,
	total_grid_points:      u32,
	total_bound_vertices:   u32,

	// Bind-pose control handle positions (before animation/hierarchy transforms)
	control_x_base:         []f32,
	control_y_base:         []f32,

	// Active control handle positions (animated directly for roots, overwritten by hierarchy for children)
	control_x:              []f32,
	control_y:              []f32,

	// -1 = root warp grid; otherwise index into the sorted warp slice
	parent_warp_index:      i32,

	control_point_bindings: []Warp_Grid_Control_Binding,
	vertex_bindings:        []Warp_Grid_Vertex_Binding,
}

init_warp_grid_rect :: proc(
	cols, rows: u32,
	min_x, min_y, max_x, max_y: f32,
	parent_warp_index: i32 = -1,
	allocator := context.allocator,
) -> Warp_Grid_Pool {
	assert(cols >= 2 && rows >= 2)
	total := int(cols) * int(rows)

	grid := Warp_Grid_Pool{
		cols              = cols,
		rows              = rows,
		total_grid_points = u32(total),
		control_x_base    = make([]f32, total, allocator),
		control_y_base    = make([]f32, total, allocator),
		control_x         = make([]f32, total, allocator),
		control_y         = make([]f32, total, allocator),
		parent_warp_index = parent_warp_index,
	}

	dx := max_x - min_x
	dy := max_y - min_y
	for r in 0..<rows {
		v := f32(r) / f32(rows - 1)
		y := min_y + dy * v
		for c in 0..<cols {
			u := f32(c) / f32(cols - 1)
			x := min_x + dx * u
			idx := int(r * cols + c)
			grid.control_x_base[idx] = x
			grid.control_y_base[idx] = y
			grid.control_x[idx] = x
			grid.control_y[idx] = y
		}
	}

	return grid
}

destroy_warp_grid :: proc(grid: ^Warp_Grid_Pool, allocator := context.allocator) {
	if grid == nil {
		return
	}
	delete(grid.control_x_base, allocator)
	delete(grid.control_y_base, allocator)
	delete(grid.control_x, allocator)
	delete(grid.control_y, allocator)
	delete(grid.control_point_bindings, allocator)
	delete(grid.vertex_bindings, allocator)
	grid^ = {}
}

reset_warp_grid_controls :: proc(grid: ^Warp_Grid_Pool) {
	assert(grid != nil)
	copy(grid.control_x, grid.control_x_base)
	copy(grid.control_y, grid.control_y_base)
}

// Returns [p00, p10, p01, p11] for cell (cell_col, cell_row).
quad_control_indices :: proc(grid: ^Warp_Grid_Pool, cell_col, cell_row: u32) -> [4]u32 {
	assert(grid != nil)
	assert(cell_col + 1 < grid.cols && cell_row + 1 < grid.rows)
	cols := grid.cols
	p00 := cell_row * cols + cell_col
	p10 := p00 + 1
	p01 := p00 + cols
	p11 := p01 + 1
	return [4]u32{p00, p10, p01, p11}
}

// Precomputes bilinear vertex bindings against grid's base control pose.
// Returns false if any vertex lies outside the grid.
bind_mesh_to_grid :: proc(
	grid: ^Warp_Grid_Pool,
	m: ^mesh.Mesh_Vertex_Pool,
	allocator := context.allocator,
) -> bool {
	if grid == nil || m == nil || m.vertex_count == 0 {
		return false
	}

	if grid.vertex_bindings != nil {
		delete(grid.vertex_bindings, allocator)
	}
	n := int(m.vertex_count)
	grid.vertex_bindings = make([]Warp_Grid_Vertex_Binding, n, allocator)
	grid.total_bound_vertices = m.vertex_count

	all_bound := true
	for i in 0..<n {
		binding, ok := find_binding_for_point(grid, m.base_x[i], m.base_y[i], use_base = true)
		if ok {
			grid.vertex_bindings[i] = binding
		} else {
			all_bound = false
		}
	}
	return all_bound
}

// Precomputes child control-point bindings against parent's base control pose.
// Returns false if any child control handle lies outside parent's base grid.
bind_child_to_parent_grid :: proc(
	child: ^Warp_Grid_Pool,
	parent: ^Warp_Grid_Pool,
	parent_index: i32,
	allocator := context.allocator,
) -> bool {
	if child == nil || parent == nil || child.total_grid_points == 0 {
		return false
	}

	if child.control_point_bindings != nil {
		delete(child.control_point_bindings, allocator)
	}
	n := int(child.total_grid_points)
	child.control_point_bindings = make([]Warp_Grid_Control_Binding, n, allocator)
	child.parent_warp_index = parent_index

	all_bound := true
	for i in 0..<n {
		vb, ok := find_binding_for_point(parent, child.control_x_base[i], child.control_y_base[i], use_base = true)
		if ok {
			child.control_point_bindings[i] = Warp_Grid_Control_Binding{
				control_indices = vb.control_indices,
				u_weight        = vb.u_weight,
				v_weight        = vb.v_weight,
			}
		} else {
			all_bound = false
		}
	}
	return all_bound
}