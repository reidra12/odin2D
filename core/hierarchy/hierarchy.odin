package hierarchy

import "../ffd"

// Matches specification cap of 4 nesting layers (root = layer 1, up to layer 4).
MAX_HIERARCHY_DEPTH :: 4

Hierarchy_Error :: enum {
	None,
	Invalid_Parent_Index,
	Self_Parent,
	Cycle_Detected,
	Unsorted_Parent,
	Max_Depth_Exceeded,
	Missing_Control_Bindings,
	Binding_Length_Mismatch,
}

// Validates parent references, acyclicity, depth <= MAX_HIERARCHY_DEPTH,
// parent-before-child ordering, and control-binding lengths. Zero heap allocations.
validate_warp_hierarchy :: proc(warps: []ffd.Warp_Grid_Pool) -> (Hierarchy_Error, int) {
	n := len(warps)
	for i in 0..<n {
		p := warps[i].parent_warp_index
		if p == -1 {
			continue
		}
		if p < 0 || int(p) >= n {
			return .Invalid_Parent_Index, i
		}
		if int(p) == i {
			return .Self_Parent, i
		}

		// Check cycles and ancestor validity before depth/sort checks.
		depth := 0
		curr := int(p)
		for curr != -1 {
			depth += 1
			if curr == i || depth > n {
				return .Cycle_Detected, i
			}
			next_p := warps[curr].parent_warp_index
			if next_p != -1 && (next_p < 0 || int(next_p) >= n) {
				return .Invalid_Parent_Index, curr
			}
			curr = int(next_p)
		}

		if depth >= MAX_HIERARCHY_DEPTH {
			return .Max_Depth_Exceeded, i
		}
		if int(p) >= i {
			return .Unsorted_Parent, i
		}
	}

	for i in 0..<n {
		if warps[i].parent_warp_index == -1 {
			continue
		}
		if len(warps[i].control_point_bindings) == 0 {
			return .Missing_Control_Bindings, i
		}
		if len(warps[i].control_point_bindings) != int(warps[i].total_grid_points) {
			return .Binding_Length_Mismatch, i
		}
	}
	return .None, -1
}

// Evaluates child warp active control points from their parent's active control points.
// Expects warps sorted parent-before-child (validate once with validate_warp_hierarchy).
// Zero heap allocations.
resolve_warp_grid_hierarchy :: proc(warps: []ffd.Warp_Grid_Pool) {
	for i in 0..<len(warps) {
		child := &warps[i]
		p_idx := child.parent_warp_index
		if p_idx == -1 {
			continue
		}

		assert(p_idx >= 0 && int(p_idx) < i, "warp hierarchy must be sorted parent-before-child")
		parent := &warps[p_idx]
		assert(len(child.control_point_bindings) == int(child.total_grid_points))

		for c in 0..<int(child.total_grid_points) {
			b := child.control_point_bindings[c]
			child.control_x[c], child.control_y[c] = ffd.evaluate_binding(
				parent.control_x,
				parent.control_y,
				b.control_indices,
				b.u_weight,
				b.v_weight,
			)
		}
	}
}