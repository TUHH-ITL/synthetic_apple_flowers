"""
branch_placement.py

Branch analysis and position sampling for flower placement
Analyzes tree mesh topology to find realistic flower positions along branches
"""

import random

import bmesh
import bpy
from mathutils import Vector


def analyze_tree_branches(tree_obj, min_branch_level=0.3):
    """
    Analyze tree mesh to identify branch segments suitable for flowers

    Args:
        tree_obj: Blender mesh object (tree)
        min_branch_level: Minimum height ratio (0-1) to consider

    Returns:
        List of branch segments, each containing:
        - vertices: List of Vector positions along branch
        - level: Height-based branch level (0-1)
        - length: Total length of branch segment
    """

    mesh = tree_obj.data

    # Create BMesh for topology analysis
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    # Find height range
    max_z = max(v.co.z for v in bm.verts)
    min_z = min(v.co.z for v in bm.verts)
    height_range = max_z - min_z

    if height_range == 0:
        print("Warning: Tree has no height variation")
        bm.free()
        return []

    branches = []
    visited_edges = set()

    # Walk through edges to build branch segments
    for edge in bm.edges:
        if edge.index in visited_edges:
            continue

        # Calculate branch level based on average height
        avg_z = (edge.verts[0].co.z + edge.verts[1].co.z) / 2
        branch_level = (avg_z - min_z) / height_range

        # Skip lower trunk area (flowers don't grow there)
        if branch_level < min_branch_level:
            continue

        # Build branch segment by walking connected edges
        segment = walk_branch_segment(edge, bm, visited_edges)

        if len(segment) >= 2:  # Need at least 2 points
            branches.append(
                {
                    "vertices": segment,
                    "level": branch_level,
                    "length": calculate_segment_length(segment),
                }
            )

    bm.free()

    print(f"Found {len(branches)} suitable branch segments")
    return branches


def walk_branch_segment(start_edge, bm, visited_edges, max_length=50):
    """
    Walk along connected edges to build a branch segment

    Args:
        start_edge: Starting BMesh edge
        bm: BMesh object
        visited_edges: Set of already visited edge indices
        max_length: Maximum vertices in segment

    Returns:
        List of Vector coordinates along segment
    """

    segment = []
    current_vert = start_edge.verts[0]
    segment.append(current_vert.co.copy())
    visited_edges.add(start_edge.index)

    # Walk along connected edges
    to_visit = [start_edge.verts[1]]

    while to_visit and len(segment) < max_length:
        current_vert = to_visit.pop(0)
        segment.append(current_vert.co.copy())

        # Find connected edges we haven't visited
        connected = [e for e in current_vert.link_edges if e.index not in visited_edges]

        for edge in connected:
            visited_edges.add(edge.index)
            other_vert = edge.other_vert(current_vert)

            # Only continue if roughly same direction (avoid branching)
            if len(segment) >= 2:
                prev_dir = (segment[-1] - segment[-2]).normalized()
                new_dir = (other_vert.co - current_vert.co).normalized()

                # Check if direction is consistent (dot product > 0.5)
                if prev_dir.dot(new_dir) > 0.5:
                    to_visit.append(other_vert)
                    break  # Only follow one path

    return segment


def calculate_segment_length(vertices):
    """
    Calculate total length of vertex chain

    Args:
        vertices: List of Vector positions

    Returns:
        Total length in Blender units
    """

    length = 0.0
    for i in range(len(vertices) - 1):
        length += (vertices[i + 1] - vertices[i]).length
    return length


def sample_positions_along_branches(
    branches, num_positions, distribution="endpoint_biased"
):
    """
    Sample positions along branches for flower placement

    Args:
        branches: List of branch segments from analyze_tree_branches()
        num_positions: Number of positions to sample
        distribution: Sampling strategy:
            - 'uniform': Even distribution along branches
            - 'endpoint_biased': More toward branch tips (realistic for apples)
            - 'clustered': Random clusters

    Returns:
        List of position dicts with:
        - position: Vector location
        - direction: Vector branch direction
        - branch_level: Height-based level (0-1)
        - t: Parameter along branch (0-1)
    """

    if not branches:
        print("Warning: No branches provided")
        return []

    positions = []

    # Weight branches by length (longer branches get more positions)
    total_length = sum(b["length"] for b in branches)

    if total_length == 0:
        print("Warning: No suitable branches found")
        return []

    # Distribute positions proportionally to branch length
    for branch in branches:
        # Number of positions for this branch
        branch_positions = int((branch["length"] / total_length) * num_positions)

        # Sample positions along this branch
        for _ in range(branch_positions):
            pos_data = sample_position_on_branch(branch, distribution)
            if pos_data:
                positions.append(pos_data)

    # Fill remaining positions if needed
    while len(positions) < num_positions and branches:
        branch = random.choice(branches)
        pos_data = sample_position_on_branch(branch, distribution)
        if pos_data:
            positions.append(pos_data)

    # Remove excess if we have too many
    if len(positions) > num_positions:
        positions = random.sample(positions, num_positions)

    return positions


def sample_position_on_branch(branch, distribution="uniform"):
    """
    Sample a single position on a branch segment

    Args:
        branch: Branch segment dict with 'vertices', 'level', 'length'
        distribution: Sampling strategy

    Returns:
        Dict with position, direction, and metadata
    """

    vertices = branch["vertices"]

    if len(vertices) < 2:
        return None

    # Choose parameter t along branch based on distribution
    if distribution == "uniform":
        t = random.uniform(0.2, 0.9)  # Avoid very start/end

    elif distribution == "endpoint_biased":
        # Beta distribution biased toward tips (where apple flowers grow)
        t = random.betavariate(2, 1)  # Biased toward 1
        t = 0.2 + t * 0.7  # Map to [0.2, 0.9]

    elif distribution == "clustered":
        # Sometimes clustered, sometimes uniform
        if random.random() < 0.3:
            cluster_center = random.uniform(0.3, 0.8)
            t = cluster_center + random.gauss(0, 0.1)
            t = max(0.2, min(0.9, t))
        else:
            t = random.uniform(0.2, 0.9)

    else:
        t = random.uniform(0.2, 0.9)

    # Find position at parameter t along branch
    total_length = 0
    segment_lengths = []

    for i in range(len(vertices) - 1):
        seg_len = (vertices[i + 1] - vertices[i]).length
        segment_lengths.append(seg_len)
        total_length += seg_len

    if total_length == 0:
        return None

    # Find target distance
    target_dist = t * total_length

    # Walk to find position
    current_dist = 0
    for i, seg_len in enumerate(segment_lengths):
        if current_dist + seg_len >= target_dist:
            # Interpolate within this segment
            seg_t = (target_dist - current_dist) / seg_len if seg_len > 0 else 0
            position = vertices[i].lerp(vertices[i + 1], seg_t)

            # Calculate branch direction at this point
            direction = (vertices[i + 1] - vertices[i]).normalized()

            # Add slight random offset perpendicular to branch
            perpendicular = Vector(
                (random.gauss(0, 0.02), random.gauss(0, 0.02), random.gauss(0, 0.02))
            )
            position += perpendicular

            return {
                "position": position,
                "direction": direction,
                "branch_level": branch["level"],
                "t": t,
            }

        current_dist += seg_len

    # Fallback: return end of branch
    return {
        "position": vertices[-1].copy(),
        "direction": (vertices[-1] - vertices[-2]).normalized(),
        "branch_level": branch["level"],
        "t": 1.0,
    }


def visualize_branch_positions(tree_obj, positions, marker_size=0.015):
    """
    Create small spheres at positions for visualization/debugging

    Args:
        tree_obj: Tree object (for reference)
        positions: List of position dicts
        marker_size: Size of visualization spheres

    Returns:
        List of marker objects
    """

    markers = []

    for i, pos_data in enumerate(positions):
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=marker_size, location=tree_obj.matrix_world @ pos_data["position"]
        )

        marker = bpy.context.active_object
        marker.name = f"BranchMarker_{i:03d}"

        # Color by branch level (height)
        mat = bpy.data.materials.new(f"MarkerMat_{i:03d}")
        level = pos_data["branch_level"]
        mat.diffuse_color = (1.0, level, 1.0 - level, 1.0)
        marker.data.materials.append(mat)

        markers.append(marker)

    return markers


# ============================================================================
# TESTING / DEBUG FUNCTIONS
# ============================================================================


def test_branch_analysis():
    """
    Test function - analyze currently selected object
    Run this to test on a tree
    """

    obj = bpy.context.active_object

    if not obj or obj.type != "MESH":
        print("ERROR: Please select a mesh object (tree)")
        return

    print(f"\nAnalyzing tree: {obj.name}")

    # Analyze
    branches = analyze_tree_branches(obj)

    # Sample positions
    positions = sample_positions_along_branches(
        branches, num_positions=20, distribution="endpoint_biased"
    )

    # Visualize
    markers = visualize_branch_positions(obj, positions)

    print("\nResults:")
    print(f"  Branches found: {len(branches)}")
    print(f"  Positions sampled: {len(positions)}")
    print(f"  Markers created: {len(markers)}")

    return branches, positions, markers


if __name__ == "__main__":
    test_branch_analysis()
