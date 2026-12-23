"""Trees from laser scans instead of Sapling.

The skeletons come from scripts/appleqsm/skeletonize.py, run on the AppleQSM
Row13 scans (Qiu et al. 2024, Plant Phenomics, doi:10.34133/plantphenomics.0179;
figshare 26215094): dormant tall-spindle trees, so the wood is real and the
spurs, flowers and leaves are ours.

A tree is varied before it is built: mirrored or not, turned about its trunk,
and scaled by a few percent, so nine scans give many distinct trees. The
skeleton is swept into a bark-textured tube mesh (same construction as
scripts/appleqsm/build_tree_mesh.py), clusters go on spur wood, and the leaf
tuft anchors are stored on the tree object as "leaf_anchors" for
scripts/add_leaf_rosettes.py.

All randomness comes from the rng passed in, so the global random state the
flower library and cluster builder use is untouched by the tree choice.
"""
import math
import os
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

SKELETON_DIR = Path(__file__).resolve().parent.parent / "results" / "appleqsm"
# treeA of the set is not a raw scan: smooth surface, 100 mm trunk, almost no
# twigs. Left out unless named.
DEFAULT_SCANS = tuple(f"tree{k}" for k in range(1, 10))

SPUR_RADIUS_MM = (3.0, 15.0)  # wood that carries spurs: two-year and older, not the leader
MIN_SPUR_HEIGHT_MM = 600.0
CLUSTER_SPACING_MM = 120.0
TUFT_TIP_SHARE = 0.6
TUFT_LATERAL_SHARE = 0.04


def load_skeleton(name, rng, scale_range=(0.92, 1.08)):
    """Skeleton in mm with the trunk base at the origin, randomly varied."""
    s = np.load(SKELETON_DIR / f"{name}_skeleton.npz")
    pos = s["pos"] * 1000.0
    rad = s["radius"] * 1000.0
    parent = s["parent"]
    base = pos[parent < 0][0]
    pos = pos - np.array([base[0], base[1], pos[:, 2].min()])
    if rng.random() < 0.5:
        pos[:, 0] *= -1.0
    a = rng.uniform(0, 2 * math.pi)
    c, s_ = math.cos(a), math.sin(a)
    pos[:, :2] = pos[:, :2] @ np.array([[c, s_], [-s_, c]])
    k = rng.uniform(*scale_range)
    return pos * k, rad * k, parent


# --- mesh -----------------------------------------------------------------

def _branches(parent):
    n = len(parent)
    children = [[] for _ in range(n)]
    for i, p in enumerate(parent):
        if p >= 0:
            children[p].append(i)
    root = int(np.where(parent < 0)[0][0])
    order, stack = [], [root]
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(children[i])
    size = np.ones(n)
    for i in reversed(order):
        for c in children[i]:
            size[i] += size[c]
    out, starts = [], [(root, None)]
    while starts:
        node, attach = starts.pop()
        chain = [attach] if attach is not None else []
        while True:
            chain.append(node)
            if not children[node]:
                break
            ranked = sorted(children[node], key=lambda c: -size[c])
            starts.extend((c, node) for c in ranked[1:])
            node = ranked[0]
        out.append(chain)
    return out


def _smooth(p, iterations=3):
    p = p.copy()
    for _ in range(iterations):
        p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return p


def _resample(points, radii, step):
    p = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    r = np.concatenate([[radii[0]], radii, [radii[-1]]])
    out_p, out_r = [], []
    for k in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[k - 1], p[k], p[k + 1], p[k + 2]
        n = max(1, int(np.ceil(np.linalg.norm(p2 - p1) / step)))
        for t in np.arange(n) / n:
            t2, t3 = t * t, t * t * t
            out_p.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
            out_r.append(r[k] + (r[k + 1] - r[k]) * t)
    out_p.append(points[-1])
    out_r.append(radii[-1])
    return np.array(out_p), np.array(out_r)


def _sweep(chain_pos, chain_rad, segments):
    m = len(chain_pos)
    tangents = np.gradient(chain_pos, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-12
    ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0][2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    normal = np.cross(tangents[0], ref)
    normal /= np.linalg.norm(normal)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(chain_pos, axis=0), axis=1))])
    circ = 2 * math.pi * max(chain_rad.mean(), 1e-6)
    ang = 2 * math.pi * np.arange(segments + 1) / segments
    verts, uvs = [], []
    for k in range(m):
        t = tangents[k]
        normal = normal - t * (normal @ t)
        normal /= np.linalg.norm(normal) + 1e-12
        binormal = np.cross(t, normal)
        ring = chain_pos[k] + chain_rad[k] * (np.cos(ang)[:, None] * normal + np.sin(ang)[:, None] * binormal)
        verts.append(ring)
        uvs.append(np.column_stack([np.arange(segments + 1) / segments, np.full(segments + 1, arc[k] / circ)]))
    verts.append((chain_pos[-1] + tangents[-1] * chain_rad[-1] * 1.5)[None])
    uvs.append(np.array([[0.5, arc[-1] / circ + 0.1]]))
    ring = segments + 1
    k, s = np.meshgrid(np.arange(m - 1), np.arange(segments), indexing="ij")
    a = (k * ring + s).ravel()
    quads = np.column_stack([a, a + 1, a + ring + 1, a + ring])
    tip = m * ring
    last = (m - 1) * ring + np.arange(segments)
    tris = np.column_stack([last, last + 1, np.full(segments, tip)])
    return np.vstack(verts), quads, tris, np.vstack(uvs)


def build_mesh(name, pos, rad, parent):
    all_v, all_uv, quads, tris, offset = [], [], [], [], 0
    for chain in _branches(parent):
        if len(chain) < 2:
            continue
        p = _smooth(pos[chain])
        r = _smooth(rad[chain][:, None])[:, 0]
        r[0] = r[1]  # a side branch starts inside its parent
        if len(chain) <= 3 and r.max() < 6:
            continue  # bud stubs read as square pegs; clusters and tufts stand in
        if len(p) > 4:
            keep = list(range(0, len(p) - 1, 2)) + [len(p) - 1]
            p, r = p[keep], r[keep]
        n_taper = max(2, len(r) // 3)
        r[-n_taper:] *= np.linspace(1.0, 0.55, n_taper)
        p, r = _resample(p, r, step=max(4.0, 2.0 * r.mean()))
        segments = 12 if r.max() > 15 else 8 if r.max() > 5 else 6
        v, q, t, uv = _sweep(p, r, segments)
        all_v.append(v)
        all_uv.append(uv)
        quads.append(q + offset)
        tris.append(t + offset)
        offset += len(v)
    verts = np.vstack(all_v)
    uvs = np.vstack(all_uv)
    quads, tris = np.vstack(quads), np.vstack(tris)

    mesh = bpy.data.meshes.new(name)
    n_loops = quads.size + tris.size
    n_polys = len(quads) + len(tris)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.loops.add(n_loops)
    mesh.loops.foreach_set("vertex_index", np.concatenate([quads.ravel(), tris.ravel()]).astype(np.int32))
    mesh.polygons.add(n_polys)
    starts = np.concatenate([np.arange(len(quads)) * 4, quads.size + np.arange(len(tris)) * 3])
    sizes = np.concatenate([np.full(len(quads), 4), np.full(len(tris), 3)])
    mesh.polygons.foreach_set("loop_start", starts.astype(np.int32))
    mesh.polygons.foreach_set("loop_total", sizes.astype(np.int32))
    mesh.update(calc_edges=True)
    mesh.validate()
    layer = mesh.uv_layers.new(name="UVMap")
    loop_vertex = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_vertex)
    layer.data.foreach_set("uv", uvs[loop_vertex].astype(np.float32).ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# --- spur sites and leaf anchors --------------------------------------------

def spur_sites(pos, rad, parent, n, rng):
    """Up to n cluster sites on spur wood, as create_realistic_cluster expects them.

    With SCAN_CLUSTERS_PER_M="a,b" in the environment, n is ignored: the tree gets
    uniform(a, b) clusters per metre of its spur wood instead (reference: about 6-8
    per metre on a cropping branch), so big scans carry more clusters than small
    ones instead of every tree the same count.
    """
    cand = [i for i in range(len(pos)) if parent[i] >= 0
            and SPUR_RADIUS_MM[0] <= rad[i] <= SPUR_RADIUS_MM[1] and pos[i, 2] >= MIN_SPUR_HEIGHT_MM]
    per_m = os.environ.get("SCAN_CLUSTERS_PER_M")
    if per_m:
        lo, hi = (float(x) for x in (per_m + "," + per_m).split(",")[:2])
        wood_m = sum(float(np.linalg.norm(pos[i] - pos[parent[i]])) for i in cand) / 1000.0
        n = max(1, round(rng.uniform(lo, hi) * wood_m))
        print(f"  spur wood {wood_m:.1f} m -> {n} clusters ({n / max(wood_m, 1e-6):.1f}/m)")
    rng.shuffle(cand)
    chosen = []
    # a small tree runs out of room at the full spacing; fill up at half of it
    for spacing in (CLUSTER_SPACING_MM, CLUSTER_SPACING_MM / 2):
        for i in cand:
            if len(chosen) >= n:
                break
            if i not in chosen and all(np.linalg.norm(pos[i] - pos[j]) >= spacing for j in chosen):
                chosen.append(i)
    top = pos[:, 2].max()
    sites = []
    for i in chosen:
        axis = Vector(pos[i] - pos[parent[i]]).normalized()
        up = Vector((0, 0, 1)) - axis * axis.z
        if up.length < 1e-3:
            up = axis.orthogonal()
        up.normalize()
        out = Matrix.Rotation(rng.uniform(-1.2, 1.2), 3, axis) @ up
        sites.append({
            "position": Vector(pos[i]) + out * float(rad[i]),
            "direction": (out * 0.75 + Vector((0, 0, 0.35))).normalized(),
            "branch_level": float(pos[i, 2] / top),
        })
    set_tree_bud_share(rng)
    return sites


def set_tree_bud_share(rng):
    """With SCAN_BUD_SHARE="a,b", give this tree its own secondary-flower bud odds.

    Real trees in one row are at different stages (sunny side, vigour, age), so
    one tree can be mostly buds while its neighbour is in full bloom. Draws
    uniform(a, b) from the tree's own rng after the sites are chosen, so the
    sites are the same with or without it, and sets the module-level weights
    the clusters of this tree are then built with.
    """
    share = os.environ.get("SCAN_BUD_SHARE")
    if not share:
        return None
    from src.cluster_generator import set_secondary_bud_weight

    lo, hi = (float(x) for x in (share + "," + share).split(",")[:2])
    w = rng.uniform(lo, hi)
    set_secondary_bud_weight(w)
    print(f"  bud weight {w:.2f}")
    return w


def leaf_anchors(pos, rad, parent, rng):
    """(x, y, z, dx, dy, dz) rows: shoot tips and some lateral buds on one-year wood."""
    children = np.zeros(len(pos), int)
    for p in parent[parent >= 0]:
        children[p] += 1
    rows = []
    for i in range(len(pos)):
        if parent[i] < 0 or pos[i, 2] < MIN_SPUR_HEIGHT_MM * 0.5:
            continue
        tip = children[i] == 0
        if (tip and rng.random() < TUFT_TIP_SHARE) or (
                not tip and rad[i] < SPUR_RADIUS_MM[0] and rng.random() < TUFT_LATERAL_SHARE):
            d = pos[i] - pos[parent[i]]
            rows.append(np.concatenate([pos[i], d / (np.linalg.norm(d) + 1e-9)]))
    return np.array(rows).reshape(-1, 6)


def build_scan_tree(name, scan, rng):
    """Tree object (mesh, base at its origin) plus its skeleton arrays."""
    pos, rad, parent = load_skeleton(scan, rng)
    obj = build_mesh(name, pos, rad, parent)
    obj["scan"] = scan
    obj["leaf_anchors"] = leaf_anchors(pos, rad, parent, rng).ravel().tolist()
    return obj, (pos, rad, parent)
