"""Skeletonise a scanned apple tree into a node graph with radii.

Input is one tree of the AppleQSM Row13 set (Qiu et al. 2024, Plant Phenomics,
doi:10.34133/plantphenomics.0179; figshare 26215094): a TLS point cloud of a
dormant tall-spindle tree, already cut out of the row, metres, z up.

Level-set skeleton (Xu et al. 2007, Verroust & Lazarus 2000):

1. voxel-downsample, then a k-nearest-neighbour graph over the points; scan
   gaps that split it are bridged to the main component by their closest pair;
2. geodesic distance from the trunk base (Dijkstra);
3. points are binned into shells of equal geodesic distance, and every
   connected piece of a shell becomes one skeleton node at its centroid;
4. each node's parent is the node in the previous shell its points connect to.

Radii: a twig is scanned from one side only, so the spread of its points
underestimates it. The radius is taken from the spread on well-sampled stems
and then made to follow the pipe model -- a parent at least as thick as its
thickest child -- and smoothed along each branch.

Output <out>.npz: pos (N,3) metres, radius (N,), parent (N,) with -1 at the root.

    python scripts/appleqsm/skeletonize.py data/external/appleqsm_row13/tree1.ply \\
        --out results/appleqsm/tree1_skeleton.npz
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plyio import read_ply  # noqa: E402


def voxel_down(p, size):
    keys = np.floor(p / size).astype(np.int64)
    _, idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    out = np.zeros((len(idx), 3))
    np.add.at(out, inv.ravel(), p)
    return out / np.bincount(inv.ravel())[:, None]


def knn_graph(p, k, max_edge):
    tree = cKDTree(p)
    d, j = tree.query(p, k=k + 1)
    i = np.repeat(np.arange(len(p)), k)
    d, j = d[:, 1:].ravel(), j[:, 1:].ravel()
    keep = d < max_edge
    g = coo_matrix((d[keep], (i[keep], j[keep])), shape=(len(p), len(p))).tocsr()
    return g.maximum(g.T), tree


def bridge(p, g, max_bridge, min_size=3):
    """Join components to the main one by their closest point pair.

    Repeated until nothing more joins: a twig broken by several scan gaps is a
    chain of pieces, and only the piece next to the tree is within reach on the
    first pass.
    """
    joined = 0
    while True:
        n_comp, label = connected_components(g, directed=False)
        if n_comp == 1:
            return g, joined
        sizes = np.bincount(label)
        main = np.argmax(sizes)
        main_idx = np.where(label == main)[0]
        main_tree = cKDTree(p[main_idx])
        rows, cols, vals = [], [], []
        for c in np.where(sizes >= min_size)[0]:
            if c == main:
                continue
            idx = np.where(label == c)[0]
            d, j = main_tree.query(p[idx], distance_upper_bound=max_bridge)
            a = np.argmin(d)
            if np.isfinite(d[a]):
                rows.append(idx[a]); cols.append(main_idx[j[a]]); vals.append(d[a])
        if not rows:
            return g, joined
        joined += len(rows)
        extra = coo_matrix((vals, (rows, cols)), shape=g.shape).tocsr()
        g = g.maximum(extra).maximum(extra.T)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ply", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--voxel", type=float, default=0.004, help="m")
    ap.add_argument("--shell", type=float, default=0.015, help="m, geodesic shell width")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-edge", type=float, default=0.02, help="m")
    ap.add_argument("--max-bridge", type=float, default=0.10, help="m, largest scan gap to bridge")
    ap.add_argument("--min-radius", type=float, default=0.0025, help="m, thinnest twig")
    ap.add_argument("--max-orphan-link", type=float, default=0.05,
                    help="m; a shell piece with no graph link to the shell below hangs off the "
                         "nearest lower node only within this distance, else it is dropped")
    a = ap.parse_args()

    raw, _ = read_ply(a.ply)
    p = voxel_down(raw, a.voxel)
    g, _ = knn_graph(p, a.k, a.max_edge)
    g, joined = bridge(p, g, a.max_bridge)
    n_comp, label = connected_components(g, directed=False)
    main = np.argmax(np.bincount(label))
    keep = label == main
    print(f"{a.ply.name}: {len(raw)} points -> {len(p)} voxels, {joined} gaps bridged, "
          f"{(~keep).sum()} stray voxels dropped")
    p = p[keep]
    g = g[keep][:, keep]

    # root: the lowest few centimetres, i.e. the trunk base
    low = p[:, 2] < p[:, 2].min() + 0.03
    root = np.where(low)[0][np.argmin(np.linalg.norm(p[low, :2] - p[low, :2].mean(0), axis=1))]
    geo = dijkstra(g, indices=root)
    shell = np.floor(geo / a.shell).astype(int)

    # nodes: connected pieces of each shell
    g = g.tocoo()
    same = shell[g.row] == shell[g.col]
    within = coo_matrix((np.ones(same.sum()), (g.row[same], g.col[same])), shape=g.shape)
    _, piece = connected_components(within, directed=False)
    uniq, node_of = np.unique(piece, return_inverse=True)
    n = len(uniq)
    pos = np.zeros((n, 3))
    np.add.at(pos, node_of, p)
    count = np.bincount(node_of, minlength=n)
    pos /= count[:, None]
    node_shell = np.zeros(n, int)
    node_shell[node_of] = shell

    # parents: most common node in the previous shell among graph neighbours
    down = shell[g.row] == shell[g.col] + 1
    votes = {}
    for a_, b_ in zip(node_of[g.row[down]], node_of[g.col[down]]):
        votes.setdefault(a_, Counter())[b_] += 1
    parent = np.full(n, -1)
    for child, c in votes.items():
        parent[child] = c.most_common(1)[0][0]
    root_node = node_of[root]
    orphans = [i for i in range(n) if parent[i] < 0 and i != root_node]
    # An orphan whose shell piece touches nothing below hangs off the nearest
    # lower node if one is close; attaching it to whatever lower node was
    # nearest drew metre-long straight false branches through the crown.
    dropped = np.zeros(n, bool)
    if orphans:
        all_tree = cKDTree(pos)
        for i in orphans:
            cand = all_tree.query_ball_point(pos[i], a.max_orphan_link)
            cand = [c for c in cand if node_shell[c] < node_shell[i]]
            if cand:
                parent[i] = min(cand, key=lambda c: np.linalg.norm(pos[c] - pos[i]))
            else:
                dropped[i] = True
    parent[root_node] = -1
    # drop the orphans that found no parent, with everything hanging off them
    for i in np.argsort(node_shell):
        if parent[i] >= 0 and dropped[parent[i]]:
            dropped[i] = True
    keep_nodes = ~dropped
    remap = np.full(n, -1)
    remap[keep_nodes] = np.arange(keep_nodes.sum())
    pos, node_shell, count = pos[keep_nodes], node_shell[keep_nodes], count[keep_nodes]
    parent = np.where(parent[keep_nodes] >= 0, remap[np.maximum(parent[keep_nodes], 0)], -1)
    node_of = remap[node_of]
    root_node = remap[root_node]
    n = len(pos)
    print(f"{len(orphans)} orphan shell pieces, {int(dropped.sum())} nodes dropped with them")

    # radius from the point spread perpendicular to the local axis
    radius = np.zeros(n)
    spread = [[] for _ in range(n)]
    for i_pt, nd in enumerate(node_of):
        if nd >= 0:
            spread[nd].append(i_pt)
    for i in range(n):
        q = p[spread[i]]
        axis = pos[i] - pos[parent[i]] if parent[i] >= 0 else np.array([0, 0, 1.0])
        axis /= np.linalg.norm(axis) + 1e-9
        r = q - pos[i]
        r -= np.outer(r @ axis, axis)
        # the median distance of a scanned ring to its centre is its radius
        radius[i] = np.median(np.linalg.norm(r, axis=1)) if len(q) >= 6 else 0.0

    # pipe model, tips up: a node is at least as thick as its thickest child,
    # and never thinner than a twig
    children = [[] for _ in range(n)]
    for i, par in enumerate(parent):
        if par >= 0:
            children[par].append(i)
    order = np.argsort(-node_shell)
    radius = np.maximum(radius, a.min_radius)
    filled = radius.copy()
    for i in order:
        if children[i]:
            thickest = max(filled[c] for c in children[i])
            # pipe model: area of parent ~ sum of children's areas
            pipe = np.sqrt(sum(filled[c] ** 2 for c in children[i]))
            filled[i] = np.clip(radius[i], thickest, max(pipe * 1.15, thickest))
    radius = filled

    np.savez_compressed(a.out, pos=pos, radius=radius, parent=parent)
    tips = sum(1 for c in children if not c)
    forks = sum(1 for c in children if len(c) > 1)
    print(f"skeleton: {n} nodes, {forks} forks, {tips} tips, height {np.ptp(pos[:, 2]):.2f} m, "
          f"trunk radius at base {radius[root_node] * 1000:.1f} mm -> {a.out}")


if __name__ == "__main__":
    main()
