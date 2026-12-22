"""Plot a skeleton over its scan (two side views) and print the trunk profile."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plyio import read_ply  # noqa: E402

ply, skel, out = sys.argv[1:4]
s = np.load(skel)
pos, rad, par = s["pos"], s["radius"], s["parent"]
n = len(pos)
children = [[] for _ in range(n)]
for i, p in enumerate(par):
    if p >= 0:
        children[p].append(i)
size = np.ones(n)
for i in np.argsort(-pos[:, 2]):  # crude bottom-up order
    pass
order = []
stack = [int(np.where(par < 0)[0][0])]
while stack:
    i = stack.pop(); order.append(i); stack.extend(children[i])
for i in reversed(order):
    for c in children[i]:
        size[i] += size[c]
i = order[0]; z0 = pos[:, 2].min(); prof = []
while children[i]:
    prof.append((pos[i, 2] - z0, rad[i])); i = max(children[i], key=lambda c: size[c])
for h in (0.05, 0.15, 0.3, 0.6, 1.0, 1.5, 2.0, 2.5):
    k = min(prof, key=lambda t: abs(t[0] - h))
    print(f"leader z {k[0]:.2f} m: diameter {2000 * k[1]:.0f} mm")
raw, _ = read_ply(ply)
o = raw.min(0); sc = 880 / 3.4; W, H = 600, 900
im = Image.new("RGB", (W * 2, H), "white"); d = ImageDraw.Draw(im)
for k, (a, b) in enumerate(((0, 2), (1, 2))):
    q = raw[::4] - o
    for x, y in zip(q[:, a] * sc + 10 + k * W, H - 10 - q[:, 2] * sc):
        d.point((x, y), fill=(200, 190, 180))
    for i, p in enumerate(par):
        if p < 0:
            continue
        A, B = pos[i] - o, pos[p] - o
        d.line([(A[a] * sc + 10 + k * W, H - 10 - A[2] * sc), (B[a] * sc + 10 + k * W, H - 10 - B[2] * sc)],
               fill=(200, 30, 30), width=max(1, int(rad[i] * sc * 2)))
im.save(out)
