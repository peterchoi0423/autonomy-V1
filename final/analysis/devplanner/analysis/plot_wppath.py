#!/usr/bin/env python3
"""Draw dumped wppath paths (WPP_DUMP=<file.npy> run.py ... --wp-path) on the map: one panel per selected call.

    python plot_wppath.py dump.npy out.png --map ifac_2026 --obstacles "s,d;..." --frame waypoint_raceline.csv --calls 0 10 20
"""
import argparse
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, SO)
from reference_line import ReferenceLine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('dump')
ap.add_argument('out')
ap.add_argument('--map', default='ifac_2026')
ap.add_argument('--frame', default='waypoint_raceline.csv')
ap.add_argument('--obstacles', default='')
ap.add_argument('--calls', nargs='*', type=int, default=None)
ap.add_argument('--n', type=int, default=6)
ap.add_argument('--half', type=float, default=3.5)
a = ap.parse_args()
mdir = os.path.join(os.path.dirname(SO), 'map', a.map)
meta = yaml.safe_load(open(os.path.join(mdir, 'map.yaml')))
img = np.array(Image.open(os.path.join(mdir, meta['image'])).convert('L'))
res, ox, oy = meta['resolution'], meta['origin'][0], meta['origin'][1]
H, W = img.shape
ext = [ox, ox + W * res, oy, oy + H * res]
fr = ReferenceLine(os.path.join(mdir, a.frame))
D = list(np.load(a.dump, allow_pickle=True))
idx = a.calls if a.calls else list(np.linspace(0, len(D) - 1, a.n).astype(int))
pts = None
nc = min(3, len(idx))
nr = int(math.ceil(len(idx) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(5.5 * nc, 5.5 * nr), squeeze=False)
for ax, k in zip(axs.ravel(), idx):
    e = D[k]
    for q in D[:k + 1]:
        if q.get('pts') is not None:
            pts = q['pts']
    ax.imshow(img, cmap='gray', extent=ext, origin='upper')
    for item in filter(None, a.obstacles.split(';')):
        s, d = map(float, item.split(',')[:2])
        cx, cy = fr.to_cartesian(s, d)
        th = float(fr.yaw(s))
        c = np.array([[-.25, -.25], [.25, -.25], [.25, .25], [-.25, .25], [-.25, -.25]])
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        q = c @ R.T + [cx, cy]
        ax.plot(q[:, 0], q[:, 1], 'k-', lw=1)
    if pts is not None and len(pts):
        ax.plot(pts[:, 0], pts[:, 1], 's', color='orange', ms=2)
    sc = ax.scatter(e['wx'], e['wy'], c=e['vlim'], s=4, cmap='viridis', vmin=0, vmax=8)
    x0 = e['x0']
    ax.arrow(x0[0], x0[1], 0.4 * math.cos(x0[2]), 0.4 * math.sin(x0[2]), color='r', width=0.03)
    ax.set_xlim(x0[0] - a.half, x0[0] + a.half)
    ax.set_ylim(x0[1] - a.half, x0[1] + a.half)
    ax.set_title(f"call {e['call']} v {x0[3]:.2f} blocked {e['blocked']} k0 {e['k0']}", fontsize=9)
fig.colorbar(sc, ax=axs.ravel().tolist(), shrink=0.6, label='v target')
fig.savefig(a.out, dpi=90)
print('saved', a.out, len(D), 'paths')
