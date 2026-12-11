#!/usr/bin/env python3
"""Report of shadow_oracle.py results: planner avoidance plan vs the wide-search oracle, per box.

    cd sampling_obstacle/analysis
    python shadow_report.py 97 184     -> table on stdout + ../out/analysis/shadow/shadow_L<k>.png
"""
import os
import pickle
import sys

import numpy as np
import yaml
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
MDIR = os.path.join(os.path.dirname(SO), 'map', 'ifac_2026')
OUTD = os.path.join(SO, 'out', 'analysis', 'shadow')
sys.path.insert(0, SO)
from reference_line import ReferenceLine  # noqa: E402

OK = ('mppi', 'best_sample', 'best')


def load_map():
    m = yaml.safe_load(open(os.path.join(MDIR, 'map.yaml')))
    img = np.array(Image.open(os.path.join(MDIR, m['image'])).convert('L'))
    return img, m['resolution'], m['origin'][:2]


def side_at(sd, s_box, d_box, L):
    """side of the box the 1 s plan passes on (+1 left / -1 right of the box centre), None if it does not get there."""
    s, d = sd
    ds = (s - s_box + L / 2) % L - L / 2
    k = np.where(np.abs(ds) < 0.3)[0]
    if k.size == 0:
        return None
    return int(np.sign(np.mean(d[k]) - d_box))


def analyse(L_id):
    R = pickle.load(open(os.path.join(OUTD, f'shadow_L{L_id}.pkl'), 'rb'))
    ref = ReferenceLine(os.path.join(MDIR, 'waypoint.csv'))
    oref = ReferenceLine(os.path.join(MDIR, 'waypoint_raceline.csv'))
    Lr = ref.length
    boxes = []
    for s_o, d_o in R['obstacles']:
        x, y = oref.to_cartesian(s_o, d_o)[:2]
        s_b, d_b = ref.to_frenet(float(x), float(y))
        boxes.append(dict(x=float(x), y=float(y), s=float(s_b), d=float(d_b)))
    rows = []
    for r in R['rec']:
        gaps = [((b['s'] - r['s']) % Lr) for b in boxes]
        bi = int(np.argmin([g if g < 12 else g + 100 for g in gaps]))
        if (r['s'] - boxes[bi]['s']) % Lr < 1.0:            # alongside / just past -> still this box
            pass
        q = dict(t=r['t'], s=r['s'], v=r['v'], box=bi, status=r['status'], ok_pl=r['status'] in OK,
                 J_pl=r['J_pl'], J_plbest=r['J_plbest'], J_or=r.get('J_or'), src=r.get('src_or'),
                 nf_pl=r['n_feas_pl'], nf_or=sum(r['nfeas_or'].values()), lap=None)
        sp, dp = r['sd_pl']
        q['prog_pl'] = (sp[-1] - sp[0]) % Lr
        q['vend_pl'] = float(r['traj_pl'][-1, 3])
        if r.get('J_or') is not None:
            so, do = r['sd_or']
            q['prog_or'] = (so[-1] - so[0]) % Lr
            q['vend_or'] = float(r['traj_or'][-1, 3])
            dd = np.hypot(r['traj_pl'][:, 0] - r['traj_or'][:, 0], r['traj_pl'][:, 1] - r['traj_or'][:, 1])
            q['dxy_mean'], q['dxy_max'] = float(dd.mean()), float(dd.max())
            sides_pl = [side_at(r['sd_pl'], b['s'], b['d'], Lr) for b in boxes]
            sides_or = [side_at(r['sd_or'], b['s'], b['d'], Lr) for b in boxes]
            q['side_diff'] = any(a is not None and b is not None and a != b for a, b in zip(sides_pl, sides_or))
            q['side_pl'], q['side_or'] = sides_pl[bi], sides_or[bi]
        rows.append(q)
    return R, ref, boxes, rows


def fmt(x, nd=2):
    return '-' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{nd}f}'


def table(L_id, R, boxes, rows):
    print(f'\n=== L{L_id}  ({len(rows)} avoid cycles, oracle {np.mean([r["ms"] for r in R["rec"]]):.0f} ms/cycle)')
    hdr = ('box', 'cycles', 'pl not ok', 'or ok when pl not', 'J gap med/p90', 'avg loss med', 'search loss med',
           'side diff', 'dxy mean med / max', 'prog pl-or med (m)', 'vend pl-or med', 'oracle src')
    print(' | '.join(hdr))
    for bi in range(len(boxes)):
        q = [r for r in rows if r['box'] == bi]
        if not q:
            continue
        both = [r for r in q if r['J_or'] is not None]
        gap = np.array([r['J_pl'] - r['J_or'] for r in both if r['ok_pl']])
        avg = np.array([r['J_pl'] - r['J_plbest'] for r in both if r['ok_pl'] and r['J_plbest'] is not None])
        sea = np.array([r['J_plbest'] - r['J_or'] for r in both if r['J_plbest'] is not None])
        notok = [r for r in q if not r['ok_pl']]
        rescue = [r for r in notok if r['J_or'] is not None]
        side = sum(bool(r.get('side_diff')) for r in both)
        dxm = np.array([r['dxy_mean'] for r in both])
        dxx = np.array([r['dxy_max'] for r in both])
        prog = np.array([r['prog_pl'] - r['prog_or'] for r in both])
        vend = np.array([r['vend_pl'] - r['vend_or'] for r in both])
        src = {}
        for r in both:
            src[r['src']] = src.get(r['src'], 0) + 1
        b = boxes[bi]
        print(f"{bi + 1} (s {b['s']:.1f}, d {b['d']:+.2f}) | {len(q)} | {len(notok)} | {len(rescue)} | "
              f"{fmt(np.median(gap) if gap.size else None)} / {fmt(np.percentile(gap, 90) if gap.size else None)} | "
              f"{fmt(np.median(avg) if avg.size else None)} | {fmt(np.median(sea) if sea.size else None)} | "
              f"{side}/{len(both)} | {fmt(np.median(dxm) if dxm.size else None)} / {fmt(dxx.max() if dxx.size else None)} | "
              f"{fmt(np.median(prog) if prog.size else None)} | {fmt(np.median(vend) if vend.size else None)} | {src}")


def figure(L_id, R, ref, boxes, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    img, res, (ox, oy) = load_map()
    rec = R['rec']
    nb = len(boxes)
    fig = plt.figure(figsize=(5.2 * nb, 9.5))
    gs = fig.add_gridspec(2, nb, height_ratios=[1.6, 1])
    for bi, b in enumerate(boxes):
        ax = fig.add_subplot(gs[0, bi])
        H = img.shape[0]
        ax.imshow(img, cmap='gray', origin='upper', extent=(ox, ox + img.shape[1] * res, oy, oy + H * res), vmin=0, vmax=255)
        ax.add_patch(plt.Rectangle((b['x'] - 0.25, b['y'] - 0.25), 0.5, 0.5, color='#c0392b', alpha=0.8))
        idx = [i for i, r in enumerate(rows) if r['box'] == bi]
        if not idx:
            ax.set_title(f'box {bi + 1}: no avoid cycles')
            continue
        car = np.array([[rec[i]['traj_pl'][0, 0], rec[i]['traj_pl'][0, 1]] for i in idx])
        ax.plot(car[:, 0], car[:, 1], '-', color='k', lw=1.2, label='car (planner drives)')
        for j, i in enumerate(idx[::max(1, len(idx) // 8)]):
            r = rec[i]
            ax.plot(r['traj_pl'][:, 0], r['traj_pl'][:, 1], '-', color='#1f77b4', lw=1, alpha=0.8,
                    label='planner 1 s plan' if j == 0 else None)
            if r.get('traj_or') is not None:
                ax.plot(r['traj_or'][:, 0], r['traj_or'][:, 1], '--', color='#ff7f0e', lw=1, alpha=0.9,
                        label='oracle 1 s plan' if j == 0 else None)
        allp = np.vstack([car] + [rec[i]['traj_pl'][:, :2] for i in idx])
        cx, cy = np.mean(allp, axis=0)
        span = max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1]), 3.0) / 2 + 0.6
        ax.set_xlim(cx - span, cx + span)
        ax.set_ylim(cy - span, cy + span)
        ax.set_aspect('equal')
        ax.set_title(f'L{L_id} box {bi + 1}: every ~8th avoid cycle')
        ax.legend(fontsize=7, loc='best')
    ax = fig.add_subplot(gs[1, :])
    t = np.array([r['t'] for r in rows])
    gap = np.array([(r['J_pl'] - r['J_or']) if (r['J_or'] is not None and r['ok_pl']) else np.nan for r in rows])
    sea = np.array([(r['J_plbest'] - r['J_or']) if (r['J_or'] is not None and r['J_plbest'] is not None) else np.nan
                    for r in rows])
    dxm = np.array([r.get('dxy_max', np.nan) for r in rows])
    ax.plot(t, gap, '.', ms=3, color='#1f77b4', label='J planner (applied) - J oracle')
    ax.plot(t, sea, '.', ms=3, color='#2ca02c', label='J planner best sample - J oracle (search loss)')
    bad = np.array([not r['ok_pl'] for r in rows])
    if bad.any():
        ax.plot(t[bad], np.zeros(bad.sum()), 'x', color='#d62728', label='planner status not ok')
    ax.set_xlabel('t [s] (avoid cycles only)')
    ax.set_ylabel('cost difference')
    ax2 = ax.twinx()
    ax2.plot(t, dxm, '.', ms=3, color='#ff7f0e', label='max distance between the two 1 s plans [m]')
    ax2.set_ylabel('m')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc='upper left')
    fig.tight_layout()
    p = os.path.join(OUTD, f'shadow_L{L_id}.png')
    fig.savefig(p, dpi=110)
    print('figure', p)


if __name__ == '__main__':
    for a in sys.argv[1:]:
        R, ref, boxes, rows = analyse(int(a))
        table(int(a), R, boxes, rows)
        figure(int(a), R, ref, boxes, rows)
