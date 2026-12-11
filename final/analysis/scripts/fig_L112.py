"""L112 failure figure (analysis only): zoom on box 2 with the planner run (stops), the checker-driven run and, if solved,
the obstacle OCP; below, lateral position d vs s with the side the mode chose for the planner, and planner / checker cost
at the planner's own states (shadow run)."""
import os  # noqa: E402
_A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # final/analysis
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(_A, 'devplanner')
MAPD = os.path.join(_A, 'map', 'ifac_2026')
OUT = os.path.join(SO, 'out', 'analysis', 'lossdec')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, SO)
from reference_line import ReferenceLine  # noqa: E402
import ast  # noqa: E402
sys.path.insert(0, os.path.join(SO, 'analysis'))
import bench_set_A as B  # noqa: E402

plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 10})
C_PL, C_OR, C_OCP = '#257de0', '#f47230', '#3a3a3a'
INK, INK2, GRID = '#222222', '#666666', '#e6e6e6'
ref = ReferenceLine(os.path.join(MAPD, 'waypoint.csv'), os.path.join(MAPD, 'map'))
oref = ReferenceLine(os.path.join(MAPD, 'waypoint_raceline.csv'))
row = next(r for r in B.load() if int(r['layout']) == 112)
obst = [tuple(map(float, b)) for b in ast.literal_eval(row['obstacles_config'])]


def run_log(tag, t_max=None):
    d = np.load(os.path.join(SO, 'out', 'log', f'out_log_lossdec_{tag}.npy'), allow_pickle=True)
    keep = [r for r in d if t_max is None or r['t'] <= t_max]
    g = lambda k: np.array([r[k] for r in keep])
    return dict(t=g('t'), s=g('s'), d=g('d'), x=g('x'), y=g('y'), v=g('v'),
                info=[str(r['mode_info']) for r in keep], mode=[r['mode'] for r in keep])


PL = run_log('normal_L112_wac', 8.0)
OR = run_log('oracle_L112_wac')
ocp_f = os.path.join(HERE, 'ocp_obs_L112_LRR.npy')   # B1 left, B2 right, B3 right (fastest)
OC = None
if os.path.exists(ocp_f):
    o = np.load(ocp_f, allow_pickle=True).item()
    OC = dict(x=o['x'], y=o['y'], T=o['T_total'], sides=o.get('sides_actual', o.get('sides', '')))
    OC['s'], OC['d'] = np.array([ref.to_frenet(float(a), float(b)) for a, b in zip(OC['x'], OC['y'])]).T


def box_poly(sb, db, w=0.5, l=0.5):
    cx, cy = oref.to_cartesian(sb, db)
    yaw = oref.gyaw[int(round(sb / oref.grid_ds)) % len(oref.gs)]
    c, s_ = np.cos(yaw), np.sin(yaw)
    pts = np.array([[l / 2, w / 2], [-l / 2, w / 2], [-l / 2, -w / 2], [l / 2, -w / 2]])
    return np.column_stack([cx + pts[:, 0] * c - pts[:, 1] * s_, cy + pts[:, 0] * s_ + pts[:, 1] * c])


boxes = [box_poly(b[0], b[1]) for b in obst]
box_sd = [ref.to_frenet(*map(float, oref.to_cartesian(b[0], b[1]))) for b in obst]

# side chosen by the mode for the planner: from mode_info 'left gap' / 'right gap'
side = np.array([1 if i.startswith('left') else (-1 if i.startswith('right') else 0) for i in PL['info']])
k_flip = next(k for k in range(1, len(side)) if side[k - 1] == -1 and side[k] == 1)
k_stop = int(np.argmax((PL['v'] < 0.05) & (PL['t'] > 3)))

fig = plt.figure(figsize=(9.6, 8.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.0, 1.15], hspace=0.28, wspace=0.18)
ax = fig.add_subplot(gs[0, 0])
meta = yaml.safe_load(open(os.path.join(MAPD, 'map.yaml')))
img = np.array(Image.open(os.path.join(MAPD, meta['image'])).convert('L'))
res, ox, oy = meta['resolution'], meta['origin'][0], meta['origin'][1]
H, W = img.shape
ax.imshow(np.where(img < 128, 0.35, 1.0), cmap='gray', vmin=0, vmax=1, extent=[ox, ox + W * res, oy, oy + H * res],
          origin='upper', interpolation='nearest')
if OC is not None:
    ax.plot(OC['x'], OC['y'], color=C_OCP, lw=1.6, ls=(0, (4, 2)), zorder=3, label=f"장애물 OCP ({OC['T']:.2f} s)")
ax.plot(OR['x'], OR['y'], color=C_OR, lw=2, zorder=4, label='검사기 주행 (8.32 s)')
ax.plot(PL['x'], PL['y'], color=C_PL, lw=2, zorder=5, label='플래너 (정지)')
for j, P in enumerate(boxes):
    ax.add_patch(Polygon(P, closed=True, fc='#ec4647', ec='white', lw=1.5, zorder=6))
    ax.annotate(f'B{j + 1}', P.mean(0), xytext=(0, 13), textcoords='offset points', ha='center', fontsize=10,
                fontweight='bold', color=INK, zorder=7)
ax.plot(PL['x'][k_flip], PL['y'][k_flip], 'o', ms=8, mfc='white', mec=C_PL, mew=2, zorder=8)
ax.annotate('쪽 전환\n오른쪽→왼쪽', (PL['x'][k_flip], PL['y'][k_flip]), xytext=(-62, -6), textcoords='offset points',
            fontsize=9, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
ax.plot(PL['x'][k_stop], PL['y'][k_stop], 's', ms=8, color=C_PL, zorder=8)
ax.annotate('정지', (PL['x'][k_stop], PL['y'][k_stop]), xytext=(10, 8), textcoords='offset points', fontsize=9, color=INK)
cx = np.r_[PL['x'][PL['s'] > 6], boxes[1][:, 0]]; cy = np.r_[PL['y'][PL['s'] > 6], boxes[1][:, 1]]
ax.set_xlim(cx.min() - 1.0, cx.max() + 1.0); ax.set_ylim(cy.min() - 1.0, cy.max() + 0.8)
ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values():
    sp.set_visible(False)
ax.legend(loc='lower left', fontsize=8.5, framealpha=0.95)
ax.set_title('(a) B2 주변 경로', loc='left', fontsize=10.5)

# (b) whole layout, small
ax0 = fig.add_subplot(gs[0, 1])
ax0.imshow(np.where(img < 128, 0.35, 1.0), cmap='gray', vmin=0, vmax=1, extent=[ox, ox + W * res, oy, oy + H * res],
           origin='upper', interpolation='nearest')
if OC is not None:
    ax0.plot(OC['x'], OC['y'], color=C_OCP, lw=1.3, ls=(0, (4, 2)), zorder=3)
ax0.plot(OR['x'], OR['y'], color=C_OR, lw=1.6, zorder=4)
ax0.plot(PL['x'], PL['y'], color=C_PL, lw=1.8, zorder=5)
for j, P in enumerate(boxes):
    ax0.add_patch(Polygon(P, closed=True, fc='#ec4647', ec='white', lw=1, zorder=6))
    ax0.annotate(f'B{j + 1}', P.mean(0), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=9, color=INK)
ax0.plot(ref.gx[0], ref.gy[0], marker='>', ms=8, color=INK, zorder=8)
ax0.annotate('출발', (ref.gx[0], ref.gy[0]), xytext=(8, -12), textcoords='offset points', fontsize=9)
allx = np.r_[ref.gx]; ally = np.r_[ref.gy]
ax0.set_xlim(allx.min() - 0.9, allx.max() + 0.9); ax0.set_ylim(ally.min() - 0.9, ally.max() + 1.6)
ax0.set_aspect('equal'); ax0.set_xticks([]); ax0.set_yticks([])
for sp in ax0.spines.values():
    sp.set_visible(False)
ax0.set_title('(b) L112 배치 전체', loc='left', fontsize=10.5)

# (c) lateral position vs s, mode side shaded
ax1 = fig.add_subplot(gs[1, 0])
s_lo, s_hi = 5.0, 16.0
sel = (PL['s'] >= s_lo) & (PL['s'] <= s_hi)
wr, wl = np.array([ref.d_bounds(s) for s in np.linspace(s_lo, s_hi, 200)]).T
sg = np.linspace(s_lo, s_hi, 200)
ax1.fill_between(sg, wl, wl + 0.3, color='#bbbbbb', lw=0); ax1.fill_between(sg, wr - 0.3, wr, color='#bbbbbb', lw=0)
sb, db = box_sd[1]
ax1.add_patch(plt.Rectangle((sb - 0.25, db - 0.25), 0.5, 0.5, fc='#ec4647', ec='white', zorder=5))
ax1.annotate('B2', (sb, db + 0.3), ha='center', fontsize=9, fontweight='bold')
if OC is not None:
    m = (OC['s'] >= s_lo) & (OC['s'] <= s_hi)
    ax1.plot(OC['s'][m], OC['d'][m], color=C_OCP, lw=1.4, ls=(0, (4, 2)))
m = (OR['s'] >= s_lo) & (OR['s'] <= s_hi)
ax1.plot(OR['s'][m], OR['d'][m], color=C_OR, lw=2)
ax1.plot(PL['s'][sel], PL['d'][sel], color=C_PL, lw=2)
ax1.axvline(PL['s'][k_flip], color=C_PL, lw=0.9, ls=':')
ax1.annotate(f"쪽 전환 s {PL['s'][k_flip]:.1f}\n(박스까지 {sb - 0.25 - PL['s'][k_flip]:.1f} m)", (PL['s'][k_flip], -0.95),
             xytext=(-6, 0), textcoords='offset points', ha='right', fontsize=8.5, color=INK)
ax1.set_xlim(s_lo, s_hi); ax1.set_ylim(min(wr.min(), -1.1) - 0.1, max(wl.max(), 1.1) + 0.1)
ax1.set_xlabel('레퍼런스 라인 위치 s [m]'); ax1.set_ylabel('횡위치 d [m] (왼쪽 +)')
ax1.grid(color=GRID, lw=0.6); ax1.set_title('(c) 횡위치 (회색 = 레퍼런스 라인 법선 방향의 벽)', loc='left', fontsize=10.5)

# (d) cost at the planner's states: planner output vs checker best (shadow)
ax2 = fig.add_subplot(gs[1, 1])
S = pickle.load(open(os.path.join(HERE, 'lossdec_shadow_L112_wac.pkl'), 'rb'))['shadow']
ts = np.array([q['t'] for q in S]); Jp = np.array([q['J_pl'] for q in S]); Jo = np.array([q['J_or'] for q in S])
ax2.plot(ts, Jp, color=C_PL, lw=2, label='플래너 출력')
ax2.plot(ts, Jo, color=C_OR, lw=2, label='검사기 최선 (같은 상태)')
ax2.axvline(PL['t'][k_flip], color=C_PL, lw=0.9, ls=':')
ax2.axvline(PL['t'][k_stop], color=INK2, lw=0.9, ls='--')
ax2.annotate('쪽 전환', (PL['t'][k_flip], 46), xytext=(-4, 0), textcoords='offset points', ha='right', fontsize=8.5)
ax2.annotate('정지', (PL['t'][k_stop], 46), xytext=(4, 0), textcoords='offset points', fontsize=8.5)
ax2.set_xlabel('시간 t [s]'); ax2.set_ylabel('비용 J (낮을수록 좋음)')
ax2.grid(color=GRID, lw=0.6); ax2.legend(loc='upper left', fontsize=8.5)
ax2.set_title('(d) 플래너 상태에서 비교한 비용', loc='left', fontsize=10.5)
fig.suptitle('부산 L112: 플래너가 B2 앞에서 멈춘 배치', x=0.02, ha='left', fontsize=12)
f = os.path.join(OUT, 'L112_failure.png'); fig.savefig(f, dpi=160, bbox_inches='tight'); plt.close(fig)
print(f)
