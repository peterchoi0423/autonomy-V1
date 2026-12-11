"""L112, t 2.8 s: the planner's waypoint path around B2 (analysis only, no planner change).
(a) lateral position d(s): waypoint vs x08 nominal line vs obstacle OCP, B2 extent; (b) curvature: the planner's
numerical value (unwrapped heading gradient, as wpsimple._make_path) vs least-squares circle fits over +-0.25 m and
+-0.5 m, and the reference line; (c) speed: the planner's bound vs curvature limits from each curvature, x08 nominal
speed and OCP speed."""
import os  # noqa: E402
_A = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # final/analysis
import ast
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.join(_A, 'devplanner')
MAPD = os.path.join(_A, 'map', 'ifac_2026')
sys.path.insert(0, SO)
sys.path.insert(0, os.path.join(SO, 'analysis'))
from reference_line import ReferenceLine  # noqa: E402
import bench_set_A as B  # noqa: E402

plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 9.5})
C_WP, C_OCP, C_LINE = '#257de0', '#f47230', '#8a8a8a'
C_FIT1, C_FIT2 = '#1b1b1b', '#7a4fd0'
INK2, GRID = '#555555', '#e6e6e6'
T_PICK = float(sys.argv[1]) if len(sys.argv) > 1 else 2.8

ref = ReferenceLine(os.path.join(MAPD, 'waypoint.csv'), os.path.join(MAPD, 'map'))
oref = ReferenceLine(os.path.join(MAPD, 'waypoint_raceline.csv'))
nl = os.path.join(MAPD, 'waypoint_nominal_x08.csv')
rn = ReferenceLine(nl)
dn = np.loadtxt(nl, delimiter=';', comments='#')
vpn = np.interp(rn.gs, dn[:, 0] * rn.length / dn[-1, 0], dn[:, 5])
a_lat = float(np.percentile(vpn ** 2 * np.abs(rn.gkappa), 99))

# waypoint path recorded by the shadow run at the cycle nearest T_PICK
D = pickle.load(open(os.path.join(HERE, 'lossdec_shadow_L112_wac_frames.pkl'), 'rb'))
S = D['shadow']
r = S[int(np.argmin([abs(x['t'] - T_PICK) for x in S]))]
wx, wy, vlim = (np.asarray(a, float) for a in r['wp'])
sw, dw = np.array([ref.to_frenet(float(a), float(b)) for a, b in zip(wx, wy)]).T
sw = np.unwrap(sw * 2 * np.pi / ref.length) * ref.length / (2 * np.pi)

# x08 nominal line and speed in the reference frame
sn, dnl = np.array([ref.to_frenet(float(a), float(b)) for a, b in zip(rn.gx, rn.gy)]).T
o_ = np.argsort(sn)
sn, dnl, vn, kn = sn[o_], dnl[o_], vpn[o_], rn.gkappa[o_]

# obstacle OCP (B1 left, B2 right, B3 right)
o = np.load(os.path.join(HERE, 'ocp_obs_L112_LRR.npy'), allow_pickle=True).item()
so, do = np.array([ref.to_frenet(float(a), float(b)) for a, b in zip(o['x'], o['y'])]).T
vo = o['X'][2]

# B2 corners in the reference frame
obst = [tuple(map(float, b)) for b in ast.literal_eval(next(x for x in B.load() if int(x['layout']) == 112)['obstacles_config'])]


def box_sd(sb, db, w=0.5, l=0.5):
    cx, cy = oref.to_cartesian(sb, db)
    yaw = oref.gyaw[int(round(sb / oref.grid_ds)) % len(oref.gs)]
    c, s_ = np.cos(yaw), np.sin(yaw)
    pts = np.array([[l / 2, w / 2], [-l / 2, w / 2], [-l / 2, -w / 2], [l / 2, -w / 2]])
    xy = np.column_stack([cx + pts[:, 0] * c - pts[:, 1] * s_, cy + pts[:, 0] * s_ + pts[:, 1] * c])
    return np.array([ref.to_frenet(float(a), float(b)) for a, b in xy])


b2 = box_sd(*obst[1][:2])

# curvature: the planner's numerical value
hx = np.unwrap(np.arctan2(np.gradient(wy), np.gradient(wx)))
k_num = np.gradient(hx) / np.maximum(np.hypot(np.gradient(wx), np.gradient(wy)), 1e-4)


def k_circle(half_m):
    """signed curvature of the least-squares circle through the points within +-half_m of arc length."""
    sarc = np.r_[0, np.cumsum(np.hypot(np.diff(wx), np.diff(wy)))]
    k = np.full(len(wx), np.nan)
    for i in range(len(wx)):
        m = np.abs(sarc - sarc[i]) <= half_m
        if m.sum() < 5 or sarc[i] < half_m or sarc[i] > sarc[-1] - half_m:
            continue
        x, y = wx[m] - wx[i], wy[m] - wy[i]
        A = np.column_stack([x, y, np.ones_like(x)])
        cx, cy, c = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)[0]
        cx, cy = cx / 2, cy / 2
        R = np.sqrt(c + cx ** 2 + cy ** 2)
        tx, ty = np.gradient(wx)[i], np.gradient(wy)[i]
        sign = np.sign(tx * cy - ty * cx)                  # centre on the left of the heading -> positive
        k[i] = sign / R
    return k


k1, k2 = k_circle(0.25), k_circle(0.5)
k_ref = np.interp(np.mod(sw, ref.length), np.r_[ref.gs, ref.length], np.r_[ref.gkappa, ref.gkappa[0]])

lo, hi = 8.5, 14.0
m = (sw >= lo) & (sw <= hi)
mm = (sn >= lo) & (sn <= hi)
fig, ax = plt.subplots(3, 1, figsize=(8.0, 8.2), sharex=True, gridspec_kw=dict(height_ratios=[1.0, 1.15, 1.0]))
for a in ax:
    a.grid(True, color=GRID, lw=0.6)
    a.set_axisbelow(True)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
    a.axvspan(b2[:, 0].min(), b2[:, 0].max(), color='#d62728', alpha=0.08, lw=0)

# (a) lateral position
a = ax[0]
mm = (sn >= lo) & (sn <= hi)
a.plot(sn[mm], dnl[mm], color=C_LINE, lw=1.4, ls='--', label='x08 노미널 라인')
mo = (so >= lo) & (so <= hi)
a.plot(so[mo], do[mo], color=C_OCP, lw=1.8, label='장애물 최소 시간 해 (오른쪽 통과)')
a.plot(sw[m], dw[m], color=C_WP, lw=2.0, label=f'경유점 (t {r["t"]:.2f} s, 오른쪽)')
a.fill_between([b2[:, 0].min(), b2[:, 0].max()], b2[:, 1].min(), b2[:, 1].max(), color='#d62728', alpha=0.35, lw=0)
a.text(b2[:, 0].mean(), b2[:, 1].max() + 0.02, 'B2', ha='center', va='bottom', color='#a01d1d', fontsize=9)
a.set_ylabel('횡위치 d [m]\n(+ 왼쪽)')
a.set_ylim(-0.3, max(0.75, b2[:, 1].max() + 0.12))
a.legend(loc='upper left', fontsize=8.3, frameon=False)
a.set_title('(a) 횡위치: 세로축을 확대해서 그림 (가로 5.5 m, 세로 약 1 m)', loc='left', fontsize=9.5)

# (b) curvature
a = ax[1]
a.plot(sw[m], k_ref[m], color=C_LINE, lw=1.4, ls='--', label='레퍼런스 라인')
a.plot(sn[mm], kn[mm], color='#2ca02c', lw=1.3, ls=':', label='x08 노미널 라인')
a.plot(sw[m], k_num[m], color=C_WP, lw=2.0, label='플래너 계산값 (방향각 수치 미분, 5 cm)')
a.plot(sw[m], k1[m], color=C_FIT1, lw=1.2, label='원 맞춤 ±0.25 m')
a.plot(sw[m], k2[m], color=C_FIT2, lw=1.2, ls='-.', label='원 맞춤 ±0.5 m')
a.axhline(0, color='#bbbbbb', lw=0.8)
a.set_ylabel('곡률 [1/m]\n(+ 왼쪽으로 굽음)')
a.legend(loc='upper left', fontsize=8.3, frameon=False, ncol=2)
a.set_title('(b) 경유점 곡률', loc='left', fontsize=9.5)

# (c) speed
a = ax[2]
vk = lambda k: np.sqrt(a_lat / np.maximum(np.abs(k), 1e-3))
a.plot(sn[mm], vn[mm], color=C_LINE, lw=1.4, ls='--', label='x08 노미널 속도')
a.plot(so[mo], vo[mo], color=C_OCP, lw=1.8, label='최소 시간 해 속도')
a.plot(sw[m], np.minimum(vk(k1[m]), 12), color=C_FIT1, lw=1.0, alpha=0.8, label=f'√(a_lat/|κ|), 원 맞춤 ±0.25 m (a_lat {a_lat:.2f})')
a.plot(sw[m], vlim[m], color=C_WP, lw=2.0, label='플래너 속도 상한 (경유점)')
a.set_ylim(2.5, 9.5)
a.set_ylabel('속도 [m/s]')
a.set_xlabel('레퍼런스 라인 진행 거리 s [m]')
a.legend(loc='upper left', fontsize=8.3, frameon=False, ncol=2)
a.set_title('(c) 속도 상한', loc='left', fontsize=9.5)

fig.suptitle(f'부산 L112, t {r["t"]:.2f} s 경유점의 B2 주변 (붉은 띠 = B2 구간)', x=0.02, ha='left', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97))
out = os.path.join(SO, 'out', 'analysis', 'lossdec', f'L112_wp_curvature_t{r["t"]:.2f}.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(out)
for q in (9.4, 10.6, 11.2, 11.5, 12.1, 12.4, 13.3):
    i = int(np.argmin(np.abs(sw - q)))
    j = int(np.argmin(np.abs(sn - sw[i])))
    print(f's {sw[i]:5.2f} d {dw[i]:+.3f} | x08 {kn[j]:+.3f} | k num {k_num[i]:+.3f} fit25 {k1[i]:+.3f} fit50 {k2[i]:+.3f} ref {k_ref[i]:+.3f}'
          f' | vlim {vlim[i]:.2f}')
