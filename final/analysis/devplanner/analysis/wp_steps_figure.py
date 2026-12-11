#!/usr/bin/env python3
"""Explainer figure of the waypoint avoid nominal (wpnom.py) in the nominal-line frame (s along the line from the car,
d = lateral offset, left +), with the values wpnom actually had at two moments (plot_wpnom.py output):
  L119 t 11.20 s (normal case) and L154 t 7.60 s (ramp latched at 0.3 m from a partial first view).
-> out/analysis/wp_steps.png
"""
import os

import numpy as np

SO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2 = '#191919', '#666666'
C_WP, C_OBS, C_CAP = '#257de0', '#dc3c3d', '#f47230'
CASES = [dict(name='L119, t = 11.20 s (정상)', v=2.90, d_car=-0.03, d_start=-0.03, d_hold=0.22, sa=0.07, sb=2.93,
              so=4.12, se=6.82, obs=(3.23, 3.82, -0.63, -0.03), vprof=6.3, left=True),
         dict(name='L154, t = 7.60 s (문제: 처음 본 순간 이동 길이가 0.3 m로 고정)', v=1.75, d_car=-0.13, d_start=-0.03,
              d_hold=0.32, sa=3.57, sb=3.87, so=4.88, se=5.38, obs=(4.08, 4.58, -0.42, 0.06), vprof=4.0, left=True)]


def quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u ** 2)


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    fig, axs = plt.subplots(2, 2, figsize=(17, 10), facecolor='white', gridspec_kw=dict(height_ratios=[2.2, 1]),
                            sharex='col')
    for col, c in enumerate(CASES):
        ax, ax2 = axs[0, col], axs[1, col]
        s = np.linspace(0, c['se'] + 1.5, 600)
        L = c['sb'] - c['sa']
        Lo = c['se'] - c['so']
        d = np.where(s < c['sa'], c['d_start'],
                     np.where(s < c['sb'], c['d_start'] + (c['d_hold'] - c['d_start']) * quintic((s - c['sa']) / L),
                              np.where(s < c['so'], c['d_hold'], c['d_hold'] * (1 - quintic((s - c['so']) / Lo)))))
        o0, o1, od0, od1 = c['obs']
        ax.add_patch(plt.Rectangle((o0, od0), o1 - o0, od1 - od0, fc=C_OBS, alpha=0.2, ec=C_OBS, lw=1.2, ls='--'))
        ax.text((o0 + o1) / 2, od0 - 0.04, '추정 장애물\n(o_s0..o_s1, o_d0..o_d1)', ha='center', va='top', fontsize=9, color=C_OBS)
        ax.axhline(0, color=INK2, lw=1, alpha=0.6)
        ax.text(s[-1], 0.02, '노미널 라인 (d = 0)', ha='right', va='bottom', fontsize=9, color=INK2)
        ax.plot(s, d, color=C_WP, lw=2.6, label='waypoint 횡위치 d(s)')
        # car
        ax.add_patch(plt.Rectangle((-0.29, c['d_car'] - 0.155), 0.58, 0.31, fc=C_WP, alpha=0.25, ec=INK, lw=0.8))
        ax.text(0, c['d_car'] - 0.2, f"차 (s = 0)\nd_car {c['d_car']:+.2f}", ha='center', va='top', fontsize=9, color=INK)
        # need offset
        ax.annotate('', xy=((o0 + o1) / 2, c['d_hold']), xytext=((o0 + o1) / 2, od1),
                    arrowprops=dict(arrowstyle='<->', color=INK, lw=1))
        ax.text(o1 + 0.08, (c['d_hold'] + od1) / 2, 'need 0.255 m\n(반폭 0.155 + 0.05 + 여유 0.05)',
                fontsize=8.5, color=INK, va='center')
        ax.axhline(c['d_hold'], color=C_WP, lw=0.8, ls=':', alpha=0.8)
        ax.text(s[-1], c['d_hold'] + 0.02, f"d_hold {c['d_hold']:+.2f}", ha='right', va='bottom', fontsize=9, color=C_WP)
        ax.axhline(c['d_start'], xmax=0.25, color=C_WP, lw=0.8, ls=':', alpha=0.8)
        # stations
        y_top = max(c['d_hold'], od1) + 0.32
        for i, (x, lab) in enumerate(((c['sa'], 's_a 이동 시작'), (c['sb'], 's_b 이동 완료'),
                                      (c['so'], 's_out_start 복귀 시작'), (c['se'], 's_out_end 복귀 완료'))):
            ax.axvline(x, color=INK2, lw=0.7, ls='--')
            ax.text(x, y_top + 0.13 * (i % 2), f"{lab} {x:.2f} m", ha='center', va='bottom', fontsize=8.5, color=INK,
                    bbox=dict(fc='white', ec='none', alpha=0.85, pad=1))
        ax.annotate('', xy=(c['sb'], c['d_start'] - 0.12), xytext=(c['sa'], c['d_start'] - 0.12),
                    arrowprops=dict(arrowstyle='<->', color=C_WP, lw=1.2))
        ax.text((c['sa'] + c['sb']) / 2, c['d_start'] - 0.16, f"L = s_b - s_a = {L:.2f} m", ha='center', va='top',
                fontsize=9, color=C_WP)
        ax.annotate('', xy=(c['sb'] + 0.05, c['d_hold']), xytext=(c['sb'] + 0.05, c['d_start']),
                    arrowprops=dict(arrowstyle='<->', color=C_WP, lw=1.2))
        ax.text(c['sb'] - 0.12, c['d_hold'] + 0.06, f"Δd = |d_hold - d_start| = {abs(c['d_hold'] - c['d_start']):.2f} m →",
                fontsize=9, color=C_WP, va='bottom', ha='right', bbox=dict(fc='white', ec='none', alpha=0.85, pad=1))
        ax.annotate('', xy=(o0, od0 - 0.33), xytext=(c['sb'], od0 - 0.33), arrowprops=dict(arrowstyle='<->', color=INK2, lw=0.8))
        ax.text((o0 + c['sb']) / 2, od0 - 0.36, '0.30 m\n(차 반길이)', ha='center', va='top', fontsize=8, color=INK2)
        ax.set_ylim(min(od0, c['d_start']) - 0.6, y_top + 0.45)
        ax.set_ylabel('d [m] (노미널 라인에서 옆, 왼쪽 +)', color=INK2)
        ax.set_title(c['name'], fontsize=12, color=INK, loc='left')
        ax.tick_params(colors=INK2, labelsize=8)
        # speed
        vcap = np.sqrt(7.0 * L ** 2 / (5.77 * abs(c['d_hold'] - c['d_start'])))
        vl = np.where((s >= c['sa'] - 0.5) & (s <= c['sb']), min(c['vprof'], vcap), c['vprof'])
        for k in range(len(s) - 2, -1, -1):
            vl[k] = min(vl[k], np.sqrt(vl[k + 1] ** 2 + 2 * 6.0 * (s[k + 1] - s[k])))
        ax2.plot(s, np.full_like(s, c['vprof']), color=INK2, lw=1, ls='--', label='노미널 라인 속도 프로파일 (그림에서는 일정값으로 단순화)')
        ax2.plot(s, vl, color=C_CAP, lw=2.2, label='waypoint 속도 목표')
        ax2.axvspan(c['sa'] - 0.5, c['sb'], color=C_CAP, alpha=0.08)
        ax2.text(c['sa'] - 0.55, c['vprof'] * 1.18,
                 f"이동 구간(색 영역) 속도 상한 v_cap = √(7·L² / (5.77·Δd)) = {vcap:.2f} m/s", ha='left', va='bottom',
                 fontsize=9, color=C_CAP)
        ax2.axhline(c['v'], color=C_WP, lw=0.8, ls=':')
        ax2.text(0.05, c['v'] + 0.1, f"현재 속도 {c['v']:.2f}", fontsize=8.5, color=C_WP)
        ax2.set_ylim(0, c['vprof'] * 1.35)
        ax2.set_xlabel('s [m] (노미널 라인을 따라 차로부터 거리)', color=INK2)
        ax2.set_ylabel('속도 [m/s]', color=INK2)
        ax2.tick_params(colors=INK2, labelsize=8)
        ax2.legend(loc='lower left', fontsize=8.5, framealpha=0.9)
    fig.suptitle('waypoint 노미널 (wpnom.py): 노미널 라인 좌표에서 본 생성 과정. 위 = 횡위치 d(s), 아래 = 속도 목표',
                 fontsize=13, color=INK, x=0.01, ha='left')
    fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.07, wspace=0.12, hspace=0.08)
    out = os.path.join(SO, 'out', 'analysis', 'wp_steps.png')
    fig.savefig(out, dpi=100)
    print('saved', out)


if __name__ == '__main__':
    main()
