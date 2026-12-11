#!/usr/bin/env python3
"""Report section 3 (고찰) analysis: L97 lap-time loss and cost alignment, L112 failure, report figures 1 and 2.

    cd final
    python analysis/run_analysis.py            # all steps, one at a time; finished steps (log ends 'rc=0') are skipped
    python analysis/run_analysis.py --list     # steps, their commands and the report numbers they print
    python analysis/run_analysis.py --only oracle_L97 align_L97

What runs (all analysis only; nothing here is part of the evaluation of eval/):
  devplanner/  the development planner the analysis was made with (static setting `wac` = final planner without
               the overtaking parts F, R, G; same cost, constraints, sampling and waypoint rules as final/planner)
  map/ifac_2026, others/docs/ifac_set_A_layouts.csv   busan map and set A layouts in that planner's format
  scripts/     the analysis scripts (checker = same model / cost / constraints / 4-block input, ~70k samples per
               cycle; obstacle OCP = CasADi + IPOPT with the boxes, standing start, slip <= 10 deg, 5 cm clearance;
               uses ../raceline/make_raceline.py of this repository)
Outputs: analysis/logs/<step>.log (the numbers), analysis/figs/ (report figures), intermediate .npy / .pkl in scripts/.
Needs casadi, scipy, matplotlib, pillow in addition to the evaluation environment. Long: the checker drives full laps
with ~70k samples per cycle (hours in total on a laptop).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

A = os.path.dirname(os.path.abspath(__file__))
SC = os.path.join(A, 'scripts')
DA = os.path.join(A, 'devplanner', 'analysis')
LOGS = os.path.join(A, 'logs')
FIGS = os.path.join(A, 'figs')
WAC = dict(VARIANT='x08_wpsfg2vw4wac')          # static setting of the final planner
NOSLIP = dict(ALPHA0_DEG='1e6')                 # slip cost off
SLIP10 = dict(SLIP_HARD='10', ALPHA0_DEG='1e6')  # slip <= 10 deg as a hard constraint instead of the cost

# (name, cwd, env, argv, report numbers printed)
STEPS = [
    ('ocp_free_ds01', SC, {}, ['ocp_standing.py', '0.1', '1.0'], 'empty-track OCP (initial guess for the obstacle OCP)'),
    ('ocp_free_ds005', SC, {}, ['ocp_standing.py', '0.05', '1.0'], 'table 5: empty-track minimum time 7.05 s'),
    ('ocp_obs_L97', SC, {}, ['ocp_obs.py', '97'], 'table 5: obstacle minimum time 7.19 s'),
    ('ocp_obs_L112', SC, dict(SIDES='LRL,LRR'), ['ocp_obs.py', '112'], 'figure 2: obstacle OCP of L112 (B1 left, B2 right)'),
    # L97: laps ('first lap') and cost alignment along the obstacle OCP
    ('oracle_L97', SC, dict(**WAC, ALIGN_TAG='_wac'), ['lossdec.py', 'oracle', '97'], 'tables 5/6: checker 9.00 s'),
    ('planner_L97_align', SC, dict(**WAC, ALIGN_DT='0.025', ALIGN_T0='0.1', ALIGN_TAG='_wac_dt025'),
     ['lossdec.py', 'normal', '97'], 'tables 5/6: planner 9.35 s; cost alignment (see align_L97)'),
    ('oracle_L97_noslip', SC, dict(**WAC, **NOSLIP, ALIGN_TAG='_wac_noslip'), ['lossdec.py', 'oracle', '97'],
     'table 6: slip term removed, checker 8.10 s'),
    ('planner_L97_noslip', SC, dict(**WAC, **NOSLIP, ALIGN_TAG='_wac_noslip'), ['lossdec.py', 'normal', '97'],
     'table 6: slip term removed, planner 9.88 s'),
    ('oracle_L97_slip10', SC, dict(**WAC, **SLIP10, ALIGN_TAG='_wac_slip10'), ['lossdec.py', 'oracle', '97'],
     'table 6: slip <= 10 deg, checker 9.03 s'),
    ('planner_L97_slip10', SC, dict(**WAC, **SLIP10, ALIGN_TAG='_wac_slip10'), ['lossdec.py', 'normal', '97'],
     'table 6: slip <= 10 deg, planner 9.65 s; alignment 13 % (see align_L97)'),
    ('oracle_L97_sqp', SC, dict(**WAC, SQP_REFINE='1', ALIGN_TAG='_wac_sqp'), ['lossdec.py', 'oracle', '97'],
     'tables 5/6: checker + SQP 8.72 s; SQP lowered the cost in 293 of 345 cycles'),
    ('oracle_L97_slip10_sqp', SC, dict(**WAC, **SLIP10, SQP_REFINE='1', ALIGN_TAG='_wac_slip10_sqp'),
     ['lossdec.py', 'oracle', '97'], 'table 6: slip <= 10 deg + SQP, checker 8.70 s'),
    ('planner_L97_slip10_sqp', SC, dict(**WAC, **SLIP10, SQP_REFINE='1', ALIGN_TAG='_wac_slip10_sqp'),
     ['lossdec.py', 'normal', '97'], 'section 3.1: 15 OCP states, 2 with a feasible candidate near the OCP'),
] + [
    (f'planner_sqp_it{m}_L97', SC, dict(**WAC, SQP_MAXIT=str(m), NO_ALIGN='1', ALIGN_TAG=f'_wac_plsqp_it{m}'),
     ['lossdec.py', 'plsqp', '97'], f'table 6: planner + SQP {m} iterations') for m in (1, 3, 10)
] + [
    ('planner_sqp_slip10_it10_L97', SC, dict(**WAC, **SLIP10, SQP_MAXIT='10', NO_ALIGN='1',
                                             ALIGN_TAG='_wac_plsqp_slip10_it10'),
     ['lossdec.py', 'plsqp', '97'], 'table 6: slip <= 10 deg + SQP, planner 9.65 s'),
    ('align_L97', SC, {}, ['align_sum.py', 'lossdec_normal_L97_wac_dt025.pkl', 'lossdec_normal_L97_wac_slip10.pkl'],
     'section 3.1: 195 states, OCP farther in 99 %, costlier in 82 % (slip term); 13 % with slip <= 10 deg'),
    ('shadow_L97', DA, {}, ['shadow_oracle.py', '--layout', '97', '--variant', WAC['VARIANT']],
     'section 3.1: checker at the planner states of L97'),
    ('shadow_L97_report', DA, {}, ['shadow_report.py', '97'], 'section 3.1: no cycle with a different passing side'),
    # L112
    ('planner_L112', SC, dict(**WAC, NO_ALIGN='1', WPLOG='1', ALIGN_TAG='_wac'), ['lossdec.py', 'normal', '112'],
     'section 3.2: planner stops in front of B2 (no collision)'),
    ('facts_L112', SC, {}, ['facts_L112.py'], 'table 7: B2 first seen 2.35 s; side switch 3.60 s at 2.2 m; '
                                             '656 blocked side changes (clearance -2.5 cm); 160 valid samples at the stop'),
    ('oracle_L112', SC, dict(**WAC, NO_ALIGN='1', WPLOG='1', ALIGN_TAG='_wac'), ['lossdec.py', 'oracle', '112'],
     'section 3.2: checker passes B2 on the right, lap 8.32 s'),
    ('shadow_L112', SC, dict(**WAC, NO_ALIGN='1', SH_T0='1.5', SH_T1='5.0', ALIGN_TAG='_wac'),
     ['lossdec.py', 'shadow', '112'], 'table 7: checker at the planner states (cost ~4.5 vs 10.5-17 from ~3.1 s)'),
    ('shadow_L112_frames', SC, dict(**WAC, NO_ALIGN='1', WPLOG='1', SH_T0='1.8', SH_T1='5.3', ALIGN_TAG='_wac_frames'),
     ['lossdec.py', 'shadow', '112'], 'figure 2 input, table 7 (side choice, waypoint check)'),
    ('shadow_L112_samples', SC, dict(**WAC, NO_ALIGN='1', SH_SAMPLES='1', SH_T0='2.3', SH_T1='3.7',
                                     ALIGN_TAG='_wac_samples'),
     ['lossdec.py', 'shadow', '112'], 'input of side_samples_L112'),
    ('side_samples_L112', SC, {}, ['side_samples.py'], 'table 7: left weight 0.22 -> 0.52 -> 0.95, best J per side'),
    ('shadow_L112_terms', SC, dict(**WAC, NO_ALIGN='1', SH_TERMS='1', SH_T0='2.3', SH_T1='3.7', ALIGN_TAG='_wac_terms'),
     ['lossdec.py', 'shadow', '112'], 'input of terms_L112'),
    ('terms_L112', SC, {}, ['term_sum.py'], 'section 3.2: 36 cycles, right - left v_end +4.03, v +1.27, slip +0.85, '
                                           'ey -0.27, chi -0.18'),
    ('fig1_L112', SC, {}, ['fig_L112.py'], 'figure 1 (L112_failure.png -> figs/L112_compact.png)'),
    ('fig2_L112_curvature', SC, {}, ['fig_wp_curv.py', '2.8'], 'figure 2: waypoint curvature 0.31 / circle fit 0.30, '
                                                              'speed bound 3.7-4.0 m/s'),
    # overtake collisions of the final evaluation (reads final/out/log/ of the overtake runs; seconds)
    ('facts_overtake', SC, {}, ['facts_overtake.py'], 'section 3.3: Berlin / Long L26 start 2, switch into follow '
                                                      '(time, lead, centre distance, speed difference, cycles '
                                                      'without a valid sample, lateral offset)'),
]


def finished(name):
    p = os.path.join(LOGS, name + '.log')
    if not os.path.exists(p):
        return False
    with open(p, encoding='utf-8', errors='replace') as f:
        return f.read().rstrip().endswith('rc=0')


def collect_figs():
    """report figures -> analysis/figs/"""
    from PIL import Image
    src = os.path.join(A, 'devplanner', 'out', 'analysis', 'lossdec')
    os.makedirs(FIGS, exist_ok=True)
    f1 = os.path.join(src, 'L112_failure.png')
    if os.path.exists(f1):      # figure 1 of the report: the zoom on B2 and the d(s) panel side by side
        im = Image.open(f1).convert('RGB')
        a, c = im.crop((165, 150, 700, 615)), im.crop((80, 740, 700, 1262))
        H = max(a.height, c.height)
        out = Image.new('RGB', (a.width + c.width + 30, H), 'white')
        out.paste(a, (0, (H - a.height) // 2))
        out.paste(c, (a.width + 30, 0))
        out.save(os.path.join(FIGS, 'L112_compact.png'))
    f2 = os.path.join(src, 'L112_wp_curvature_t2.80.png')
    if os.path.exists(f2):
        shutil.copy(f2, FIGS)
    print('figures ->', FIGS, sorted(os.listdir(FIGS)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--only', nargs='*', help='step names')
    ap.add_argument('--force', action='store_true', help='rerun finished steps too')
    a = ap.parse_args()
    steps = [s for s in STEPS if not a.only or s[0] in a.only]
    if a.list:
        for name, cwd, env, argv, what in steps:
            e = ' '.join(f'{k}={v}' for k, v in env.items())
            print(f'{name:28s} ({os.path.relpath(cwd, A)}) {e} python {" ".join(argv)}\n{"":28s} -> {what}')
        return
    os.makedirs(LOGS, exist_ok=True)
    t0 = time.time()
    for name, cwd, env, argv, what in steps:
        if finished(name) and not a.force:
            print(f'[skip] {name} (finished)')
            continue
        print(f'[{time.strftime("%H:%M:%S")}] {name}: {what}', flush=True)
        with open(os.path.join(LOGS, name + '.log'), 'w', encoding='utf-8') as f:
            f.write(f'# {name}: {" ".join(f"{k}={v}" for k, v in env.items())} python {" ".join(argv)}\n# {what}\n')
            f.flush()
            r = subprocess.run([sys.executable, *argv], cwd=cwd, env=dict(os.environ, **env, MPLBACKEND='Agg'),
                               stdout=f, stderr=subprocess.STDOUT)
            f.write(f'\nrc={r.returncode}\n')
        if r.returncode:
            raise SystemExit(f'{name} failed (rc {r.returncode}), see analysis/logs/{name}.log')
    collect_figs()
    print(f'analysis done in {(time.time() - t0) / 60:.1f} min -> analysis/logs/, analysis/figs/')


if __name__ == '__main__':
    main()
