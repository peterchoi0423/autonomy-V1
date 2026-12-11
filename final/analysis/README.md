# Report section 3 analysis (고찰)

`python reproduce.py` runs this as its last step (`--skip-analysis` leaves it out). On its own:

```
cd final
python analysis/run_analysis.py            # every step, one at a time; finished steps (log ends 'rc=0') are skipped
python analysis/run_analysis.py --list     # steps, commands and the report numbers each one prints
python analysis/run_analysis.py --only facts_L112 terms_L112
python analysis/run_analysis.py --force    # rerun finished steps too
```

Outputs: `analysis/logs/<step>.log` (the numbers of the report), `analysis/figs/` (figures 1 and 2).
Intermediate `.npy` / `.pkl` files go to `analysis/scripts/` and `analysis/devplanner/out/` (not in git).

## What is here

| Folder | Content |
| --- | --- |
| `devplanner/` | the development planner the analysis was made with, setting `x08_wpsfg2vw4wac` (`wac`) = the final planner without the overtaking parts F, R, G: same model, cost, constraints, sampling and waypoint rules as `planner/` |
| `map/ifac_2026/`, `others/docs/ifac_set_A_layouts.csv` | busan map and set A layouts in that planner's format |
| `scripts/` | analysis scripts (below) |

- `lossdec.py`: drives L97 / L112 with the planner (`normal`), with the checker (`oracle`: same model, cost, constraints and 4-block input, about 70,000 candidates per cycle), the planner + SQP (`plsqp`), or runs the checker at the planner's states (`shadow`). Environment switches: slip cost off (`ALPHA0_DEG=1e6`), slip <= 10 deg as a hard constraint (`SLIP_HARD=10`), SQP refinement (`SQP_REFINE`, `SQP_MAXIT`).
- `ocp_standing.py`, `ocp_obs.py`: standing-start minimum-time OCP (CasADi + IPOPT, `../raceline/make_raceline.py`), empty track and with the boxes (slip <= 10 deg, 5 cm clearance).
- `align_sum.py`: cost of the minimum-time motion vs. the checker's best at the OCP states (195 states, 99 % / 82 % / 13 %).
- `side_samples.py`, `term_sum.py`, `facts_L112.py`: L112 table 7 and the per-term cost differences.
- `fig_L112.py`, `fig_wp_curv.py`: figures 1 and 2.
- `facts_overtake.py`: section 3.3 numbers from the per-cycle logs of the overtake evaluation (`final/out/log/out_log_overtake_<map>_L26_2.npy`, written by `eval/overtake.py`; run the evaluation first).

## Requirements and time

The evaluation environment (`requirements.txt`) plus `casadi` (tested 3.8.2).
The checker drives whole laps with about 70,000 candidates per cycle and the OCPs take minutes each:
about 2-3 hours on a laptop, one step at a time.
