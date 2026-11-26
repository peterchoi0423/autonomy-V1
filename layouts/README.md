# Obstacle layouts

Fixed static-obstacle layouts for evaluation 2 (static obstacles), one folder per map in [../maps](../maps).

```
layouts/
  busan/    set_A_layouts.csv, set_A.json   100 layouts used in the V1 evaluation, with the V1 MPPI result
  berlin/   layouts.csv, layouts.json, preview.png   layouts 0-99 (generator seeds 0-99)
  long/     layouts.csv, layouts.json, preview.png   layouts 0-99 (generator seeds 0-99)
```

## Layout rules (same on every map)

- 3 obstacles, each a 0.5 x 0.5 m box aligned with the raceline at its position
- at least 0.5 m between any two obstacles (edge to edge)
- at least 0.5 m between an obstacle and a wall
- no obstacle from 1 m behind to 3 m ahead of the start (s = 0)

With every gap at least 0.5 m, inflating obstacles and walls by half the needed width (0.205 m = half car width 0.155 m +
clearance 0.05 m) never joins two of them, so every layout leaves a passage next to every obstacle.

## CSV columns

| column | meaning |
|---|---|
| `layout`, `seed` | layout id and the generator seed |
| `s1, d1, x1, y1` ... `s3, d3, x3, y3` | obstacles sorted by s: raceline coordinates (s along the map's waypoint csv from the start, d to the left) and map coordinates [m] |
| `obstacles_config` | `[[s, d, 0.5, 0.5], ...]`, pastes into `scenario.obstacles` of the planner config |
| `v1_*` (busan only) | V1 MPPI result (N = 500, seed 0, standing start at s = 0): 91/100 completed |

s, d refer to `maps/<map>/waypoint_<map>.csv`. If a raceline changes (for example to a CasADi OCP raceline), use x, y,
which stay valid on the map.

Busan set A was selected from 200 generated layouts so that it holds the same failure share as all 200 (V1 failures:
layouts 8, 29, 45, 81, 101, 148, 160, 172, 184). Berlin and Long are plain seeds 0-99, not yet evaluated.
