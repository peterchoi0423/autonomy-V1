# Obstacle layouts

Fixed static-obstacle layouts for evaluation 2 (static obstacles), one folder per map.

```
layouts/
  map0824/       IFAC competition map, raceline 43.6 m
    set_A_layouts.csv   100 layouts, one row each (used in the V1 evaluation)
    set_A.json          same layouts with the generation rules and the V1 MPPI result
  berlin/        (to add) IFAC Berlin, 70.78 m
  map_163m/      (to add) 163.64 m map
```

## Layout rules (same on every map)

- 3 obstacles, each a 0.5 x 0.5 m box aligned with the raceline at its position
- at least 0.5 m between any two obstacles (edge to edge)
- at least 0.5 m between an obstacle and a wall
- no obstacle from 1 m behind to 3 m ahead of the start (s = 0)

## CSV columns

| column | meaning |
|---|---|
| `layout`, `seed` | layout id and the generator seed |
| `s1, d1, x1, y1` ... `s3, d3, x3, y3` | obstacles sorted by s: raceline coordinates (s along the raceline from the start, d to the left) and map coordinates [m] |
| `obstacles_config` | `[[s, d, 0.5, 0.5], ...]`, pastes into `scenario.obstacles` of the planner config |
| `v1_completed`, `v1_collision`, `v1_lap_time`, `v1_min_clearance` | V1 MPPI result (N = 500, seed 0, standing start at s = 0): 91/100 completed |

The s, d coordinates refer to `map0824_v3_waypoints_vprofile_slip10.csv`. If the raceline changes (for example to the
CasADi OCP raceline), use x, y, which stay valid on the map.

V1 failures on set A: layouts 8, 29, 45, 81, 101, 148, 160, 172, 184.
