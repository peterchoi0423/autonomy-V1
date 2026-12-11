# Sampling-Based MPC for Obstacle Avoidance and Overtaking on a Race Track

Team NJS (김민준, 최성빈, 홍성웅). MPPI planner on F1TENTH Gym: static obstacle avoidance and overtaking a slower opponent
within a 25 ms control cycle. This repository holds the shared evaluation maps and obstacle layouts.

**Final submission: [`final/`](final/README.md)** (final planner, evaluation data and scripts, results). One command
reproduces every table and GIF of the report: `cd final && python reproduce.py`. The other folders are the development
history.

## Evaluation maps

| | Busan | Berlin | Long |
|---|---|---|---|
| folder | `maps/busan` | `maps/berlin` | `maps/long` |
| source | IFAC competition map (formerly `map0824_v3`) | f1tenth_gym default map `berlin` | IFAC map |
| image, resolution | 2D occupancy map, 0.05 m/px | 600 x 600 px, 0.05 m/px | 1600 x 1600 px, 0.0625 m/px |
| raceline (waypoint csv) length | 43.61 m | 55.27 m | 156.36 m |
| centerline length | 46.5 m | 70.78 m | 163.64 m |
| completion time limit (centerline / 2 m/s) | 23.2 s | 35.4 s | 81.8 s |
| track width along the raceline (min / median) | 1.64 / 2.06 m | 2.46 / 4.28 m | 2.96 / 3.10 m |
| speed profile in the csv | 3 - 10.55 m/s, point-mass profile | 2.22 - 11.15 m/s, CasADi minimum-time OCP | 4.68 - 14.70 m/s, point-mass profile |
| flying lap of the csv profile | 8.40 s | 8.571 s | 17.65 s |
| driving direction | | counter-clockwise | counter-clockwise |

Each map folder has `map.png`, `map.yaml` (resolution, origin) and `waypoint.csv` (same file names in every map folder):

```
# s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2
```

Notes
- The start is s = 0 of the waypoint csv; every evaluation starts from rest there.
- The reference lap time for the lap-time ratio is the CasADi minimum-time OCP on the empty track (design doc).
  Berlin's csv already is that OCP line; Busan and Long still carry point-mass speed profiles on a fixed path.
- Centerline lengths for Berlin and Long are the values given with the maps; Busan's is measured from the map.

## Obstacle layouts

`layouts/<map>/`: 100 layouts per map under the same rules (3 boxes of 0.5 x 0.5 m, at least 0.5 m between obstacles and
to the walls, nothing from 1 m behind to 3 m ahead of the start). See [layouts/README.md](layouts/README.md).
