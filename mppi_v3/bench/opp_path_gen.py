#!/usr/bin/env python3
"""Make the scripted opponent paths of the 5 overtake layouts (opponent_path.make_path) and check them by driving the
opponent alone in gym (no ego) from its 10 evaluation start poses (reference line, 5 m ahead of each ego start):
gym collision flag, true body clearance, lap time, speed.

    cd mppi_v3/bench
    python opp_path_gen.py            # -> maps/busan/opp_paths/opp_L<id>.csv (+ .png), check table
"""
import ast
import math
import os
import sys
import tempfile

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
SO = os.path.dirname(HERE)
sys.path.insert(0, SO)
sys.path.insert(0, HERE)
import gym  # noqa: E402
from f110_gym.envs.base_classes import Integrator  # noqa: E402

import overtake_eval as OE  # noqa: E402
from opponent_path import PathOpponent, body_clearance, make_path  # noqa: E402
from reference_line import ReferenceLine  # noqa: E402

OUT = os.path.join(OE.MD, 'opp_paths')


def obstacle_map(oref, boxes, out_base):
    meta = yaml.safe_load(open(os.path.join(OE.MD, 'map.yaml'), encoding='utf-8'))
    img = np.array(Image.open(os.path.join(OE.MD, 'map.png')).convert('L'))
    H, W = img.shape
    res, ox, oy = float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])
    cols, rows = np.meshgrid(np.arange(W), np.arange(H))
    wx = ox + (cols + 0.5) * res
    wy = oy + (H - 1 - rows + 0.5) * res
    xy = []
    for s, d in boxes:
        cx, cy = oref.to_cartesian(s, d)
        xy.append((float(cx), float(cy)))
        th = float(oref.yaw(s))
        dx, dy = wx - float(cx), wy - float(cy)
        along = dx * math.cos(th) + dy * math.sin(th)
        lat = -dx * math.sin(th) + dy * math.cos(th)
        img[(np.abs(along) <= 0.25) & (np.abs(lat) <= 0.25)] = 0
    Image.fromarray(img).save(out_base + '.png')
    yaml.safe_dump(dict(meta, image=os.path.basename(out_base) + '.png'), open(out_base + '.yaml', 'w', encoding='utf-8'))
    edt = np.ascontiguousarray(distance_transform_edt(~np.flipud(img <= 128)) * res, dtype=float)
    return edt, res, ox, oy, xy


def drive_alone(map_base, path, ref, s_start, edt, res, ox, oy, extra=1.0, t_max=float(os.environ.get('OT_OPP_TMAX', '40.0'))):
    """opponent alone from the reference line at s_start: one lap (+ extra m) -> stats."""
    env = gym.make('f110_gym:f110-v0', map=map_base, map_ext='.png', num_agents=1, timestep=0.005,
                   integrator=Integrator.RK4)
    x0, y0 = ref.to_cartesian(s_start, 0.0)
    obs, _, _, _ = env.reset(np.array([[float(x0), float(y0), float(ref.yaw(s_start))]]))
    ag = env.sim.agents[0]
    drv = PathOpponent(path['x'], path['y'], path['v'], steer_max=env.params['s_max'])
    t, step, s_hint, prog, s_prev = 0.0, 0, s_start, 0.0, s_start
    n_coll, clear, vs, u, lap = 0, 9.0, [], np.zeros(2), None
    while t < t_max:
        X, Y, th = float(obs['poses_x'][0]), float(obs['poses_y'][0]), float(obs['poses_theta'][0])
        if step % 5 == 0:
            s, _ = ref.to_frenet(X, Y, s_hint=s_hint)
            s_hint = s
            prog += (s - s_prev + ref.length / 2) % ref.length - ref.length / 2
            s_prev = s
            if prog >= ref.length + extra:
                lap = t
                break
            u = np.array(drv.step(X, Y, th, float(obs['linear_vels_x'][0])))
            vs.append(float(obs['linear_vels_x'][0]))
            clear = min(clear, float(body_clearance(edt, ox, oy, res, np.array([X]), np.array([Y]), np.array([th]))[0]))
        obs, r, _, _ = env.step(u[None, :])
        t += r
        step += 1
        n_coll += bool(ag.in_collision)
    env.close()
    return dict(lap=None if lap is None else round(lap, 2), coll_steps=n_coll, min_clear=round(clear, 3),
                v_mean=round(float(np.mean(vs)), 2))


def plot(path, edt, res, ox, oy, xy, fn, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 7))
    H, W = edt.shape
    ax.imshow(edt <= 0, origin='lower', cmap='Greys', extent=(ox, ox + W * res, oy, oy + H * res))
    sc = ax.scatter(path['x'], path['y'], c=path['v'], s=2, cmap='viridis')
    for x, y in xy:
        ax.add_patch(plt.Circle((x, y), 0.3, fill=False, color='r'))
    fig.colorbar(sc, label='speed [m/s]')
    ax.set_title(title)
    ax.set_aspect('equal')
    ax.set_xlim(path['x'].min() - 1, path['x'].max() + 1)
    ax.set_ylim(path['y'].min() - 1, path['y'].max() + 1)
    fig.savefig(fn, dpi=110, bbox_inches='tight')
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    ref = ReferenceLine(os.path.join(OE.MD, 'waypoint_ocp.csv'), os.path.join(OE.MD, 'map'))
    rr = ReferenceLine(os.path.join(OE.MD, 'waypoint.csv'))
    vprof = np.interp(ref.gs, *np.loadtxt(os.path.join(OE.MD, 'waypoint_ocp.csv'), delimiter=';', comments='#')[:, [0, 5]].T)
    tot = []
    for row in OE.choose_layouts():
        L = row['layout']
        boxes = [b[:2] for b in ast.literal_eval(row['obstacles_config'])]
        base = os.path.join(tempfile.gettempdir(), f'opp_path_{OE.MAP}_L{L}')
        edt, res, ox, oy, xy = obstacle_map(rr, boxes, base)
        p = make_path(ref, xy, edt, ox, oy, res, vprof, OE.OPP['speed_factor'])
        np.savetxt(os.path.join(OUT, f'opp_L{L}.csv'), np.column_stack([p['x'], p['y'], p['v']]), delimiter=';',
                   fmt='%.4f', header='x_m;y_m;v_mps (scripted overtake opponent, bench/opp_path_gen.py)')
        plot(p, edt, res, ox, oy, xy, os.path.join(OUT, f'opp_L{L}.png'),
             f'L{L}: path min body clearance {p["clear"].min():.3f} m, |kappa| max {np.abs(p["kappa"]).max():.2f}')
        print(f"L{L}: sides {p['sides']}  path clear min {p['clear'].min():.3f}  |kappa| max "
              f"{np.abs(p['kappa']).max():.2f}  v {p['v'].min():.2f}-{p['v'].max():.2f}", flush=True)
        starts = OE.start_positions(ref, OE.obstacle_ranges(ref, rr, boxes))
        for k, s0 in enumerate(starts):
            if s0 is None:
                continue
            r = drive_alone(base, p, ref, float(ref.wrap(s0 + OE.OPP['gap'])), edt, res, ox, oy)
            tot.append(dict(layout=L, k=k, **r))
            print(f"   start {k} (opp s {ref.wrap(s0 + OE.OPP['gap']):.2f}): {r}", flush=True)
    n = len(tot)
    print(f"--- {n} runs: lap done {sum(r['lap'] is not None for r in tot)}, gym collision steps > 0 in "
          f"{sum(r['coll_steps'] > 0 for r in tot)}, min body clearance {min(r['min_clear'] for r in tot):.3f} m, "
          f"lap mean {np.mean([r['lap'] for r in tot if r['lap']]):.2f} s, v mean {np.mean([r['v_mean'] for r in tot]):.2f}")


if __name__ == '__main__':
    main()
