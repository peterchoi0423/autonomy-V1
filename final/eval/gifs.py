#!/usr/bin/env python3
"""Closed-loop GIFs of the report -> results/gifs/: fixed success cases + per map the first failure found in the result
files (static: collision or no lap; overtake: collision), recorded from a few seconds before the failure.
Needs a display (the gym render window records the frames); runs one at a time.

    cd final
    python eval/gifs.py                    # after the evaluations (failure cases come from results/*.jsonl)
"""
import os

import common as C
import overtake as OT

FIXED = [   # name, kind, map, layout, overtake start index
    ('static_busan_L97', 'static', 'busan', '97', None),
    ('overtake_busan_L59_start2', 'overtake', 'busan', '59', 2),
]
FPS = 10                # frames per second of the gif (sim time runs at real speed)
PRE = 6.0               # failure cases: recording starts this many seconds before the failure


def cases(results, maps):
    out = list(FIXED)
    for m in maps:
        st = sorted(C.load(os.path.join(results, f'static_{m}.jsonl')).values(), key=lambda r: int(r['key'][1:]))
        bad = [r for r in st if 'error' not in r and (r['collision'] or r.get('lap1') is None)]
        if bad:
            out.append((f'static_{m}_{bad[0]["key"]}_fail', 'static', m, bad[0]['key'][1:], None, bad[0]['t']))
        ot = sorted(C.load(os.path.join(results, f'overtake_{m}.jsonl')).values(),
                    key=lambda r: (int(r.get('layout', 0)), r.get('start', 0)))
        bad = [r for r in ot if 'error' not in r and r['collision_in_window']]
        if bad:
            out.append((f'overtake_{m}_L{bad[0]["layout"]}_start{bad[0]["start"]}_collision', 'overtake', m,
                        bad[0]['layout'], bad[0]['start'], bad[0]['t']))
    return out


def main():
    a = C.base_args(__doc__.splitlines()[1]).parse_args()
    gdir = os.path.join(a.results, 'gifs')
    os.makedirs(gdir, exist_ok=True)
    for case in cases(a.results, a.maps):
        name, kind, m, L, k = case[:5]
        t0 = max(0.0, case[5] - PRE) if len(case) > 5 else 0.0
        path = os.path.join(gdir, f'{name}.gif')
        if os.path.exists(path):
            print(f'{name}: already there', flush=True)
            continue
        boxes = dict((q[0], q[1]) for q in C.layouts(m))[L]
        gif = dict(gif=path, gif_args=['--gif-fps', str(FPS), '--gif-t0', f'{t0:.2f}'])
        if kind == 'static':
            r = C.run(m, f'gif_{name}', obstacles=boxes, sim_time=C.T_LIMIT[m], **gif)
        else:
            s0 = next(q[3] for q in OT.scenarios(m) if q[0] == L and q[2] == k)
            r = C.run(m, f'gif_{name}', obstacles=boxes, s0=s0, sim_time=C.T_LIMIT_OVERTAKE[m], stop_after_lap=1.05,
                      opponent=os.path.join(C.DATA, 'maps', m, 'opp_paths', f'opp_L{L}.csv'), **gif)
        print(f"{name}: " + (r['error'][-300:] if 'error' in r else
                             f"collision {r['collision']}, lap {r['lap1']}, t {r['t']:.2f} -> {path}"), flush=True)


if __name__ == '__main__':
    main()
