"""1-lap static-obstacle benchmark of mppi_v3 (variant A) on any map, design-doc judging.

    python3 bench_map.py <map> <time_limit_s> [workers]
Runs layouts/<map>/layouts.csv (100 layouts, MPPI seed 0), one lap from a standing start, stops 0.05 s after the
lap or at the time limit (= centre line / 2 m/s). Writes mppi_v3/out/bench/<map>_A_1lap.jsonl (copied to results/<map>_x08_wpsfg2vw4wacA_1lap.jsonl).
"""
import ast, csv, json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import yaml

SO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # mppi_v3/
sys.path.insert(0, os.path.join(SO, 'bench'))
from variants import variant_config  # noqa: E402

VAR = 'x08_wpsfg2vw4wacA'
m, limit = sys.argv[1], float(sys.argv[2])
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 6
rows = list(csv.DictReader(open(os.path.join(os.path.dirname(SO), 'layouts', m, 'layouts.csv'))))
out = os.path.join(SO, 'out', 'bench', f'{m}_A_1lap.jsonl')
os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)['layout'] for l in open(out)} if os.path.exists(out) else set()


def run(r):
    L = r['layout']
    cfg, waypoint, extra = variant_config(VAR)
    tmp = os.path.join(tempfile.gettempdir(), f'cfg_v3_{m}_L{L}.yaml')
    yaml.safe_dump(cfg, open(tmp, 'w'))
    obs = ';'.join(f'{o[0]},{o[1]}' for o in ast.literal_eval(r['obstacles_config']))
    cmd = [sys.executable, os.path.join(SO, 'run.py'), '--config', tmp, '--map', m, '--waypoint', waypoint,
           '--obstacles', obs, '--seed', '0', '--no-plot', '--no-render', '--tag', f'{m}_A_L{L}',
           '--sim-time', str(limit), '--stop-after-lap', '0.05'] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.join(SO, 'bench'))
    o = p.stdout
    g = re.search(r'sim ([\d.]+)s .*gym collision=(\w+), done=(\w+)', o)
    if not g:
        return dict(error=p.stderr[-600:])
    res = dict(t=float(g.group(1)), collision=g.group(2) == 'True')
    g = re.search(r'first lap ([\d.]+) s', o)
    res['lap1'] = float(g.group(1)) if g else None
    g = re.search(r'true min clearance body<->walls/obstacles ([-\d.]+) m', o)
    res['min_clear'] = float(g.group(1)) if g else None
    g = re.search(r'distance driven along the raceline ([\d.]+) m, obstacles passed (\d+)/(\d+)', o)
    if g:
        res.update(dist=float(g.group(1)), passed=int(g.group(2)))
    g = re.search(r'output (\{[^}]*\})', o)
    res['status'] = ast.literal_eval(g.group(1)) if g else {}
    g = re.search(r'per control cycle \(distance field \+ mode \+ plan\): mean ([\d.]+)\s+median ([\d.]+)\s+p95 ([\d.]+)\s+max ([\d.]+) ms; within 25 ms: ([\d.]+) %', o)
    if g:
        res['cycle'] = dict(zip(('mean', 'median', 'p95', 'max', 'within25'), map(float, g.groups())))
    return res


todo = [r for r in rows if r['layout'] not in done]
with ThreadPoolExecutor(workers) as ex:
    futs = {ex.submit(run, r): r for r in todo}
    for fut in as_completed(futs):
        r, res = futs[fut], fut.result()
        with open(out, 'a') as f:
            f.write(json.dumps(dict(layout=r['layout'], r=res)) + '\n')
        print(r['layout'], 'ERROR' if 'error' in res else
              f"col={res['collision']} lap1={res['lap1']} t={res['t']} clear={res['min_clear']}", flush=True)
