import json,sys,math
from pathlib import Path
D=Path(__file__).resolve().parent
n=0; failures=[]; cases=0
for p in sorted((D/'cases').glob('*_twoscale_trace.json')):
 cases+=1
 for r in json.loads(p.read_text()):
  n+=1;g=r['group_stats'];sizes={k:v['n'] for k,v in g.items()}
  if sizes not in ({'prev_tight':200,'pp_wide':300},{'prev_tight':150,'pp_wide':200,'alt_wide':150}):failures.append((str(p),r['t'],'allocation',sizes))
  if 'alt_wide' in g and r['mode']!='avoid':failures.append((str(p),r['t'],'alt normal'))
  if sum(v['feasible'] for v in g.values())!=r['n_feasible']:failures.append((str(p),r['t'],'feasible count'))
  if r['status'] in ('mppi','best_sample','VERIFIED_SHIFT','VERIFIED_BRAKE') and r['viol']>0.001000001:failures.append((str(p),r['t'],'feasibility',r['viol']))
  if r['status'] in ('VERIFIED_SHIFT','VERIFIED_BRAKE','INFEASIBLE') and r['n_feasible']!=0:failures.append((str(p),r['t'],'fallback triggered with feasible samples'))
  if not all(math.isfinite(r[k]) for k in ['s','v','d','ess','cycle_ms','viol']):failures.append((str(p),r['t'],'nonfinite'))
print('cases',cases,'cycles',n,'issues',len(failures)); print(*failures[:10],sep='\n')
if failures:sys.exit(1)
