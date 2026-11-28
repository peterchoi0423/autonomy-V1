import os,sys,json,argparse,collections
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'mppi_v2'))
import planner
from driver import Driver
ap=argparse.ArgumentParser();ap.add_argument('--variant',choices=['orig','twoscale'],required=True);ap.add_argument('--map',required=True);ap.add_argument('--layout',required=True);ap.add_argument('--obstacles',required=True)
a=ap.parse_args()
if a.variant=='twoscale':
 import twoscale
 twoscale.install()
rows=[]; origstep=Driver.step; holder={}
def observe(self,t,x,scan,u,opp_pose=None):
    out,info=origstep(self,t,x,scan,u,opp_pose)
    rows.append(dict(t=float(t),s=float(info['s']),d=float(info['d']),v=float(x[3]),mode=info['mode']['name'],
       mode_info=info['mode']['info'],status=out['status'],group=out['group'],ess=float(out['ess']),
       n_feasible=int(out['n_feasible']),group_stats=out.get('group_stats',{}),fallback_candidate=out.get('fallback_candidate',''),
       cycle_ms=float(out['ms']+info['edt_ms']+info['mode_ms']),viol=float(out['viol'])))
    holder['length']=float(self.ref.length)
    return out,info
Driver.step=observe
import run
org_make=run.gym.make
def make(*args,**kwargs):
    env=org_make(*args,**kwargs); orig=env.step
    def step(*args,**kwargs):
        ret=orig(*args,**kwargs);holder['gym_done']=bool(ret[2]);return ret
    env.step=step
    return env
run.gym.make=make
tag=f'{a.map}_{a.layout}_{a.variant}'
sys.argv=['run.py','--map',a.map,'--obstacles',a.obstacles,'--seed','0','--sim-time','50','--no-render','--no-plot','--tag',tag]
result=run.main()
length=holder['length']; s=np.array([x['s'] for x in rows]); cum=np.r_[0,np.cumsum((np.diff(s)+length/2)%length-length/2)]
i=np.flatnonzero(cum>=length); high=[x for x in rows if x['v']>6]; cyc=[x['cycle_ms'] for x in rows[1:]]
result.update(variant=a.variant,map=a.map,layout=int(a.layout),done=bool(holder.get('gym_done',False) and not result['collision']),gym_done=bool(holder.get('gym_done',False)),
    lap1=float(rows[int(i[0])]['t']) if len(i) else None,status=dict(collections.Counter(x['status'] for x in rows)),
    groups=dict(collections.Counter(x['group'] for x in rows)),fallback_candidates=dict(collections.Counter(x['fallback_candidate'] for x in rows if x['fallback_candidate'])),
    high_v_count=len(high),high_v_ess_sum=float(sum(x['ess'] for x in high)),high_v_feasible_sum=int(sum(x['n_feasible'] for x in high)),
    cyc_n=len(cyc),cyc_sum_ms=float(sum(cyc)),cyc_p95_ms=float(np.percentile(cyc,95)) if cyc else None,
    cyc_over25=sum(x>25 for x in cyc),first_stop=next((dict(t=x['t'],s=x['s'],n_feasible=x['n_feasible'],status=x['status']) for x in rows if x['t']>1 and x['v']<.05),None))
(D/'cases').mkdir(exist_ok=True)
(D/'cases'/(tag+'.json')).write_text(json.dumps(result,allow_nan=False))
(D/'cases'/(tag+'_trace.json')).write_text(json.dumps(rows,allow_nan=False))
print('CASE_RESULT',json.dumps(result,allow_nan=False),flush=True)
