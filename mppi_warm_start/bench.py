import os,sys,csv,ast,json,subprocess,concurrent.futures,time
from pathlib import Path
D=Path(__file__).resolve().parent
sources={'busan':D.parent/'layouts/busan/set_A_layouts.csv','berlin':D.parent/'layouts/berlin/layouts.csv'}
rows={k:list(csv.DictReader(p.open())) for k,p in sources.items()}
tasks=[]
for r in rows['busan']:
 tasks.append(('busan',r,'twoscale'))
for r in rows['berlin']:
 if int(r['layout'])<20:
  for v in ['orig','twoscale']:tasks.append(('berlin',r,v))
assert len(rows['busan'])==100 and len(tasks)==140
(D/'logs').mkdir(exist_ok=True)
def job(task):
 mp,r,v=task;lid=int(r['layout']);tag=f'{mp}_{lid}_{v}'; result=D/'cases'/f'{tag}.json'
 if result.exists(): return tag,'cached'
 obstacles=ast.literal_eval(r['obstacles_config']); obs=';'.join(','.join(str(x) for x in o) for o in obstacles)
 cmd=[sys.executable,str(D/'run_case.py'),'--variant',v,'--map',mp,'--layout',str(lid),'--obstacles',obs]
 with (D/'logs'/f'{tag}.log').open('w') as f:
  x=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=D)
 if x.returncode!=0 or not result.exists():return tag,'ERROR '+str(x.returncode)
 data=json.loads(result.read_text());return tag,('done' if data['done'] else ('collision' if data['collision'] else 'timeout'))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 fs=[ex.submit(job,t) for t in tasks]
 for count,f in enumerate(concurrent.futures.as_completed(fs),1):
  tag,status=f.result();print(f'{count}/{len(tasks)} {tag} {status}',flush=True)
print('completed',flush=True)
