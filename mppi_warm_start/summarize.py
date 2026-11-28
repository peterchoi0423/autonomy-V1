import csv, json, math, collections, statistics
from pathlib import Path
D=Path(__file__).resolve().parent
C=D/'cases'
names={'busan_twoscale':('busan','twoscale'),'berlin_orig':('berlin','orig'),'berlin_twoscale':('berlin','twoscale')}
expected={'busan':{int(r['layout']) for r in csv.DictReader((D.parent/'layouts/busan/set_A_layouts.csv').open())},'berlin':set(range(20))}
def load(m,v):
 result=[]
 for k in sorted(expected[m]):
  p=C/f'{m}_{k}_{v}.json'
  if p.exists(): result.append(json.loads(p.read_text()))
 return result
def wilson(k,n):
 if not n:return None
 z=1.959963984540054; p=k/n; d=1+z*z/n; mid=(p+z*z/(2*n))/d; half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [mid-half,mid+half]
def agg(rows,trace=False):
 n=len(rows);success=[r for r in rows if r['done'] and not r['collision']]; collisions=sum(r['collision'] for r in rows);l=[r['lap1'] for r in success if r['lap1'] is not None];hv=sum(r['high_v_count'] for r in rows); status=collections.Counter();groups=collections.Counter();
 for r in rows:status.update(r['status']);groups.update(r['groups'])
 out=dict(n=n,completed=len(success),completed_ci95=wilson(len(success),n),collision=collisions,collision_ci95=wilson(collisions,n),
  timeout=sum(not r['done'] and not r['collision'] for r in rows),clear_below_05=sum(r['min_clear']<.05 for r in rows),
  lap1_mean=statistics.mean(l) if l else None,lap1_count=len(l),high_v_count=hv,high_v_ess=sum(r['high_v_ess_sum'] for r in rows)/hv if hv else None,
  high_v_feasible=sum(r['high_v_feasible_sum'] for r in rows)/hv if hv else None,status=dict(status),groups=dict(groups),failed=[r['layout'] for r in rows if not r['done'] or r['collision']],
  cycle_mean=sum(r['cyc_sum_ms'] for r in rows)/sum(r['cyc_n'] for r in rows) if rows else None,
  cycle_over25=sum(r['cyc_over25'] for r in rows),cycle_count=sum(r['cyc_n'] for r in rows))
 if trace and rows:
  all_times=[]
  for r in rows: all_times.extend(x['cycle_ms'] for x in json.loads((C/f"{r['map']}_{r['layout']}_{r['variant']}_trace.json").read_text())[1:])
  all_times.sort();k=(len(all_times)-1)*.95; lo=int(k); out['cycle_p95']=all_times[lo]+(k-lo)*(all_times[min(lo+1,len(all_times)-1)]-all_times[lo])
 return out
allrows={n:load(*spec) for n,spec in names.items()}
for key,filename in [('busan_twoscale','busan_setA_twoscale.jsonl'),('berlin_orig','berlin20_orig.jsonl'),('berlin_twoscale','berlin20_twoscale.jsonl')]:
 (D/filename).write_text(''.join(json.dumps({'layout':str(r['layout']),'r':r},ensure_ascii=False,allow_nan=False)+'\n' for r in allrows[key]))
base_raw=[json.loads(s) for s in (D.parent/'mppi_v2/results/busan_set_A_v2.jsonl').read_text().splitlines() if s.strip()]
base=[x['r'] for x in base_raw];ids=[x['layout'] for x in base_raw];assert len(ids)==len(set(ids))==100 and {int(i) for i in ids}==expected['busan']
base_done=[x for x in base if x['done'] and not x['collision']];base_result=dict(n=100,completed=len(base_done),completed_ci95=wilson(len(base_done),100),collision=sum(x['collision'] for x in base),collision_ci95=wilson(sum(x['collision'] for x in base),100),timeout=sum(not x['done'] and not x['collision'] for x in base),clear_below_05=sum(x['min_clear']<.05 for x in base),lap1_mean=statistics.mean(x['lap1'] for x in base_done if x['lap1'] is not None),failed=[int(x['layout']) for x in base_raw if not x['r']['done'] or x['r']['collision']])
summary={k:agg(v,trace=True) for k,v in allrows.items()};summary['busan_orig_historical']=base_result
summary['stage1']=next((r for r in allrows['busan_twoscale'] if r['layout']==16),None)
summary['stage1_orig_historical']=next(x['r'] for x in base_raw if int(x['layout'])==16)
(D/'metrics.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False))
def n(x):return '-' if x is None else f'{x:.3f}'
def pct(ci):return f'{ci[0]*100:.1f}–{ci[1]*100:.1f}%' if ci else '-'
def row(label,a):
 return f"| {label} | {a['completed']}/{a['n']} | {a['collision']} | {a['timeout']} | {a['clear_below_05']} | {n(a['lap1_mean'])} |"
lines=['# V2 TwoScale 비교','', '## 요약','']
if summary['stage1']:
 s=summary['stage1'];lines.append(f"- L16: TwoScale은 {'충돌 없이 완주' if s['done'] and not s['collision'] else '완주 실패'}; 거리 {s['dist']:.3f}m, 시간 {s['t']:.3f}s, 첫 랩 {n(s['lap1'])}s, 최소 실제 여유 {s['min_clear']:.4f}m.")
for label,k in [('Busan set A','busan_twoscale'),('Berlin 원본','berlin_orig'),('Berlin TwoScale','berlin_twoscale')]:
 a=summary[k];lines.append(f"- {label}: 완주 {a['completed']}/{a['n']}, 충돌 {a['collision']}, 미완주 {a['timeout']}, 실제 여유 5cm 미달 {a['clear_below_05']}.")
l16base=summary['stage1_orig_historical']
if s:
 lines += ['', '| L16 조건 | 2랩 완주 | Gym 충돌 | 주행거리 m | 시간 s | 첫 랩 s | 최소 실제 여유 m |', '|---|---|---|---:|---:|---:|---:|', f"| 원본 V2 기존 기록 | {'예' if l16base['done'] else '아니오'} | {'예' if l16base['collision'] else '아니오'} | {l16base['dist']:.3f} | {l16base['t']:.3f} | {n(l16base['lap1'])} | {l16base['min_clear']:.3f} |", f"| TwoScale 신규 실행 | {'예' if s['done'] else '아니오'} | {'예' if s['collision'] else '아니오'} | {s['dist']:.3f} | {s['t']:.3f} | {n(s['lap1'])} | {s['min_clear']:.3f} |"]
lines+=['','## 배치별 비교','', '| 조건 | 완주 | Gym 충돌 | 충돌 없는 미완주 | 실제 여유 <5cm | 완주 중 1랩 평균 s |','|---|---:|---:|---:|---:|---:|',row('Busan V2 기존 JSONL',base_result),row('Busan TwoScale',summary['busan_twoscale']),row('Berlin V2 원본',summary['berlin_orig']),row('Berlin TwoScale',summary['berlin_twoscale'])]
lines+=['','각 지표의 분모는 위 표의 실행 수다. 기존 Busan V2는 팀원 JSONL을 사용했으며, 최소 여유가 소수 셋째 자리까지 반올림돼 0.050m 근처의 미달 판정에 오차가 있다. 새 실행은 반올림 전 5ms 물리 주기 최소값을 사용했다. 충돌과 실제 5cm 여유 미달은 별도 집계했다.','', '완주율 및 Gym 충돌률 Wilson 95% 신뢰구간:', '']
for label,k in [('Busan 기존','busan_orig_historical'),('Busan TwoScale','busan_twoscale'),('Berlin 원본','berlin_orig'),('Berlin TwoScale','berlin_twoscale')]:
 a=summary[k];lines.append(f"- {label}: 완주 {pct(a['completed_ci95'])}, 충돌 {pct(a['collision_ci95'])}.")
s=summary['stage1']
if s:
 tr=json.loads((C/'busan_16_twoscale_trace.json').read_text());q=[x for x in tr if 6<=x['s']<=9 and x['t']<10];gc=collections.Counter(x['group'] for x in q)
 lines+=['','## L16 통과 구간','',f"`s=6~9m`, 첫 접근 {len(q)}주기에서 선택 그룹은 {dict(gc)}였다. 유효 샘플 수 평균 {statistics.mean(x['n_feasible'] for x in q):.2f}, 최소 {min(x['n_feasible'] for x in q)}, 선택 그룹 ESS 평균 {statistics.mean(x['ess'] for x in q):.2f}였다. 전체 주기의 선택 그룹 수는 {s['groups']}이다. `group_stats`에 그룹별 유효 수와 ESS가 매 주기 기록돼 있다. 그룹 선택 수만으로 어느 그룹 하나가 완주의 원인인지는 분리하지 않는다."]
lines+=['','## 고속 샘플링과 안전 동작','']
for label,k in [('Busan TwoScale','busan_twoscale'),('Berlin 원본','berlin_orig'),('Berlin TwoScale','berlin_twoscale')]:
 a=summary[k];lines.append(f"- {label}: `v > 6m/s` {a['high_v_count']}주기에서 선택 그룹 ESS 평균 {n(a['high_v_ess'])}, 전체 유효 샘플 수 평균 {n(a['high_v_feasible'])}. 상태 분포 {a['status']}.")
lines+=['','ESS는 그룹 내 가중치의 유효 표본 크기이며 선택된 그룹 기준이다. TwoScale에서는 유효 샘플이 없는 그룹의 ESS를 0으로 기록하고, 원본은 무효 샘플에도 페널티를 준 가중치로 계산한다. 원본은 500개 단일 그룹이지만 TwoScale의 선택 그룹은 150~300개이므로 ESS 절대값을 같은 표본 수의 직접 비교로 해석하지 않는다. 기존 Busan JSONL에는 주기별 ESS와 유효 수가 없어 해당 원본 통계는 계산하지 않았다.','', '## Berlin 계산 시간','']
for label,k in [('원본','berlin_orig'),('TwoScale','berlin_twoscale')]:
 a=summary[k];lines.append(f"- {label}: 첫 주기 제외 전체 제어주기 {a['cycle_count']}개, 평균 {n(a['cycle_mean'])}ms, p95 {n(a.get('cycle_p95'))}ms, 25ms 초과 {a['cycle_over25']}/{a['cycle_count']} ({100*a['cycle_over25']/a['cycle_count'] if a['cycle_count'] else 0:.2f}%).")
lines+=['','시간은 거리장 갱신·모드 선택·계획의 합이며 첫 주기를 제외했다. VM의 병렬 실행 중 측정해 부하에 영향을 받는다. 시뮬레이터는 계산이 끝날 때 물리를 진행하므로 실시간성이나 지연 반영 결과가 아니다.','', '## 실패 배치','']
for label,k in [('Busan 기존','busan_orig_historical'),('Busan TwoScale','busan_twoscale'),('Berlin 원본','berlin_orig'),('Berlin TwoScale','berlin_twoscale')]:
 a=summary[k];lines.append(f"- {label}: {a['failed'] if a['failed'] else '없음'}.")
 if k in allrows:
  for r in allrows[k]:
   if r['done'] and not r['collision']:continue
   tr=json.loads((C/f"{r['map']}_{r['layout']}_{r['variant']}_trace.json").read_text());tail=tr[-200:];zero=sum(x['n_feasible']==0 for x in tail); tailv=statistics.mean(x['v'] for x in tail) if tail else 0
   lines.append(f"  - L{r['layout']}: {'Gym 충돌' if r['collision'] else '시간 초과·미완주'}, {r['t']:.2f}s, 거리 {r['dist']:.2f}m, 실제 최소 여유 {r['min_clear']:.3f}m, 마지막 {len(tail)}주기 평균 속도 {tailv:.3f}m/s, 유효 샘플 0개 {zero}주기. 상태 {r['status']}. 이 수치는 실패 양상이며 원인 확정은 별도 대조가 필요하다.")
lines += ['', '원본 대비 퇴행 배치는 입력의 기존 결과와 각 실행 로그를 함께 확인한다. 위 실패 양상은 원인을 확정하지 않는다.', '', '## 조건과 파일','', '원본 커밋 `885bcf21953e6b7f7b1fb327bad2b091ba887d67`의 격리 사본으로 실행했다. `rollout` 비용·제약, `side_rule=ego`, `speed_clip`, seed 0, 500개 샘플을 유지했다. TwoScale은 2그룹 200/300, 조건부 3그룹 150/200/150, tight (0.07, 1.5), wide (0.20, 4.0)이며 반대 틈이 0.51m 이상일 때만 추가했다. 직전 적용 40단계 계획을 1단계 이동하고 제동 꼬리를 붙여 4블록 평균으로 압축했다. 3층 안전 동작의 후보는 기존 TwoScale 계약의 PP, 조건부 반대 PP, 조향 유지, 직진, 현재 조향 ±0.15rad, 약한 PP 제동이다.','', 'Berlin waypoint 파일은 CasADi/IPOPT minimum-time 레이스라인 및 속도 프로파일이라고 파일 헤더에 명시한다. 기존 Busan JSONL은 과거 실행이며 Berlin은 동일 VM에서 각 조건을 새로 실행했다. 결과는 단일 맵별 배치와 한 샘플 시드에 한정된다.','', '`metrics.json`과 세 JSONL은 집계 결과다. 실행하면 `cases/*_trace.json`, `cases/*.json`, `logs/`가 생기며 Git에는 포함하지 않는다. `twoscale.py`, `run_case.py`, `bench.py`, `summarize.py`는 재현 코드다. `../mppi_v2/`는 기준 구현이고 Numba 캐시는 VM 임시 폴더에 있다. Python 3.9.21, numpy 1.22.0, numba 0.60.0과 VM의 f1tenth_gym을 사용했다.']
(D/'report.md').write_text('\n'.join(lines)+'\n')
print('counts', {k:len(v) for k,v in allrows.items()})
