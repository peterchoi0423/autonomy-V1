#!/usr/bin/env python3
"""Result tables of the report from the result files: results/tables.md (+ results/summary.json).

    cd final
    python eval/tables.py                  # reads results/*.jsonl
"""
import json
import os
import sys

import numpy as np

import common as C


def pct(k, n):
    lo, hi = C.wilson(k, n)
    return f'{100 * k / max(n, 1):.0f} % [{100 * lo:.1f}, {100 * hi:.1f}]'


def ok(flag):
    return '합격' if flag else '**미달**'


def rows(results, name):
    d = C.load(os.path.join(results, name))
    good = [r for r in d.values() if 'error' not in r]
    return good, len(d) - len(good)


def completed(r, m):
    return (not r['collision']) and r.get('lap1') is not None and r['lap1'] <= C.T_LIMIT[m] + 1e-6


def main():
    a = C.base_args(__doc__.splitlines()[1]).parse_args()
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    R, S = a.results, {}
    lines = ['# 평가 결과', '',
             '`python reproduce.py`가 만든 표입니다(`eval/tables.py`). 괄호는 Wilson 95 % 신뢰구간이고, 합격 기준은 '
             '설계 리뷰 문서(2026-11-11)에서 결과를 보기 전에 정한 값입니다(`eval/common.py`의 `CRITERIA`). '
             '모든 기준을 맵마다 따로 만족해야 합격입니다.', '']
    # ---------------------------------------------------------------- main table
    head = ['평가 · 지표', '목표'] + list(a.maps)
    T = [head, ['---'] * len(head)]
    rows_ = {k: ['', ''] for k in ('f_n', 'f_c', 'f_r', 's_n', 's_c', 's_col', 's_r', 'o_n', 'o_s', 'o_c',
                                     't_n', 't_m', 't_o')}
    labels = dict(f_n='① 자유 주행 실행 수', f_c='① 완주율', f_r='① 랩타임 비율 평균 (최대)',
                  s_n='② 정적 장애물 배치 수', s_c='② 완주율', s_col='② 충돌률', s_r='② 랩타임 비율 평균 (완주)',
                  o_n='③ 추월 실행 수', o_s='③ 추월 성공률', o_c='③ 충돌률',
                  t_n='계산 시간 주기 수 (실행 수)', t_m='계산 시간 평균 / 최저 / 최고 / p95 [ms]', t_o='25 ms 초과 주기')
    goals = dict(f_c='100 %', f_r='≤ 1.3', s_col='≤ 5 %', s_r='≤ 1.4', o_s='≥ 80 %', o_c='≤ 10 %', t_o='≤ 1 %')
    for k in rows_:
        rows_[k] = [labels[k], goals.get(k, '—')]
    fails = []
    for m in a.maps:
        s = S.setdefault(m, {})
        ocp = C.OCP_LAP[m]
        # ① free driving
        fr, fe = rows(R, f'free_{m}.jsonl')
        if fr:
            n = len(fr)
            kc = sum(completed(r, m) for r in fr)
            rat = [r['lap1'] / ocp for r in fr if completed(r, m)]
            pass_ = kc == n and rat and np.mean(rat) <= C.CRITERIA['free']['ratio_max']
            s['free'] = dict(n=n, errors=fe, completed=kc, ratio_mean=float(np.mean(rat)) if rat else None,
                             ratio_max=float(np.max(rat)) if rat else None,
                             lap_mean=float(np.mean([r['lap1'] for r in fr if completed(r, m)])) if rat else None,
                             passed=bool(pass_))
            rows_['f_n'].append(f'{n}' + (f' (+{fe} 오류)' if fe else ''))
            rows_['f_c'].append(f'{pct(kc, n)} {ok(kc == n)}')
            rows_['f_r'].append(f'{np.mean(rat):.2f} ({np.max(rat):.2f}) {ok(np.mean(rat) <= 1.3)}' if rat else '—')
            fails += [f'① {m} {r["key"]}: ' + ('충돌' if r['collision'] else '시간 안에 완주 못 함') +
                      f' (t {r["t"]:.2f} s, {r.get("dist", 0):.1f} m)' for r in fr if not completed(r, m)]
        else:
            for k in ('f_n', 'f_c', 'f_r'):
                rows_[k].append('—')
        # ② static obstacles
        st, se = rows(R, f'static_{m}.jsonl')
        if st:
            n = len(st)
            kc = sum(completed(r, m) for r in st)
            kcol = sum(r['collision'] for r in st)
            rat = [r['lap1'] / ocp for r in st if completed(r, m)]
            pass_ = kcol / n <= C.CRITERIA['static']['collision_max'] and rat and np.mean(rat) <= 1.4
            s['static'] = dict(n=n, errors=se, completed=kc, collisions=kcol,
                               ratio_mean=float(np.mean(rat)) if rat else None, passed=bool(pass_))
            rows_['s_n'].append(f'{n}' + (f' (+{se} 오류)' if se else ''))
            rows_['s_c'].append(pct(kc, n))
            rows_['s_col'].append(f'{pct(kcol, n)} {ok(kcol / n <= 0.05)}')
            rows_['s_r'].append(f'{np.mean(rat):.2f} {ok(np.mean(rat) <= 1.4)}' if rat else '—')
            fails += [f'② {m} {r["key"]}: ' + ('충돌' if r['collision'] else '시간 안에 완주 못 함') +
                      f' (t {r["t"]:.2f} s, 진행 {r.get("dist", 0):.1f} m, 박스 {r.get("passed")}/3 통과)'
                      for r in sorted(st, key=lambda q: int(q['key'][1:])) if not completed(r, m)]
        else:
            for k in ('s_n', 's_c', 's_col', 's_r'):
                rows_[k].append('—')
        # ③ overtaking
        ot, oe = rows(R, f'overtake_{m}.jsonl')
        if ot:
            n = len(ot)
            ks = sum(r['success'] for r in ot)
            kc = sum(r['collision_in_window'] for r in ot)
            pass_ = ks / n >= 0.8 and kc / n <= 0.1
            causes = {}
            for r in ot:
                if r['collision_in_window']:
                    c_ = f"{r['collision_object']} / {r['collision_cause']}"
                    causes[c_] = causes.get(c_, 0) + 1
            s['overtake'] = dict(n=n, errors=oe, success=ks, collisions=kc, causes=causes, passed=bool(pass_))
            rows_['o_n'].append(f'{n}' + (f' (+{oe} 오류)' if oe else ''))
            rows_['o_s'].append(f'{pct(ks, n)} {ok(ks / n >= 0.8)}')
            rows_['o_c'].append(f'{pct(kc, n)} {ok(kc / n <= 0.1)}')
            for r in sorted(ot, key=lambda q: (int(q['layout']), q['start'])):
                if r['collision_in_window']:
                    fails.append(f"③ {m} L{r['layout']} 출발 {r['start']}: 충돌 t {r['t']:.2f} s, "
                                 f"{r['collision_object']} / {r['collision_cause']} (그룹 {r.get('group_at_end')})")
                elif not r['success']:
                    why = '1랩 안에 추월 못 함' if r['t_lap'] is not None else '제한 시간 안에 1랩 못 함'
                    fails.append(f"③ {m} L{r['layout']} 출발 {r['start']}: {why}")
        else:
            for k in ('o_n', 'o_s', 'o_c'):
                rows_[k].append('—')
        # computation time: every control cycle of the ①②③ runs of this map (design document 1.3, 1.4)
        tm = [r for f_ in (f'free_{m}.jsonl', f'static_{m}.jsonl', f'overtake_{m}.jsonl')
              for r in rows(R, f_)[0]]
        if tm and all('cycles' in r for r in tm):
            cyc = np.concatenate([np.array(r['cycles'], float) for r in tm])
            over = float(np.mean(cyc > 25.0))
            par = max(r.get('workers', 0) for r in tm)
            valid = par == 1        # runs in parallel share the CPU, so their times are not valid
            # overtaking runs measured before the opponent prediction / overtake decision were timed are not valid
            old_ot = sum(1 for r in rows(R, f'overtake_{m}.jsonl')[0] if r.get('timer') != C.TIMER)
            valid = valid and old_ot == 0
            s['timing'] = dict(runs=len(tm), cycles=int(len(cyc)), mean=float(cyc.mean()), min=float(cyc.min()),
                               p95=float(np.percentile(cyc, 95)), max=float(cyc.max()), over_25ms=over,
                               workers=par, machine=tm[0]['machine'],
                               passed=valid and over <= C.CRITERIA['timing']['over_25ms_max'])
            rows_['t_n'].append(f'{len(cyc)} ({len(tm)})')
            rows_['t_m'].append(f'{cyc.mean():.1f} / {cyc.min():.1f} / {cyc.max():.1f} / {np.percentile(cyc, 95):.1f}')
            rows_['t_o'].append(f'{100 * over:.2f} % ' + (ok(over <= 0.01) if valid else (f'무효 (병렬 {par})' if par != 1 else
                                                                    f'무효 (추월 {old_ot}회 구 계측)')))
        else:
            for k in ('t_n', 't_m', 't_o'):
                rows_[k].append('—')
    for k, v in rows_.items():
        T.append(v)
    lines += ['## 맵별 결과와 판정', ''] + ['| ' + ' | '.join(r) + ' |' for r in T] + ['']
    lines += [f'랩타임 비율 = 정지 출발 1랩 / 빈 트랙 정지 출발 최소 시간 ({", ".join(f"{m} {C.OCP_LAP[m]} s" for m in a.maps)}). '
              f'완주 = 충돌 없이 제한 시간({", ".join(f"{m} {C.T_LIMIT[m]} s" for m in a.maps)}) 안에 1랩.', '']
    verdict = []
    for m in a.maps:
        ev = [e for e in ('free', 'static', 'overtake', 'timing') if e in S[m]]
        if ev:
            verdict.append(f"{m}: " + ', '.join(f"{e} {'합격' if S[m][e]['passed'] else '미달'}" for e in ev))
    lines += ['판정 요약: ' + '; '.join(verdict), '']
    # ---------------------------------------------------------------- baselines
    lines += ['## 비교 기준', '']
    if 'busan' in a.maps:
        st = {r['key']: r for r in rows(R, 'static_busan.jsonl')[0]}
        lay = {f'L{L}': row for L, _, row in C.layouts('busan')}
        keys = [k for k in st if k in lay and 'v1_completed' in lay[k]]
        if keys:
            n = len(keys)
            v1_ok = sum(lay[k]['v1_completed'] == 'True' and lay[k]['v1_collision'] == 'False' for k in keys)
            v1_col = sum(lay[k]['v1_collision'] == 'True' for k in keys)
            f_ok = sum(completed(st[k], 'busan') for k in keys)
            f_col = sum(st[k]['collision'] for k in keys)
            lines += ['② 부산 같은 배치에서 V1 MPPI(기록값, `data/layouts/busan/layouts.csv`의 `v1_*` 열)와 비교:', '',
                      '| 플래너 | 배치 수 | 완주 | 충돌 |', '| --- | --- | --- | --- |',
                      f'| V1 MPPI (기록) | {n} | {pct(v1_ok, n)} | {pct(v1_col, n)} |',
                      f'| 최종 (wacFRG) | {n} | {pct(f_ok, n)} | {pct(f_col, n)} |', '']
        bl, _ = rows(R, 'overtake_busan_baseline.jsonl')
        ot, _ = rows(R, 'overtake_busan.jsonl')
        if bl and ot:
            lines += ["③ 부산 같은 50회에서 추월 요소(F, R, G)를 뺀 `wac`와 비교:", '',
                      '| 플래너 | 실행 수 | 추월 성공 | 충돌 |', '| --- | --- | --- | --- |',
                      f"| wac (F, R, G 없음) | {len(bl)} | {pct(sum(r['success'] for r in bl), len(bl))} | "
                      f"{pct(sum(r['collision_in_window'] for r in bl), len(bl))} |",
                      f"| 최종 (wacFRG) | {len(ot)} | {pct(sum(r['success'] for r in ot), len(ot))} | "
                      f"{pct(sum(r['collision_in_window'] for r in ot), len(ot))} |", '']
            S['busan']['overtake_baseline'] = dict(n=len(bl), success=sum(r['success'] for r in bl),
                                                   collisions=sum(r['collision_in_window'] for r in bl))
    # ---------------------------------------------------------------- returned plan status (report 1.4)
    lines += ['## 계획 상태 집계', '',
              '`infeasible` = 유효 후보와 직전 계획이 모두 제약을 어겨 최대 예측 위반량이 가장 작은 계획을 반환한 주기.', '',
              '| 평가 | 맵 | 주기 수 | infeasible 주기 | 비율 | infeasible이 있었던 실행 |', '| --- | --- | --- | --- | --- | --- |']
    for ev, fn in (('자유 주행', 'free_{}.jsonl'), ('정적 회피', 'static_{}.jsonl'), ('추월', 'overtake_{}.jsonl')):
        for m in a.maps:
            rr, _ = rows(R, fn.format(m))
            if not rr:
                continue
            tot = sum(sum((r.get('status') or {}).values()) for r in rr)
            inf = sum((r.get('status') or {}).get('infeasible', 0) for r in rr)
            nr = sum(1 for r in rr if (r.get('status') or {}).get('infeasible', 0))
            lines.append(f'| {ev} | {m} | {tot} | {inf} | {100 * inf / max(tot, 1):.2f} % | {nr} / {len(rr)} |')
            S.setdefault(m, {}).setdefault('status_infeasible', {})[ev] = dict(cycles=tot, infeasible=inf, runs=nr,
                                                                              n=len(rr))
    lines.append('')
    # ---------------------------------------------------------------- failures + machine
    lines += ['## 실패 실행', ''] + ([f'- {f}' for f in fails] or ['없음']) + ['']
    for m in a.maps:
        if 'overtake' in S[m] and S[m]['overtake']['causes']:
            lines.append(f"- {m} 추월 충돌 원인(휴리스틱): " + ', '.join(f'{k} {v}' for k, v in S[m]['overtake']['causes'].items()))
    mach = next((S[m]['timing']['machine'] for m in a.maps if 'timing' in S[m]), None)
    if mach:
        lines += ['', f"계산 시간 측정 PC: {mach['cpu']} ({mach['logical_cpus']} 논리 코어), {mach['system']}, "
                      f"Python {mach['python']}. ①②③의 모든 실행을 한 번에 하나씩 돌려 모든 주기(첫 주기 제외)의 거리장 갱신 + 모드 선택 + 계획 시간을 집계."]
    os.makedirs(R, exist_ok=True)
    with open(os.path.join(R, 'tables.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(R, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(S, f, indent=1, ensure_ascii=False)
    print('\n'.join(lines))
    print(f"-> {os.path.join(R, 'tables.md')}")


if __name__ == '__main__':
    main()
