# 평가 결과

`python reproduce.py`가 만든 표입니다(`eval/tables.py`). 괄호는 Wilson 95 % 신뢰구간이고, 합격 기준은 설계 리뷰 문서(2026-11-11)에서 결과를 보기 전에 정한 값입니다(`eval/common.py`의 `CRITERIA`). 모든 기준을 맵마다 따로 만족해야 합격입니다.

## 맵별 결과와 판정

| 평가 · 지표 | 목표 | busan | berlin | long |
| --- | --- | --- | --- | --- |
| ① 자유 주행 실행 수 | — | 100 | 100 | 100 |
| ① 완주율 | 100 % | 100 % [96.3, 100.0] 합격 | 100 % [96.3, 100.0] 합격 | 100 % [96.3, 100.0] 합격 |
| ① 랩타임 비율 평균 (최대) | ≤ 1.3 | 1.31 (1.34) **미달** | 1.27 (1.29) 합격 | 1.15 (1.17) 합격 |
| ② 정적 장애물 배치 수 | — | 100 | 100 | 100 |
| ② 완주율 | — | 98 % [93.0, 99.4] | 100 % [96.3, 100.0] | 97 % [91.5, 99.0] |
| ② 충돌률 | ≤ 5 % | 0 % [0.0, 3.7] 합격 | 0 % [0.0, 3.7] 합격 | 3 % [1.0, 8.5] 합격 |
| ② 랩타임 비율 평균 (완주) | ≤ 1.4 | 1.37 합격 | 1.28 합격 | 1.16 합격 |
| ③ 추월 실행 수 | — | 50 | 50 | 50 |
| ③ 추월 성공률 | ≥ 80 % | 78 % [64.8, 87.2] **미달** | 86 % [73.8, 93.0] 합격 | 82 % [69.2, 90.2] 합격 |
| ③ 충돌률 | ≤ 10 % | 2 % [0.4, 10.5] 합격 | 14 % [7.0, 26.2] **미달** | 22 % [12.8, 35.2] **미달** |
| 계산 시간 주기 수 (실행 수) | — | 102036 (250) | 119570 (250) | 196179 (250) |
| 계산 시간 평균 / 최저 / 최고 / p95 [ms] | — | 5.7 / 1.1 / 51.7 / 12.8 | 5.6 / 1.5 / 58.3 / 12.5 | 5.3 / 0.9 / 60.1 / 12.4 |
| 25 ms 초과 주기 | ≤ 1 % | 0.11 % 합격 | 0.06 % 합격 | 0.11 % 합격 |

랩타임 비율 = 정지 출발 1랩 / 빈 트랙 정지 출발 최소 시간 (busan 7.06 s, berlin 9.31 s, long 17.36 s). 완주 = 충돌 없이 제한 시간(busan 23.2 s, berlin 35.4 s, long 81.8 s) 안에 1랩.

판정 요약: busan: free 미달, static 합격, overtake 미달, timing 합격; berlin: free 합격, static 합격, overtake 미달, timing 합격; long: free 합격, static 합격, overtake 미달, timing 합격

## 비교 기준

② 부산 같은 배치에서 V1 MPPI(기록값, `data/layouts/busan/layouts.csv`의 `v1_*` 열)와 비교:

| 플래너 | 배치 수 | 완주 | 충돌 |
| --- | --- | --- | --- |
| V1 MPPI (기록) | 100 | 88 % [80.2, 93.0] | 12 % [7.0, 19.8] |
| 최종 (wacFRG) | 100 | 98 % [93.0, 99.4] | 0 % [0.0, 3.7] |

③ 부산 같은 50회에서 추월 요소(F, R, G)를 뺀 `wac`와 비교:

| 플래너 | 실행 수 | 추월 성공 | 충돌 |
| --- | --- | --- | --- |
| wac (F, R, G 없음) | 50 | 54 % [40.4, 67.0] | 28 % [17.5, 41.7] |
| 최종 (wacFRG) | 50 | 78 % [64.8, 87.2] | 2 % [0.4, 10.5] |

## 계획 상태 집계

`infeasible` = 유효 후보와 직전 계획이 모두 제약을 어겨 최대 예측 위반량이 가장 작은 계획을 반환한 주기.

| 평가 | 맵 | 주기 수 | infeasible 주기 | 비율 | infeasible이 있었던 실행 |
| --- | --- | --- | --- | --- | --- |
| 자유 주행 | busan | 37411 | 2 | 0.01 % | 2 / 100 |
| 자유 주행 | berlin | 47421 | 0 | 0.00 % | 0 / 100 |
| 자유 주행 | long | 80474 | 23 | 0.03 % | 18 / 100 |
| 정적 회피 | busan | 39971 | 985 | 2.46 % | 50 / 100 |
| 정적 회피 | berlin | 48084 | 27 | 0.06 % | 8 / 100 |
| 정적 회피 | long | 80149 | 164 | 0.20 % | 30 / 100 |
| 추월 | busan | 24904 | 439 | 1.76 % | 41 / 50 |
| 추월 | berlin | 24315 | 193 | 0.79 % | 18 / 50 |
| 추월 | long | 35806 | 324 | 0.90 % | 35 / 50 |

## 실패 실행

- ② busan L112: 시간 안에 완주 못 함 (t 23.20 s, 진행 11.2 m, 박스 1/3 통과)
- ② busan L171: 시간 안에 완주 못 함 (t 23.20 s, 진행 15.6 m, 박스 1/3 통과)
- ③ busan L59 출발 5: 1랩 안에 추월 못 함
- ③ busan L59 출발 7: 제한 시간 안에 1랩 못 함
- ③ busan L111 출발 1: 1랩 안에 추월 못 함
- ③ busan L111 출발 4: 충돌 t 7.66 s, opponent / path search failure (그룹 follow)
- ③ busan L111 출발 9: 1랩 안에 추월 못 함
- ③ busan L136 출발 5: 1랩 안에 추월 못 함
- ③ busan L136 출발 6: 1랩 안에 추월 못 함
- ③ busan L136 출발 7: 1랩 안에 추월 못 함
- ③ busan L136 출발 8: 1랩 안에 추월 못 함
- ③ busan L136 출발 9: 1랩 안에 추월 못 함
- ③ busan L169 출발 7: 1랩 안에 추월 못 함
- ③ berlin L26 출발 2: 충돌 t 3.93 s, opponent / path search failure (그룹 follow)
- ③ berlin L26 출발 5: 충돌 t 2.45 s, opponent / path search failure (그룹 follow)
- ③ berlin L26 출발 8: 충돌 t 3.74 s, opponent / path search failure (그룹 follow)
- ③ berlin L26 출발 9: 충돌 t 2.90 s, opponent / path search failure (그룹 follow)
- ③ berlin L30 출발 7: 충돌 t 2.31 s, opponent / path search failure (그룹 follow)
- ③ berlin L81 출발 5: 충돌 t 2.62 s, opponent / path search failure (그룹 follow)
- ③ berlin L81 출발 9: 충돌 t 2.09 s, opponent / path search failure (그룹 follow)
- ② long L5: 충돌 (t 16.43 s, 진행 123.9 m, 박스 2/3 통과)
- ② long L35: 충돌 (t 16.37 s, 진행 124.8 m, 박스 2/3 통과)
- ② long L46: 충돌 (t 4.02 s, 진행 36.7 m, 박스 0/3 통과)
- ③ long L26 출발 2: 충돌 t 2.67 s, opponent / path search failure (그룹 follow)
- ③ long L26 출발 4: 충돌 t 14.45 s, static / path search failure (그룹 avoid)
- ③ long L26 출발 5: 충돌 t 3.26 s, opponent / path search failure (그룹 follow)
- ③ long L30 출발 1: 충돌 t 2.67 s, static / path search failure (그룹 follow)
- ③ long L50 출발 1: 충돌 t 2.58 s, opponent / path search failure (그룹 follow)
- ③ long L50 출발 7: 충돌 t 3.29 s, opponent / path search failure (그룹 follow)
- ③ long L50 출발 9: 충돌 t 4.62 s, static / path search failure (그룹 avoid)
- ③ long L61 출발 1: 충돌 t 2.39 s, opponent / path search failure (그룹 follow)
- ③ long L61 출발 2: 충돌 t 3.09 s, static / path search failure (그룹 follow)
- ③ long L81 출발 1: 충돌 t 3.07 s, opponent / path search failure (그룹 follow)
- ③ long L81 출발 2: 충돌 t 3.04 s, static / path search failure (그룹 follow)

- busan 추월 충돌 원인(휴리스틱): opponent / path search failure 1
- berlin 추월 충돌 원인(휴리스틱): opponent / path search failure 7
- long 추월 충돌 원인(휴리스틱): opponent / path search failure 6, static / path search failure 5

계산 시간 측정 PC: Intel(R) Core(TM) Ultra 5 228V (8 논리 코어), Linux 6.18.33.2-microsoft-standard-WSL2, Python 3.8.10. ①②③의 모든 실행을 한 번에 하나씩 돌려 모든 주기(첫 주기 제외)의 거리장 갱신 + 모드 선택 + 계획 시간을 집계.
