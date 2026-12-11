# 평가 결과

`python reproduce.py`가 만든 표입니다(`eval/tables.py`). 괄호는 Wilson 95 % 신뢰구간이고, 합격 기준은 설계 리뷰 문서(2026-11-11)에서 결과를 보기 전에 정한 값입니다(`eval/common.py`의 `CRITERIA`). 모든 기준을 맵마다 따로 만족해야 합격입니다.

## 맵별 결과와 판정

| 평가 · 지표 | 목표 | busan | berlin | long |
| --- | --- | --- | --- | --- |
| ① 자유 주행 실행 수 | — | — | — | — |
| ① 완주율 | 100 % | — | — | — |
| ① 랩타임 비율 평균 (최대) | ≤ 1.3 | — | — | — |
| ② 정적 장애물 배치 수 | — | — | — | — |
| ② 완주율 | — | — | — | — |
| ② 충돌률 | ≤ 5 % | — | — | — |
| ② 랩타임 비율 평균 (완주) | ≤ 1.4 | — | — | — |
| ③ 추월 실행 수 | — | 50 | 50 | 50 |
| ③ 추월 성공률 | ≥ 80 % | 78 % [64.8, 87.2] **미달** | 86 % [73.8, 93.0] 합격 | 82 % [69.2, 90.2] 합격 |
| ③ 충돌률 | ≤ 10 % | 2 % [0.4, 10.5] 합격 | 14 % [7.0, 26.2] **미달** | 22 % [12.8, 35.2] **미달** |
| 계산 시간 주기 수 (실행 수) | — | — | — | — |
| 계산 시간 평균 / 최저 / 최고 / p95 [ms] | — | — | — | — |
| 25 ms 초과 주기 | ≤ 1 % | — | — | — |

랩타임 비율 = 정지 출발 1랩 / 빈 트랙 정지 출발 최소 시간 (busan 7.06 s, berlin 9.31 s, long 17.36 s). 완주 = 충돌 없이 제한 시간(busan 23.2 s, berlin 35.4 s, long 81.8 s) 안에 1랩.

판정 요약: busan: overtake 미달; berlin: overtake 미달; long: overtake 미달

## 비교 기준

③ 부산 같은 50회에서 추월 요소(F, R, G)를 뺀 `wac`와 비교:

| 플래너 | 실행 수 | 추월 성공 | 충돌 |
| --- | --- | --- | --- |
| wac (F, R, G 없음) | 50 | 54 % [40.4, 67.0] | 28 % [17.5, 41.7] |
| 최종 (wacFRG) | 50 | 78 % [64.8, 87.2] | 2 % [0.4, 10.5] |

## 실패 실행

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
