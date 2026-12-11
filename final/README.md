# 최종 제출: 샘플링 MPC(MPPI) 정적 장애물 회피와 추월

Team NJS (김민준, 최성빈, 홍성웅). 이 폴더 하나에 최종 플래너, 평가 데이터, 평가 스크립트, 결과가 모두 있습니다.
보고서의 표·GIF와 3절 분석은 아래 명령 하나로 다시 만들어집니다. 저장소의 다른 폴더(`mppi_v2`, `mppi_v3`, `mppi_dev`)는
개발 기록이고 최종 결과에는 쓰지 않습니다. `raceline/`은 최소 시간 라인 생성 코드로, 3절 분석의 OCP가 사용합니다.

## 설치

```
git clone -b final https://github.com/peterchoi0423/autonomy-V1.git   # 기본 브랜치(main)에는 final/이 없음
cd autonomy-V1/final
python -m venv .venv && .venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install "setuptools==65.5.0" "wheel<0.40"            # gym 0.19.0 설치에 필요
pip install -r requirements.txt
```

Python 3.9에서 확인했습니다. GIF는 gym 렌더 창을 녹화하므로 화면이 필요합니다. 창이 열리지 않으면(멀티샘플링을 지원하지
않는 그래픽) f110_gym의 `envs/rendering.py`에서 `Config(sample_buffers=1, samples=4, ...)`를 `0, 0`으로 바꿉니다.
렌더링에만 쓰이는 설정이라 결과에는 영향이 없습니다.

## 재현: 명령 하나

```
python reproduce.py               # 전체: results/*.jsonl, results/tables.md, results/gifs/ + 보고서 3절 분석(analysis/)
python reproduce.py --fresh       # 같은 실행을 빈 results_fresh/에 (커밋된 results/가 있으면 기존 실행은 건너뜀)
python reproduce.py --skip-analysis  # 평가·표·GIF만 (분석은 노트북 기준 2-3시간, casadi 필요: analysis/README.md)
python reproduce.py --quick       # 평가마다 몇 회만: results_quick/ (파이프라인 점검, 약 10분)
python reproduce_overtake.py      # 추월 평가(③ + 비교 기준)만 새 계측으로 다시 실행 + 표 갱신.
                                  # 구 계측 추월 결과는 results/old_timer/로 옮겨 보관, 자유 주행·정적 결과는 그대로 사용
```

| 단계 | 스크립트 | 실행 수 | 결과 파일 |
| --- | --- | --- | --- |
| ① 자유 주행 | `eval/free_drive.py` | 맵 3개 × MPPI 시드 100 | `results/free_<map>.jsonl` |
| ② 정적 장애물 | `eval/static.py` | 맵 3개 × 배치 100 | `results/static_<map>.jsonl` |
| ③ 추월 | `eval/overtake.py` | 맵 3개 × 50회 | `results/overtake_<map>.jsonl` |
| 비교 기준 | `eval/overtake.py --baseline` | 부산 50회 (F, R, G를 뺀 `wac`) | `results/overtake_busan_baseline.jsonl` |
| 표 | `eval/tables.py` | 계산 시간 = ①②③ 모든 실행의 모든 주기 | `results/tables.md`, `results/summary.json` |
| GIF | `eval/gifs.py` | 성공 2개 + 맵별 첫 실패 | `results/gifs/*.gif` |

- 실행은 결정적입니다(MPPI 시드 고정). 다만 numba·CPU에 따라 소수의 실행이 달라질 수 있어, 다른 PC에서는 1–2건 차이가
  날 수 있습니다.
- 결과 파일에 이미 있는 실행은 건너뜁니다. 중간에 멈춰도 다시 실행하면 이어서 돌고, 처음부터 돌리려면 해당 jsonl을 지웁니다.
- 모든 실행을 한 번에 하나씩 돌립니다(`--workers 1`, 기본). 계산 시간은 ①②③ 실행의 모든 주기(첫 주기 제외)로 집계하므로,
  돌리는 동안 다른 프로그램을 닫고 전원을 연결해 둡니다. `--workers`를 2 이상으로 주면 판정은 같지만 표에서 계산 시간이
  무효로 표시됩니다.
- 실행 하나만 보려면: `python planner/run.py --map busan --obstacles "7.847,-0.156;15.264,-0.508;29.402,0.273"`
  (창에서 SPACE 일시정지, ← → 프레임 이동).

## 평가 정의 (설계 리뷰 문서, 2026-11-11, 결과를 보기 전에 고정)

| 평가 | 시나리오 | 합격 기준 (맵마다) |
| --- | --- | --- |
| ① 자유 주행 | 장애물 없음, 정지 출발, 1랩, MPPI 시드 0–99 | 완주율 100 %, 랩타임 비율 평균 ≤ 1.3 |
| ② 정적 장애물 | 0.5 m 박스 3개 배치 100개, MPPI 시드 0, 정지 출발, 1랩 | 충돌률 ≤ 5 %, 랩타임 비율 평균 ≤ 1.4 |
| ③ 추월 | ②의 배치 5개 × 출발 위치 10개, 상대는 5 m 앞에서 고정 경로를 기준 속도 ×0.5로 주행 | 성공률 ≥ 80 %, 충돌률 ≤ 10 % |
| 계산 시간 | ①②③ 모든 실행의 모든 주기, 한 주기 = 거리장 갱신 + 모드 선택(정적 모드, 상대 예측, 추월/추종 판단) + 계획 호출(재계획 포함), 인식(LiDAR 셀 분류, 자차 위치, 상대 가시성·상태 추정)은 제외, 첫 주기(JIT) 제외 | 25 ms 초과 주기 ≤ 1 % |

- 완주 = 충돌 없이 제한 시간(중심선 길이 / 2 m/s: 부산 23.2 s, Berlin 35.4 s, Long 81.8 s) 안에 1랩.
- 랩타임 비율 = 정지 출발 1랩 / 빈 트랙 정지 출발 최소 시간(부산 7.06 s, Berlin 9.31 s, Long 17.36 s).
- 추월 성공 = 자차 뒷바퀴가 상대 앞바퀴보다 앞선 뒤 1 s 동안 충돌 없이 유지, 1랩 안. 완주 상한은 세 맵 모두 30 s.
- 상수와 기준값은 `eval/common.py` 한 곳에 있습니다.

## 폴더 구조

```
final/
  README.md, requirements.txt
  reproduce.py            표와 GIF 전부 (위 단계를 순서대로 실행)
  analysis/               보고서 3절 분석(L97·L112 손실 분해, 추월 충돌 사례): run_analysis.py, analysis/README.md
  reproduce_overtake.py   추월 평가만 다시 실행하고 표 갱신 (계산 시간에 상대 예측·추월 판단 포함 이후;
                          상대 예측은 numba, 틈 검사 11점 좌표 변환은 배열 계산으로 같은 계산을 빠르게 함)
  config.yaml             최종 플래너 설정 (x08_wpsfg2vw4wacFRG) 하나; 모든 평가가 이 설정을 씀
  planner/                플래너 스택 (평가된 코드, 그대로)
  eval/                   평가 스크립트
  data/maps/<map>/        map.png, map.yaml, waypoint_ocp.csv (기준 라인 + 속도), waypoint_nominal_x08.csv
                          (샘플 중심 라인), waypoint.csv (박스 좌표의 기준), opp_paths/ (추월 상대 경로)
  data/layouts/<map>/     layouts.csv (박스 배치 100개; 부산은 V1 MPPI 결과 열 포함)
  results/                결과 jsonl, tables.md, summary.json, gifs/
  out/                    실행 로그 (git에 올리지 않음)
```

### 플래너 모듈 (`planner/`)

한 제어 주기(25 ms)는 `Driver.step`: LiDAR → 장애물 셀·거리장 → 모드 결정 → 샘플 중심 → MPPI입니다.

| 파일 | 역할 |
| --- | --- |
| `run.py` | 시뮬레이터 실행: gym, 박스를 그린 맵, 상대 차량, 로그, 요약 출력. 설정은 `config.yaml`에서 읽음 |
| `driver.py` | 한 주기의 자차 스택: 인지(벽이 아닌 LiDAR 점 = 장애물) → 모드 → 계획 |
| `mode.py` | 모드 결정: normal / avoid (박스 옆 틈 선택) / follow / pass_left / pass_right, 추월 틈 검사 |
| `wpsimple.py` | avoid 모드의 샘플 중심: 관측한 박스와 벽으로 회피 waypoint를 만들고 블록 조향을 맞춤, 경로 검사, warm start |
| `planner.py` | MPPI: 예측 모델(tanh 타이어 동역학 자전거, RK2), 비용, 하드 제약(5 cm 여유, 속도 상한), 가중 평균 |
| `follow_ctl.py` | 추월의 follow 단계: MPPI 대신 차간 거리를 지키는 결정적 제어기 (F) |
| `opponent_est.py` | 상대 인지: LiDAR 가시성, 상태 추정, 레이스라인 수렴 예측 (R) |
| `opponent_path.py` | 추월 평가의 상대 차량: 박스를 피하는 중심선 고정 경로를 pure pursuit로 주행 |
| `reference_line.py` | 기준 라인: 호 길이 s, Frenet ↔ 직교 좌표, 곡률, 트랙 폭 |
| `gym_accel_input.py` | gym 소스를 고치지 않고 자차 입력을 [조향, 가속]으로 바꿈 |

`config.yaml`의 `stack` 항목이 변형 이름의 각 요소를 켭니다. 추월 요소 F, R, G는 상대가 있을 때만 동작하므로, 같은 설정이
자유 주행과 정적 장애물에서는 추월 요소 없이 동작합니다.

### 평가 모듈 (`eval/`)

| 파일 | 역할 |
| --- | --- |
| `common.py` | 경로, 맵별 상수(최소 시간 랩, 제한 시간), 합격 기준, `run.py` 한 번 실행과 결과 파싱, Wilson 구간, 결과 파일 |
| `free_drive.py`, `static.py`, `overtake.py` | 평가 ①, ②, ③ (실행마다 주기별 계산 시간도 기록) |
| `tables.py` | 결과 파일 → `results/tables.md` (판정 표, 계산 시간, 비교 기준, 실패 목록) |
| `gifs.py` | 보고서 GIF |
| `opp_path_gen.py` | 추월 상대 경로 생성과 단독 주행 점검 (경로는 이미 `data/`에 있음) |

## 정리하면서 바뀐 것 (`mppi_v3` 대비)

- `planner/run.py`에서 개발 중 실험 옵션(twoscale, pass-warm, SQP 비교, FTG·MPPI 상대 등)과 그 모듈을 뺐고, 최종 설정을
  명령행 옵션 대신 `config.yaml`에서 읽습니다. 나머지 플래너 모듈은 그대로입니다.
- 정리 전후가 같은지 확인: 같은 시나리오(부산 정적 L97, 부산 추월 L59 출발 2)에서 두 버전의 요약 출력이 계산 시간
  줄을 빼고 한 글자도 다르지 않았습니다.
- 정적 장애물도 추월과 같은 `wacFRG` 설정으로 평가합니다. 이전에 정적 장애물에 쓰던 `wacA`(현재 자세의 여유 위반을
  0.5 s 안에 회복하는 계획 허용)는 최종 설정에 넣지 않았습니다(`stack.allow_cur_viol: false`).
