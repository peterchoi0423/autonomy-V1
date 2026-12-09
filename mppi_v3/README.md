# mppi_v3: 정적 장애물 회피 + 추월 (waypoint nominal, follow 제어기)

`mppi_dev`(노미널 라인 분리)에서 이어서 개발한 버전입니다.

- **정적 장애물 회피:** 장애물을 피하는 waypoint를 만들어 MPPI의 기준입력(nominal)으로 씁니다.
- **추월:** follow 제어기, 상대 예측, 틈 검사를 바꿨습니다.
- **추월 평가용 상대:** 미리 만든 경로를 pure pursuit로 따라갑니다.

새 기능은 모두 명령줄 옵션으로 켜고, 평가한 설정 조합은 `bench/variants.py`에 이름으로 정리되어 있습니다.
`results/`의 결과는 이 폴더 코드로 같은 PC(Windows, Python 3.9)에서 그대로 재현됨을 확인했습니다.
- set A: 0, 1, 17, 171번 배치
- 추월: L59-5, L111-4, L75-0

```
mppi_v3/
  run.py, planner.py, driver.py, mode.py, ...   플래너 (mppi_dev 구조 그대로, 아래 파일 추가)
  wpsimple.py        정적 장애물 회피 waypoint (nominal) + 쪽 검사 + warm start
  follow_ctl.py      추월 단계: follow 제어기 + pass 그룹만 MPPI
  opponent_est.py    상대 추정 / 예측 (CTRV 또는 레이스라인 수렴)
  opponent_path.py   추월 평가용 상대: 경로 생성 + pure pursuit
  config.yaml        플래너 기본 설정 (변형별 차이는 bench/variants.py)
  config_overtake.yaml   추월 수동 실행용 설정 (= x08_wpsfg2vw4wacFRG + 상대 설정)
  bench/variants.py      평가한 변형 정의 + run.py 실행
  bench/bench_set_A.py   정적 장애물 set A 벤치마크
  bench/overtake_eval.py 추월 평가 (5 배치 x 10 출발점)
  bench/opp_path_gen.py  추월 평가용 상대 경로 생성 + 단독 주행 점검
  results/               set A / 추월 결과 (jsonl)
maps/busan/opp_paths/    추월 평가용 상대 경로 opp_L<배치>.csv (x; y; v) + 그림
```

필요 환경은 `mppi_v2/README.md`와 같습니다(f110_gym, numpy, scipy, numba, pyyaml, Pillow). 라인 생성(`raceline/`)에는 casadi가 더 필요합니다.

## 1. 변형 (`bench/variants.py`)

모든 변형의 공통 설정은 아래와 같습니다.
- **레퍼런스:** 레퍼런스, 비용, 속도 상한은 최적 OCP 라인(`waypoint_ocp.csv`)입니다.
- **노미널:** 보수적 OCP 라인 × 0.8(`waypoint_nominal_x08.csv`)입니다.
- **기타:** 속도 클리핑 없음, set A 장애물 좌표의 기준은 `waypoint.csv`(FMTC 라인)입니다.

| 변형 | 내용 |
|---|---|
| `x08_wpsfg2vw4wac` | **정적 기본.** waypoint nominal(`--wp-simple --wp-fit`), 쪽 검사(`--wp-gap-check`), 장애물 근처와 매 주기 warm start(`--wp-warm --warm-all`), 쪽 전환 거리를 필요한 횡이동으로 정함(`--wp-commit-shift`), 속도 추종 비용 × 4, 해 없을 때 직전 계획 사용, 회피 쪽 규칙 `ego` |
| `x08_wpsfg2vw4wacA` | + 현재 자세가 이미 여유를 침범했으면, 그 위반을 0 s에 허용하고 0.5 s 안에 0으로 줄이는 계획만 통과(`--allow-cur-viol`). 기존에는 이때 모든 계획이 불가였습니다 |
| `x08_wpsfg2vw4wacF` | + 추월 단계: follow는 결정적 제어기, pass 그룹만 MPPI(`--follow-ctl`) |
| `x08_wpsfg2vw4wacFR` | + 상대 예측: 자차 레퍼런스 라인으로 수렴하는 pure pursuit 1 s 굴림, 앞보기 1.5 m(`--opp-pred-rl 1.5`) |
| `x08_wpsfg2vw4wacFRG` | + 틈 검사: 상대의 현재 횡위치 ± 반폭(`--gap-now`) |

**변형별 설명**
- **waypoint nominal (`wpsimple.py`)**
  - 관측한 박스 셀을 장애물 단위로 묶고, 장애물마다 지나갈 쪽과 요구 횡위치(가장자리 + 반폭 + 여유)를 정합니다.
  - 장애물 앞뒤로 5차 램프를 두고, 거리장 기준으로 벽과 셀에서 밀어냅니다.
  - 속도 상한은 곡률과 제동 거리로 정합니다.
  - 이 waypoint를 pure pursuit로 따라가는 입력이 MPPI 샘플의 중심이 됩니다.
- **추월 (`mode.py` OvertakeDecider + `follow_ctl.py`)**
  - 상대가 앞쪽 10 m에서 뒤쪽 1 m 사이에 있으면 follow / pass_left / pass_right를 판단합니다.
  - pass는 틈 검사(상대 옆 빈 폭 ≥ 1.1 × 차폭)를 통과한 쪽만 허용하고, 어느 쪽도 안 되면 1 s 동안 follow만 합니다.
  - follow 제어기는 내 정적 waypoint를 따라가며 상대와의 간격을 유지합니다.
    - 속도 목표 = v_상대 + (범퍼 간격 − 0.6 − 0.3 v)
    - 1 s 굴림 검사에서 실패하면 MPPI follow 그룹을 씁니다.
  - pass 그룹은 기준선을 상대 d ± 0.46 m로 옮긴 선을 nominal로 하는 MPPI입니다. 이 nominal은 박스를 모릅니다(4절의 문제 3).

## 2. 결과

### 정적 장애물: set A 100 (busan, 정지 출발, 2랩, 50 s 제한)

| 변형 | 완주 | 충돌 | 멈춤 | 1랩 평균 | flying lap 평균 / 중앙값 | flying ≤ 9.39 s (= 1.4 × OCP 6.706 s) |
|---|---|---|---|---|---|---|
| `x08_wpsfg2vw4wac` | 98 | 0 | 2 (112, 171) | 9.66 s | 9.27 / 9.17 s | 65 |
| `x08_wpsfg2vw4wacA` | **99** | 0 | 1 (112) | 9.67 s | 9.36 / 9.20 s | 65 |

- **A 적용:** 171이 멈춤에서 완주로 바뀌었고, 결과 52/100건은 기존과 완전히 같습니다.
- **flying lap 평균 증가:** 대부분 L1 한 건(10.5 → 19.1 s) 때문입니다. 박스 옆에서 가능한 샘플이 있는데도 MPPI가 정지를 고른 경우입니다.

### 추월: 5 배치 × 10 출발점 = 50건

**조건**
- **배치:** set A에서 rng(0)으로 고른 59, 75, 111, 136, 169입니다.
- **상대:** 자차 5 m 앞에서 출발하고, 속도는 0.5 × OCP 속도이며 자차에 반응하지 않습니다.
- **성공:** 자차 뒷축이 상대 앞축보다 1 s 이상 앞에 있어야 하고, 1랩 안이어야 합니다.
- **종료와 충돌 판정:** 1랩 + 1.05 s에 끝내고, 충돌은 평가 구간 안의 gym 충돌로 셉니다.
- **목표:** 성공 ≥ 80 %, 충돌 ≤ 10 %입니다.
- **상대 주행:** `--opp path`로, 배치마다 만든 경로(중앙선 + 박스 회피)를 pure pursuit로 따라갑니다.

| 변형 | 성공 (95 % CI) | 충돌 (95 % CI) |
|---|---|---|
| `x08_wpsfg2vw4wac` | 54 % | 28 % |
| `x08_wpsfg2vw4wacF` | 52 % (39–65) | 4 % (1–13) |
| `x08_wpsfg2vw4wacFR` | 64 % (50–76) | 10 % (4–21) |
| `x08_wpsfg2vw4wacFRG` | **78 % (65–87)** | **2 % (0–10)** |

- **FRG 배치별 성공:** L59 8, L75 10, L111 7, L136 5, L169 9 (각 10건 중)입니다.
- **FRG 충돌:** L111-4 1건입니다.
- **FRG 실패 10건의 내용**
  - 4건은 랩이 끝난 직후에 앞섰습니다(평가 규칙상 실패).
  - 1건은 follow 제어기가 급제동했습니다(4절의 문제 1).
  - 나머지는 앞서지 못했습니다.
- **상대 주행 방식을 바꾼 이유:**
  - 처음 상대는 FTG(follow the gap, `--opp ftg`)였습니다. 이 상대는 gym 충돌 판정(iTTC) 뒤에 멈추는 등 정상 주행이 안 돼서 경로 상대로 바꿨습니다.
  - 자차와 같은 플래너를 상대로 쓰는 `--opp mppi`도 있지만, 예측이 너무 잘 맞아 평가로는 쓰지 않았습니다(성공 98 %).

## 3. 실행

```bash
cd mppi_v3
# 정적 장애물 1건 (A 변형): 설정 파일을 만들고, 출력된 옵션으로 실행
python bench/variants.py x08_wpsfg2vw4wacA cfg_A.yaml
python run.py --config cfg_A.yaml --waypoint waypoint_ocp.csv --obstacle-frame waypoint.csv --no-speed-clip \
    --nominal waypoint_nominal_x08.csv --wp-simple --wp-fit --wp-gap-check --wp-warm --warm-all --wp-commit-shift \
    --allow-cur-viol --obstacles "5.099,0.064;18.588,0.454;35.042,-0.231" --seed 0

# 추월 1건 (FRG, L59 출발점 5 = s0 20.2, 결과는 실패: 4.2절의 1, 2번 사례)
python run.py --config config_overtake.yaml --waypoint waypoint_ocp.csv --obstacle-frame waypoint.csv --no-speed-clip \
    --nominal waypoint_nominal_x08.csv --wp-simple --wp-fit --wp-gap-check --wp-warm --warm-all --wp-commit-shift \
    --follow-ctl --opp-pred-rl 1.5 --gap-now --opp-path ../maps/busan/opp_paths/opp_L59.csv \
    --obstacles "5.099,0.064;18.588,0.454;35.042,-0.231" --s0 20.2 --seed 0 --sim-time 30 --stop-after-lap 1.05

# 벤치마크 (결과: out/bench/*.jsonl, 이미 있는 배치는 건너뜀)
cd bench
python bench_set_A.py --variant x08_wpsfg2vw4wacA --start 0 --count 100 --workers 8
python overtake_eval.py --variant x08_wpsfg2vw4wacFRG --opp path --workers 8
python overtake_eval.py --variant x08_wpsfg2vw4wacFRG --opp path --summary
```

- **추월 출발점:** `overtake_eval.py`가 배치마다 계산해 실행 전에 출력합니다(`--s0`). 결과 jsonl에는 `s0`로 남습니다.
- **창 조작과 기타 옵션:** `mppi_v2/README.md`를 보세요.
- **로그:** `out/log/out_log_<tag>.npy`에 매 주기 자차, 상대, 모드, 그룹, 상태가 저장됩니다.

### 3.1 Long / Berlin 추월 평가 (발표 결과)

맵은 환경변수로 고릅니다. 출발점·상대 경로·시간 제한은 아래 값으로 돌렸습니다.

| 맵 | `OT_TLIMIT` (1랩 제한 s) | `OT_OPP_TMAX` (상대 경로 생성) | 성공 | 충돌 | 결과 파일 |
|---|---|---|---|---|---|
| busan | 23.2 | 40 | 39/50 (78 %) | 1/50 (2 %) | `results/overtake_x08_wpsfg2vw4wacFRG_opppath.jsonl` |
| berlin | 35.4 | 60 | 43/50 (86 %) | 7/50 (14 %) | `results/overtake_berlin_x08_wpsfg2vw4wacFRG_opppath.jsonl` |
| long | 81.8 | 120 | 41/50 (82 %) | 11/50 (22 %) | `results/overtake_long_x08_wpsfg2vw4wacFRG_opppath.jsonl` |

```bash
cd mppi_v3/bench
# long (berlin: OT_MAP=berlin, layouts/berlin, OT_TLIMIT=35.4, OT_OPP_TMAX=60)
export OT_MAP=long OT_CSV=$HOME/v3_eval/layouts/long/layouts.csv OT_TLIMIT=81.8 OT_OPP_TMAX=120
python3 opp_path_gen.py          # 상대 경로 -> maps/long/opp_paths/ (이미 올려 둠, 다시 만들 필요 없음)
python3 overtake_eval.py --variant x08_wpsfg2vw4wacFRG --opp path --workers 6
python3 overtake_eval.py --variant x08_wpsfg2vw4wacFRG --opp path --summary
```

- **Berlin 출발점:** 출발 직후 박스·코너를 피하려고 `maps/berlin/waypoint.csv`와 `layouts/berlin/`의 s = 0을 옮겼습니다. 원래 파일은 `orig_start/`에 있습니다.
- **waypoint:** 두 맵 모두 `waypoint_ocp.csv`(비용·속도 상한), `waypoint_ocp_cons.csv`(벽 간격 0.1 m OCP), `waypoint_nominal_x08.csv`(= cons × 0.8, 샘플 중심)를 씁니다.
- **결과 jsonl:** `out/bench/`는 git에서 제외되므로 `results/`에 복사해 두었습니다.

## 4. 앞으로 할 일

### 4.1 다른 맵(berlin, long)에서 평가하기

맵 폴더에 아래 파일을 만들면 `run.py --map <맵>`과 변형들이 그대로 동작합니다.
- `waypoint_ocp.csv`
- `waypoint_ocp_cons.csv`
- `waypoint_nominal_x08.csv`

배치 파일 `layouts/<맵>/layouts.csv`의 (s, d)는 `maps/<맵>/waypoint.csv` 기준이고, 변형에 `--obstacle-frame waypoint.csv`가 들어 있어 그대로 맞습니다.

**① 최적 OCP 라인 (`waypoint_ocp.csv`): 레퍼런스, 비용, 속도 상한, 랩타임 기준**
```bash
cd raceline
# 시작점 = maps/<맵>/waypoint.csv 첫 줄의 x, y (s = 0을 기존 라인과 맞춤)
# 방향 = 기존 waypoint.csv의 주행 방향 (지도에서 x 오른쪽, y 위 기준 cw / ccw)
python make_raceline.py ../maps/long/map.yaml --direction ccw --start <x0>,<y0> --out-name waypoint_ocp.csv
```
- **berlin:** `waypoint.csv`가 이미 같은 모델로 푼 OCP 라인입니다(8.571 s). 복사해서 `waypoint_ocp.csv`로 써도 됩니다.
- **long:** `waypoint.csv`가 점질량 속도 프로파일이라 새로 풀어야 합니다.
- **풀이 후 확인할 것:** 랩타임, 벽 여유(정밀 격자 점검 결과가 출력됨), 그림(`raceline.png`)
- **파일 덮어쓰기:** 같은 이름의 csv가 있으면 `--force` 없이는 멈춥니다. 맵 이미지가 png가 아니면 `map.png`와 `map.yaml`을 새로 씁니다.
- **랩타임 기준:** 정적 장애물 목표(랩 ≤ 1.4 × OCP)의 기준이 이 랩타임입니다.

**② 보수적 OCP 라인과 ×0.8 노미널**
```bash
python make_raceline.py ../maps/long/map.yaml --direction ccw --start <x0>,<y0> \
    --vehicle vehicle_conservative.yaml --out-name waypoint_ocp_cons.csv      # 조향 0.30 rad, 벽 여유 0.10 m
# 속도 × 0.8, 같은 경로. --compare: 최적 OCP 속도(플래너 상한) 대비 여유 출력
python scale_profile.py ../maps/long/waypoint_ocp_cons.csv ../maps/long/waypoint_nominal_x08.csv --scale 0.8 \
    --compare ../maps/long/waypoint_ocp.csv
```
노미널이 최적 OCP 속도 상한을 넘는 구간이 없는지 `--compare`로 확인합니다. busan은 최소 여유가 +0.03 m/s였습니다.

**③ 정적 장애물 벤치마크**

지금 `bench_set_A.py`는 busan에 고정되어 있습니다. 다음을 바꿔야 합니다.
- `--map` 인자와 배치 csv 경로 인자를 추가하고(지금 `--layouts`는 배치 번호 선택용) `run_case(..., map_name=)`에 넘깁니다. `variants.run_case`는 이미 `map_name`을 받습니다.
- 요약 함수가 busan에만 있는 `v1_*` 열을 읽으므로, 열이 없으면 건너뛰게 합니다.
- 시뮬레이션 제한 `--sim-time`(기본 50 s)을 맵에 맞게 늘립니다. long은 한 바퀴가 156 m입니다.

**④ 추월 평가**

`overtake_eval.py`와 `opp_path_gen.py`에도 busan이 고정되어 있습니다(`MD`, `CSV`, `T_LIMIT`).
- **배치 선택:** `choose_layouts()`가 배치 csv에서 rng(0)으로 5개를 고릅니다. 같은 규칙을 그대로 쓰면 됩니다.
- **출발점:** `start_positions()`가 기준선을 따라 균등하게 10개를 잡고, 다음 조건을 만족할 때까지 앞으로 옮깁니다.
  - 두 차 사이에 장애물이 없을 것
  - 두 차 모두 장애물에서 2 m 이상 떨어져 있을 것
  - 상대는 5 m 앞에서 출발
- **완주 제한 `T_LIMIT`:** busan은 30 s입니다. 설계 문서의 완주 제한은 중앙선 길이 / 2 m/s입니다(berlin 35.4 s, long 81.8 s).
- **상대 경로 만들기:** `python opp_path_gen.py`
  - 중앙선에서 시작해 박스마다 지나갈 쪽을 정합니다. 박스 옆 틈이 차폭 + 여유보다 넓은 쪽 중, 레퍼런스 라인에서 덜 벗어나는 쪽입니다.
  - 5차 램프로 박스를 피하고, 거리장으로 벽에서 띄웁니다.
  - 속도 = min(0.5 × OCP 속도, 곡률 한계)입니다.
- **상대 경로 점검:** 같은 스크립트가 상대만 10개 출발점에서 1랩씩 달려 보고 표를 출력합니다.
  - 50/50 완주, 충돌 0이어야 씁니다. busan의 최소 여유는 0.047 m였습니다.
  - 실패하면 `opponent_path.py` 상수(BOX_CLEAR 0.20, BODY_CLEAR 0.15, RAMP_MIN 1.5, A_LAT 4 등)를 맵에 맞게 조정합니다.
  - 경로가 맵 폴더의 csv라, 다른 배치의 경로를 잘못 넣으면 상대가 박스에 부딪힙니다.
- **실행:** `overtake_eval.py --opp path`

**⑤ 연산 시간 (설계 기준: 거리장 + 모드 + 계획이 25 ms를 넘는 주기 ≤ 1 %, 첫 주기 제외)**
- 공식 측정은 성능 좋은 PC에서 합니다.
- 다른 작업 없이 한 번에 한 프로세스만(`--workers 1` 또는 `run.py` 직접) 돌리고, `run.py`가 마지막에 출력하는 줄을 봅니다.
  ```
  per control cycle (distance field + mode + plan): mean .. median .. p95 .. max .. ms; within 25 ms: .. %
  ```
- 병렬 벤치마크 중의 시간은 쓰지 않습니다.
- 개발 PC(느림)에서 정적 장애물 10건을 잰 값은 평균 8.1 ms, p95 12.9 ms, 25 ms 초과 0.4 %였습니다.

### 4.2 플래너의 남은 문제 (추월 성공 78 % → 80 % 이상)

1. **follow 제어기가 나란히 있거나 앞섰을 때 급제동합니다** (구현 오류, L59-5).
   - 거리 유지 속도 법칙이 "상대 뒤"를 가정해, gap < 차 길이이면 목표 속도가 0이 됩니다.
   - 고치는 방향: 그때는 waypoint 속도 상한으로 달리게 합니다.
2. **현재 위반 허용(A)을 추월에 아직 적용하지 않았습니다.**
   - L59-5에서는 박스 여유를 1.5 cm 침범한 순간 모든 계획이 불가가 되었습니다.
   - 같은 순간 A를 넣으면 pass가 이어졌습니다.
   - 다음 평가는 FRG + A + 1번 수정입니다.
3. **pass 그룹의 nominal이 정적 장애물을 모릅니다.**
   - MPPI 해가 박스 여유 한계선(0–1 cm)에 붙어서 갑니다.
   - 후보: "정적 waypoint + 상대 구간에서만 횡이동"을 nominal로 쓰기. 예전 박스 방식(`--wp-opp`)은 warm start 없이 시험해서 성공 58 % / 충돌 34 %였습니다.
4. **상대 여유 5 cm가 예측 오차에 비해 작습니다.**
   - 레이스라인 수렴 예측의 오차: 0.5 s 평균 21 cm / p95 48 cm, 1 s 평균 56 cm / p95 100 cm
   - pass의 warm start는 이 한계선에 붙은 계획을 오래 유지하게 할 수 있습니다.
   - 후보: 예측 시간에 따라 커지는 상대 여유, 또는 직전 예측 오차가 크면 pass warm start를 끄기.
5. **pass 쪽을 고를 때 다가오는 커브의 안쪽/바깥쪽을 보지 않습니다.**
   - 헤어핀 바깥쪽 pass는 상대보다 빨라도 기준선 방향으로 밀립니다(L111-1).
6. **MPPI 정지:** 가능한 샘플이 수백 개 있는데도 정지를 고르는 경우가 있습니다(set A L112, A 변형의 L1).

## 5. 주의

- **재현성:** 결과는 seed 0 기준이며, 같은 OS와 패키지에서만 비트 단위로 재현됩니다. 다른 PC나 OS에서는 일부 배치 결과가 바뀔 수 있습니다.
- **옵션 없이 실행:** 기존 동작 그대로입니다. 다만 `run.py`의 기본 레퍼런스는 `waypoint_ocp.csv`이고, FMTC 라인을 쓰려면 `--waypoint waypoint.csv`를 줍니다.
- **나머지 모듈:** `passwarm.py`, `twoscale_nom.py`, `warmstart_mppi.py`, `wpnom*.py`, `wppath.py`, `standpick.py`는 이전 실험용입니다. 위 변형에서는 쓰지 않지만, 옵션으로 켤 수 있게 남겨 두었습니다.
