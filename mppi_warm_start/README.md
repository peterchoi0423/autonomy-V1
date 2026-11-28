# MPPI warm start 실험

`mppi_v2` 비용함수, 제약, `side_rule=ego`, `speed_clip`을 유지한 채 직전 계획 주변의 좁은 샘플과 PP 주변의 넓은 샘플, 조건부 반대편 틈 후보를 비교하는 연구 코드다. 이 폴더의 `twoscale.py`는 실행 중 `mppi_v2`의 planner와 mode selector에 연결하며, 기존 `mppi_v2` 파일은 변경하지 않는다.

완성된 주행 제어기로 취급하지 않는다. 실험에서 Busan L16은 2랩을 완주했지만 기존 V2가 완주한 L12와 L76은 시간 초과됐다. 실제 여유 5cm 미달도 발생했다. 상세 수치와 실험 조건은 [report.md](report.md), 배치별 결과는 `busan_setA_twoscale.jsonl`, `berlin20_orig.jsonl`, `berlin20_twoscale.jsonl`에 있다. 기존 Busan 결과는 과거 기록이고, Berlin 원본과 TwoScale은 각각 새로 실행했다.

## 실행 환경

Ubuntu VM에서 Python 3.9, `numpy==1.22.0`, `numba==0.60.0`, `llvmlite==0.43.0`, `scipy==1.11.4`, `gym==0.19.0` 및 f110_gym 등 기존 프로젝트 의존성이 필요하다. 아래 f110_gym 경로는 각 환경에 맞게 바꾼다. 원본 실험은 VM의 `/tmp/l16_python39/bin/python3.9`와 `/home/cloudless2112/f1tenth_gym/gym`을 썼다.

```sh
cd mppi_warm_start
export PYTHONPATH=/home/cloudless2112/f1tenth_gym/gym
export NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
python3.9 run_case.py --variant twoscale --map busan --layout 16 \
  --obstacles '6.759,-0.177;8.058,-0.103;24.721,0.024'
```

`--layout`은 결과 파일을 구분하는 이름이며 장애물은 `--obstacles`로 직접 지정한다. `--variant orig`는 같은 시나리오에서 변경 없는 V2를 실행한다. 원본과 동일하게 시뮬레이터 출력은 `../mppi_v2/out/`에 기록한다. 이 경로는 Git에서 제외된다.

`python3.9 bench.py`는 Busan set A 100개와 Berlin 0~19 원본·TwoScale을 실행한다. 배치 완료 결과가 `cases/`에 있으면 건너뛰므로 같은 출력 폴더에서 재실행할 때는 이 동작에 주의한다. `python3.9 validate.py`는 실행된 TwoScale 로그의 샘플 배분과 제약 판정을 확인하고, `python3.9 summarize.py`는 새 결과로 이 폴더의 `report.md`, `metrics.json`, 세 JSONL을 다시 쓴다. 새 실험은 복사본이나 별도 실행 폴더에 저장해 기존 결과와 구분한다.

기록된 지표는 이 배치와 샘플 시드 0에 한정된다. 충돌과 5cm 여유 미달은 구분한다. 시뮬레이터는 계산이 끝날 때까지 기다리므로 측정 시간으로 주행 지연이나 실시간성을 보장할 수 없다.
