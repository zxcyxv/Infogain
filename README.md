# MemDreamer — W = [M; A] 메모리 RSSM

DreamerV3의 RSSM에서 GRU를 `W = [M; A]` 통합 메모리 레이어로 교체한 구현.

- `memdreamer/memory.py` — 메모리 셀 (read: `W k`, write: `W += [e; r] rᵀ / (α(1+s))`)
- `memdreamer/rssm.py` — Mode A(`obs_step`/`observe`), Mode B(`img_step`, prior 샘플로 M_img도 갱신)
- `memdreamer/agent.py` — world model 손실, 상상 롤아웃, actor-critic (`r̂ + β·IG + p2e_beta·disag`)
- `memdreamer/p2e.py` — 베이스라인: Plan2Explore 앙상블 불일치 보너스 (K개 MLP를 배치 텐서 연산으로 계산)
- `memdreamer/config.py` — 모든 하이퍼파라미터 (`--key value`로 덮어쓰기)

```
source /venv/main/bin/activate
python -m tests.test_core                      # 수식 검증
python train.py --env CartPole-v1 --logdir runs/cartpole
python train.py --env <id> --compile true      # 스텝 함수 torch.compile
python train.py --env <id> --core gru --p2e_beta 1   # 베이스라인: GRU + P2E 보너스 (--core mem 과도 병용 가능)
```

관측은 벡터(1D) 또는 16의 배수 크기 uint8 이미지(H,W,C)를 지원한다.

## 주의: P2E 베이스라인은 원 프로토콜이 아니다

`--p2e_beta`는 Plan2Explore의 보너스 계산만 옮긴 것이고, **탐험 전용 정책을 따로 두는 원 논문의 학습 방식은
구현하지 않았다** (정책 하나에 과제 보상과 보너스를 더한다). 결과를 P2E와의 비교로 쓸 때는
[docs/p2e_baseline.md](docs/p2e_baseline.md)의 차이를 함께 밝혀야 한다.

## 실험

계획은 Claude Doc "MemDreamer 실험 설계서 v2"에 있고, 설계가 따르는 원칙은 [docs/principles.md](docs/principles.md)에 있다.
생각거리는 [docs/thoughts.md](docs/thoughts.md)에 적는다.

| 실험 | 환경 | 실행 | 기록 |
| --- | --- | --- | --- |
| 1. 단서 연쇄 | pymdp `CueChainingEnv`를 옮긴 것 (`--env cuechain`, `memdreamer/cue_chain.py`) | `python -m experiments.run_chain --seeds 0 1 2 3 4 --conds mem_det_look_ig_1e-4 mem_det_look gru --root runs/exp1_chain` | `runs/exp1_chain` |
| 2. MiniGrid 탐험 | CIG 논문의 세 과제 (`--env MiniGrid-…`, `memdreamer/minigrid_env.py`) | 아직 돌리지 않았다 | |

- 조건 이름: `mem_det_look_ig_1e-4` = 제안 (정보이득 보너스 β = 1e-4), `mem_det_look` = 보너스 끔, `gru` = 코어만 GRU로 바꾼 월드모델.
- 집계 (IQM, 95% 부트스트랩 신뢰구간): `python -m experiments.aggregate --metric success --last 4 runs/exp1_chain/<조건> …`, 두 조건의 차이는 `--diff`.
- 스위치: `--reward_free true` (보상 없는 탐험), `--img_write false` (적기 끔), `--head_look true` (보상 헤드가 행동별 조회를 본다). 기본값은 모두 꺼짐이고, 끈 상태의 결과는 스위치를 넣기 전과 같다 (단서 연쇄 시드 0에서 확인).

### 쓰지 않는 것

`experiments/run_tmaze.py`, `memdreamer/tmaze.py`, `tests/test_tmaze.py`, `baselines/`는 Ni 외(NeurIPS 2023)의 T-Maze용이다.
이 과제는 실험 계획에서 뺐다 (이유는 설계서의 "하지 않는 것"). `tests/test_tmaze.py`는 공식 코드(Memory-RL)를 받아 둔 곳을
`MEMORY_RL_DIR`로 알려 줘야 돈다.

### 그 밖의 기록

- `experiments/probes/`: Ni 외 T-Maze에서 원인을 찾을 때 쓴 진단 스크립트 (보상 헤드의 예측, 이력에 따른 상태 차이, 행동별 키의 유사도). 체크포인트가 있어야 돈다. 체크포인트는 저장소에 넣지 않는다.
- `runs/tmaze`, `runs/diag`: 그 과제에서 돌린 실행의 로그. 모두 중간에 멈췄고 이유는 각 폴더의 `STOPPED.txt`에 있다.
- `docs/agent_memory/`: 에이전트 메모리 노트의 사본.
