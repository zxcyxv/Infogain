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
- 층 쌓기: `--mem_layers 3`은 똑같은 층(MLP 하나와 메모리)을 세 번 쌓는다 (`rssm.StackRSSM`). 아래층이 읽은 것이 위층의 키로 들어가고, 보너스·행동별 새로움·적기 끔은 모든 층에 똑같이 걸린다. 기본값 1은 지금까지의 모델과 같다. 아주 작은 모델의 기억 시험만 해 봤고, 실제 크기의 성적은 아직 재지 않았다.

### 실험 1의 결과 (2027-01-01)

조건마다 시드 5개, 10만 스텝, 값은 마지막 2만 스텝의 맞는 칸 도착률이다. 메모리는 헤드 8개 × 32차원이다.

| 조건 | 시드 0~4 | 평균 | IQM | IQM의 95% 구간 |
| --- | --- | --- | --- | --- |
| 제안 `mem_det_look_ig_1e-4` | 0.549, 0.667, 0.673, 0.190, 0.309 | 0.478 | 0.509 | 0.230 ~ 0.671 |
| 보너스 끔 `mem_det_look` | 0.000, 0.239, 0.292, 0.164, 0.000 | 0.139 | 0.135 | 0.000 ~ 0.274 |
| GRU 월드모델 `gru` | 0.118, 0.145, 0.156, 0.165, 0.000 | 0.117 | 0.140 | 0.039 ~ 0.162 |

| 비교 | IQM의 차이 | 95% 구간 |
| --- | --- | --- |
| 제안 − 보너스 끔 | 0.374 | 0.070 ~ 0.614 |
| 제안 − GRU 월드모델 | 0.369 | 0.111 ~ 0.573 |
| 보너스 끔 − GRU 월드모델 | −0.005 | −0.149 ~ 0.162 |

- 제안이 두 비교 상대보다 높고, 두 차이 모두 95% 구간이 0 위에 있다. 보너스 끔과 GRU 월드모델은 구별되지 않는다.
- 단서 2 후보를 모두 들르는 기준 정책은 1.000이다. 제안도 과제를 다 풀지는 못했고 시드에 따라 크게 갈린다.
- β는 이 과제에서 조정하지 않았다. GRU 월드모델은 같은 코드에서 코어만 바꾼 것이고 공식 DreamerV3가 아니다.
- 로그는 `runs/exp1_chain/<조건>/seed<n>/log.jsonl`에 있다. 체크포인트는 저장소에 올리지 않았다.

### 쓰지 않는 것

`experiments/run_tmaze.py`, `memdreamer/tmaze.py`, `tests/test_tmaze.py`, `baselines/`는 Ni 외(NeurIPS 2023)의 T-Maze용이다.
이 과제는 실험 계획에서 뺐다 (이유는 설계서의 "하지 않는 것"). `tests/test_tmaze.py`는 공식 코드(Memory-RL)를 받아 둔 곳을
`MEMORY_RL_DIR`로 알려 줘야 돈다.

### 그 밖의 기록

- `experiments/probes/`: Ni 외 T-Maze에서 원인을 찾을 때 쓴 진단 스크립트 (보상 헤드의 예측, 이력에 따른 상태 차이, 행동별 키의 유사도). 체크포인트가 있어야 돈다. 체크포인트는 저장소에 넣지 않는다.
- `runs/tmaze`, `runs/diag`: 그 과제에서 돌린 실행의 로그. 모두 중간에 멈췄고 이유는 각 폴더의 `STOPPED.txt`에 있다.
- `runs/probe_rope`: 메모리 키에 RoPE를 넣어 본 것 (`--mem_rope true`, 기본값 꺼짐). 단서 연쇄의 제안 조건, 시드 0과 1. 결과는 그 폴더의 `README.md`에 있다.
- `runs/probe_ctx`: 짧은 문맥(`--ctx_len 2`)을 켜 본 것. 단서 연쇄의 제안 조건, 시드 0. 결과는 그 폴더의 `README.md`에 있다.
- `docs/agent_memory/`: 에이전트 메모리 노트의 사본.
