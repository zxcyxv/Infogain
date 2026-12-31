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
