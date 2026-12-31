"""단서 연쇄 과제의 기준 정책들 (학습 없음). 과제가 무엇을 요구하는지 보여 주는 눈금.

  random : 5개 행동 균등
  guess  : 단서를 안 보고 가까운 보상 칸(TOP)으로 직행
  sweep  : 단서1을 건너뛰고 2차 단서 후보 4곳을 차례로 들러, 답이 보이면 그 보상 칸으로 (단서2의 답은 기억해야 한다)
  chain  : 단서1 → 알려 준 2차 단서 → 알려 준 보상 칸 (능동추론 데모의 경로, 답 두 개를 기억해야 한다)

사용: python -m experiments.chain_baselines [--chain_steps 20 ...]
"""
import sys

import numpy as np

from memdreamer.config import Config
from memdreamer.cue_chain import COLS, CUE1, CUE2, REWARD, CueChainVecEnv

U, D, L, R = 0, 1, 2, 3


def toward(loc, target):
    """세로 먼저, 그다음 가로 (이 순서면 다른 보상 칸을 밟지 않는다). loc, target: 평탄 인덱스 (E,)."""
    r, c, tr, tc = loc // COLS, loc % COLS, target // COLS, target % COLS
    return np.select([r > tr, r < tr, c > tc, c < tc], [U, D, L, R], 4)


def run(policy, cfg, E=20000, seed=0):
    cfg = Config(**{**cfg.__dict__, "num_envs": E, "seed": seed})
    env, rng = CueChainVecEnv(cfg), np.random.default_rng(seed + 1)
    env.reset()
    flat = lambda rc: np.array(rc) @ np.array([COLS, 1])
    cue1, cue2, rew = flat(CUE1), flat(CUE2), flat(REWARD)
    said1, said2, k = np.full(E, -1), np.full(E, -1), np.zeros(E, int)      # 기억: 단서1의 답, 단서2의 답, sweep 진행
    alive, steps, first = np.ones(E, bool), np.zeros(E), np.zeros(E, int)   # env마다 첫 에피소드만 센다
    for _ in range(cfg.chain_steps):
        _, o1, o2, _ = env.obs_index()
        said1, said2 = np.where(o1 > 0, o1 - 1, said1), np.where(o2 > 0, o2 - 1, said2)
        k = np.where((env.loc == cue2[k.clip(0, 3)]) & (k < 4), k + 1, k)   # 지금 후보에 도착했으면 다음 후보로
        if policy == "random":
            a = rng.integers(0, 5, E)
        elif policy == "guess":
            a = toward(env.loc, np.full(E, rew[0]))
        elif policy == "sweep":
            a = toward(env.loc, np.where(said2 >= 0, rew[said2.clip(0)], cue2[k.clip(0, 3)]))
        else:
            a = toward(env.loc, np.where(said2 >= 0, rew[said2.clip(0)], np.where(said1 >= 0, cue2[said1.clip(0)], cue1)))
        _, _, term, trunc = env.step(np.eye(5, dtype=np.float32)[a])
        steps += alive
        done = alive & (term | trunc)
        first[done] = env.first[done]                                       # 보상 칸 첫 결과: 0 없음, 1 Cheese, 2 Shock
        alive &= ~done
        if not alive.any():
            break
    ok, bad = (first == 1).mean(), (first == 2).mean()
    return ok, bad, 1 - ok - bad, ok - cfg.chain_shock * bad, steps.mean()


if __name__ == "__main__":
    cfg = Config.from_args(["--env", "cuechain", *sys.argv[1:]])
    print(f"제한 {cfg.chain_steps}스텝, Shock 벌점 {cfg.chain_shock}")
    print(f"{'정책':8s} {'Cheese':>7s} {'Shock':>7s} {'미도착':>6s} {'평균 보상':>8s} {'길이':>6s}")
    for p in ("random", "guess", "sweep", "chain"):
        ok, bad, none, ret, n = run(p, cfg)
        print(f"{p:8s} {ok:7.3f} {bad:7.3f} {none:6.3f} {ret:8.3f} {n:6.1f}")
