"""정책 입력이 과거를 얼마나 담고 있는가 (저장된 미로 체크포인트, 새 학습 없음, 프로브만 학습).

정책이 행동을 고르는 순간의 입력에서 다음을 읽어내는 프로브를 학습한다:
  행동  : k스텝 전에 한 행동 (4개 중)
  색    : k스텝 전에 서 있던 칸의 색 (4개 중). k ≥ 3이면 대개 지금 창 밖이라 기억이 있어야 맞힌다
  경과  : 마지막으로 새 칸에 들어간 뒤 몇 스텝 지났나 (0 / 1 / 2 / 3-4 / 5-8 / 9+)
비교 기준: 다수 = 가장 흔한 답만 내기, 관측만 = 지금 관측(3x3 창)만 본 프로브 (기억 없이 되는 만큼).

궤적 두 가지: 공통 = 모든 모델이 같은 궤적을 본다 (되돌아가지 않는 무작위 규칙이 행동, 모델은 관측만 따라감),
              자기 = 각 모델이 자기 정책으로 움직인다.

사용: python -m experiments.lag_probe runs/maze200k/random/gru/seed0 runs/maze200k/random/mem_det_look_ig_1e-4/seed0
"""
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.maze_probe import REV, load
from memdreamer.maze import DX, DY

LAGS = (1, 2, 3, 4, 5, 6, 8, 10)
BINS = (1, 2, 3, 5, 9)                                            # 경과 스텝의 구간 경계


@torch.no_grad()
def collect(agent, env, cfg, dev, own, seed=0):
    """env마다 첫 에피소드 하나. 반환: 정책 입력 X (T,E,P), 관측 O (T,E,obs), 행동·색·경과·생존 (T,E)."""
    E, S, ar = env.num_envs, env.S, np.arange(env.num_envs)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    obs = env.reset()
    prev_action, is_first, alive = np.zeros((E, 4), np.float32), np.ones(E, bool), np.ones(E, bool)
    last_a, last_moved, since, state = np.zeros(E, int), np.zeros(E, bool), np.zeros(E, int), None
    X, O, A, C, G, L = [], [], [], [], [], []
    for t in range(cfg.maze_steps):
        y, x = env.y.copy(), env.x.copy()
        with agent.autocast():
            if state is None:
                state = agent.rssm.initial(E, dev)
            W, z, h, _, _ = agent.rssm.obs_step(*state, agent.rssm.in_a(torch.from_numpy(prev_action).to(dev)),
                                               agent.rssm.post_e(agent.encoder(torch.from_numpy(obs).to(dev))),
                                               torch.from_numpy(is_first).to(dev))
            pfeat = agent.policy_feat(W, z, torch.cat([h, z], -1))[0]
            p = agent.actor._params(pfeat).float().cpu().numpy()
        state = (W, z)
        if not own:                                               # 공통 궤적: 열린 방향 중 되돌아가기를 뺀 것에서 균등
            open_ = env.grid[ar[:, None], y[:, None] + DY, x[:, None] + DX] != 0
            back = last_moved[:, None] & (np.arange(4) == REV[last_a][:, None])
            p = (open_ & ~back).astype(float)
            p = np.where(p.sum(1, keepdims=True) > 0, p, open_)
        a = np.minimum((rng.random((E, 1)) * p.sum(1, keepdims=True) > p.cumsum(1)).sum(1), 3)
        X.append(pfeat.float()); O.append(torch.from_numpy(obs).to(dev))
        A.append(a); C.append(env.grid[ar, y, x] - 1); G.append(np.digitize(since, BINS)); L.append(alive.copy())
        prev_action = np.eye(4, dtype=np.float32)[a]
        new = ~env.visited[ar, y + DY[a], x + DX[a]]              # 벽이면 어차피 안 움직인다
        obs, _, term, trunc = env.step(prev_action)
        moved = (env.y != y) | (env.x != x)
        since = np.where(moved & new, 0, since + 1)
        last_a, last_moved, is_first = a, moved, np.zeros(E, bool)
        alive = alive & ~(term | trunc)
        if not alive.any():
            break
    to = lambda v: torch.from_numpy(np.stack(v)).to(dev)
    return torch.stack(X), torch.stack(O), to(A), to(C), to(G), to(L)


def dataset(X, O, A, C, G, L):
    """살아 있는 (t, env)만 펼친다. 타깃 열: 행동 lag별, 색 lag별, 경과. 그 lag가 에피소드 밖이면 -100."""
    T, E = L.shape
    lag = lambda v, k: torch.cat([torch.full((k, E), -100, device=v.device), v[: T - k]]) if k < T else torch.full_like(v, -100)
    Y = torch.stack([lag(A, k) for k in LAGS] + [lag(C, k) for k in LAGS] + [G], -1)   # (T,E,2K+1)
    env = torch.arange(E, device=L.device).expand(T, E)
    return X[L], O[L], Y[L], env[L] < E // 2


def fit(X, Y, tr, sizes, hidden, steps=600):
    """머리 여러 개짜리 프로브 (hidden=0이면 선형: 머리끼리 독립). env 절반으로 학습, 나머지로 평가. 반환: 머리별 정확도."""
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-2
    X = (X - mu) / sd
    torch.manual_seed(0)
    net = (nn.Linear(X.shape[1], sum(sizes)) if not hidden else
           nn.Sequential(nn.Linear(X.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, sum(sizes)))).to(X.device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    Xt, Yt = X[tr], Y[tr]
    for _ in range(steps):
        opt.zero_grad()
        sum(F.cross_entropy(lo, Yt[:, i], ignore_index=-100) for i, lo in enumerate(net(Xt).split(sizes, -1))).backward()
        opt.step()
    with torch.no_grad():
        pred = torch.stack([lo.argmax(-1) for lo in net(X[~tr]).split(sizes, -1)], -1)
    ok, valid = pred == Y[~tr], Y[~tr] >= 0
    return ((ok & valid).sum(0) / valid.sum(0).clamp_min(1)).tolist()


def majority(Y, tr, sizes):
    out = []
    for i, n in enumerate(sizes):
        ytr, yte = Y[tr][:, i], Y[~tr][:, i]
        top = torch.bincount(ytr[ytr >= 0], minlength=n).argmax()
        out.append(((yte == top).sum() / (yte >= 0).sum().clamp_min(1)).item())
    return out


def main():
    dev, E, seed, K = "cuda", 1024, 4321, len(LAGS)
    sizes = [4] * K + [4] * K + [len(BINS) + 1]
    for own in (False, True):
        for path in sys.argv[1:]:
            agent, env, cfg, step = load(path, E, seed, dev)
            X, O, Y, tr = dataset(*collect(agent, env, cfg, dev, own))
            rows = [("다수", majority(Y, tr, sizes)), ("관측만", fit(O, Y, tr, sizes, 512)),
                    ("정책 입력 (선형)", fit(X, Y, tr, sizes, 0)), ("정책 입력 (MLP)", fit(X, Y, tr, sizes, 1024))]
            print(f"\n=== [{'자기 정책' if own else '공통 궤적'}] {path}  (step {step}, 표본 {len(X)}, 입력 {X.shape[1]}차원)")
            for title, sl in (("행동", slice(0, K)), ("색", slice(K, 2 * K))):
                print(f"  k스텝 전 {title:4s}       " + " ".join(f"k={k:<3d}" for k in LAGS))
                for name, r in rows:
                    print(f"    {name:16s} " + " ".join(f"{v:5.3f}" for v in r[sl]))
            print("  새 칸 이후 경과:   " + "  ".join(f"{name} {r[-1]:.3f}" for name, r in rows), flush=True)


if __name__ == "__main__":
    main()
