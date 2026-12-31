"""저장된 미로 체크포인트를 같은 미로들에서 굴려 행동을 뜯어본다 (새 학습 없음, 프로브만 학습).

재는 것
  1. 성공률, 피할 수 있었던 즉시 되돌아가기 비율, 새 칸 진입 비율
  2. 같은 정책에서 즉시 되돌아가기만 막았을 때의 성공률
  3. 정책 입력에서 직전 이동 방향을 읽어낼 수 있는가 (선형 / MLP 프로브)
  4. (mem) 행동 종류별 새로움: 행동별 조회의 Σ log(1+s(a)), 한 스텝 상상의 정보이득
  5. (mem) 실제 관측에서 잰 정보이득이 전이 종류별로 얼마나 다른가
  6. 월드모델의 한 스텝 예측: 지금 상태에서 행동 4개 각각을 했을 때의 다음 관측을 맞히는가 (정답은 격자에서 계산)

행동 종류 (그 칸에서 그 행동을 하면): wall 벽 / repeat 전에 한 전이 / back 방금 온 길을 되돌아감 (처음 하는 전이) /
  seen 처음 하는 전이지만 드러나는 칸은 다 본 것 / novel 처음 보는 칸이 드러남

사용: python -m experiments.maze_probe runs/maze200k/random/mem_det_look_ig_1e-4/seed0 runs/maze200k/random/gru/seed0
"""
import sys
from dataclasses import fields

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from memdreamer.agent import Agent
from memdreamer.config import Config
from memdreamer.maze import DX, DY, OX, OY, MazeVecEnv

REV = np.array([1, 0, 3, 2])                                     # 반대 방향 (북↔남, 서↔동)
NEW = np.stack([np.flatnonzero((OY == DY[a]) & (DX[a] == 0) | (OX == DX[a]) & (DY[a] == 0)) for a in range(4)])  # (4,3)
CATS = ("wall", "repeat", "back", "seen", "novel")


def auc(pos, neg):
    """P(pos > neg), 순위 기반."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = torch.cat([pos, neg]).argsort().argsort().float() + 1
    return ((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))).item()


def load(path, E, seed, dev):
    ck = torch.load(f"{path}/ckpt.pt", map_location=dev)
    names = {f.name for f in fields(Config)}
    cfg = Config(**{k: v for k, v in ck["config"].items() if k in names})
    cfg.num_envs, cfg.seed, cfg.compile = E, seed, False
    env = MazeVecEnv(cfg)
    agent = Agent(cfg, env.obs_shape, env.act_dim, True).to(dev)
    agent.load_state_dict(ck["agent"])
    return agent.eval(), env, cfg, ck["step"]


@torch.no_grad()
def rollout(agent, env, cfg, dev, block, probe_envs=512, seed=0):
    """env마다 첫 에피소드 하나만. block=True면 피할 수 있는 즉시 되돌아가기를 정책 분포에서 지운다."""
    E, S, ar = env.num_envs, env.S, np.arange(env.num_envs)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    obs = env.reset()
    prev_action, is_first = np.zeros((E, 4), np.float32), np.ones(E, bool)
    alive, result, length = np.ones(E, bool), np.zeros(E), np.zeros(E)
    seen, taken = np.zeros((E, S, S), bool), np.zeros((E, S, S, 4), bool)
    last_a, last_moved, last_cat, state = np.zeros(E, int), np.zeros(E, bool), np.zeros(E, int), None
    mem = cfg.core == "mem"
    n = dict(steps=0, avoidable=0, reversed=0, p_rev=0.0, new_cell=np.zeros(2), steps_half=np.zeros(2),
             pick=np.zeros((2, len(CATS))))                               # 고른 행동의 종류: [novel 대안 있음, 없음]
    look, img, real = ([[] for _ in CATS] for _ in range(3))
    hit = np.zeros((2, len(CATS), 2))                                     # [새 3칸 / 9칸] × 종류 × [맞힘, 전체]
    T_ = cfg.maze_colors + 2
    X, Y = [], []
    for t in range(cfg.maze_steps):
        y, x = env.y.copy(), env.x.copy()
        seen[ar[:, None], y[:, None] + OY, x[:, None] + OX] = True
        with agent.autocast():
            if state is None:
                state = agent.rssm.initial(E, dev)
            W, z, h, _, ig = agent.rssm.obs_step(*state, agent.rssm.in_a(torch.from_numpy(prev_action).to(dev)),
                                                agent.rssm.post_e(agent.encoder(torch.from_numpy(obs).to(dev))),
                                                torch.from_numpy(is_first).to(dev))
            feat = torch.cat([h, z], -1)
            pfeat, pre = agent.policy_feat(W, z, feat)
            p = agent.actor._params(pfeat).float().cpu().numpy()
        state = (W, z)
        # 행동 4개의 종류 (E,4)
        ny, nx = y[:, None] + DY, x[:, None] + DX
        open_ = env.grid[ar[:, None], ny, nx] != 0
        was = taken[ar, y, x]
        back = last_moved[:, None] & (np.arange(4) == REV[last_a][:, None]) & open_
        ry, rx = (ny[:, :, None] + OY[NEW]).clip(0, S - 1), (nx[:, :, None] + OX[NEW]).clip(0, S - 1)
        known = seen[ar[:, None, None], ry, rx].all(-1)
        cat = np.select([~open_, was, back, known], [0, 1, 2, 3], 4)
        avoidable = alive & back.any(1) & (open_ & ~back).any(1)          # 되돌아가기 말고도 열린 방향이 있다
        n["p_rev"] += (p * back).sum(1)[avoidable].sum()
        if block:
            p = np.where(avoidable[:, None] & back, 0.0, p)
        a = np.minimum((rng.random((E, 1)) * p.sum(1, keepdims=True) > p.cumsum(1)).sum(1), 3)
        n["steps"] += alive.sum(); n["avoidable"] += avoidable.sum(); n["reversed"] += (avoidable & back[ar, a]).sum()
        has_novel = (cat == 4).any(1)
        for i, m in enumerate((avoidable & has_novel, avoidable & ~has_novel)):
            n["pick"][i] += np.bincount(cat[ar, a][m], minlength=len(CATS))
        half = int(t >= cfg.maze_steps // 2)
        n["steps_half"][half] += alive.sum()
        n["new_cell"][half] += (alive & open_[ar, a] & ~env.visited[ar, ny[ar, a], nx[ar, a]]).sum()
        live = torch.from_numpy(alive).to(dev)
        # 월드모델 한 스텝 예측 (prior 최빈값 → 디코더), 행동 4개 각각. 정답: 열려 있으면 옮겨간 칸의 창, 벽이면 제자리
        ty, tx = np.where(open_, ny, y[:, None]), np.where(open_, nx, x[:, None])
        truth = env.grid[ar[:, None, None], ty[:, :, None] + OY, tx[:, :, None] + OX]             # (E,4,9)
        with agent.autocast():
            Sr = agent.rssm.reset(W, None)
            hs = torch.stack([agent.rssm.core(Sr, z, agent.rssm.in_a(F.one_hot(torch.full((E,), b, device=dev), 4).float()))[0]
                              for b in range(4)], 1)                                              # (E,4,h)
            zh = F.one_hot(agent.rssm.probs(agent.rssm.prior(hs)).argmax(-1), agent.rssm.classes).flatten(-2).to(hs.dtype)
            pred = agent.decoder(torch.cat([hs, zh], -1)).float().unflatten(-1, (9, T_)).argmax(-1).cpu().numpy()
        ok = pred == truth                                                                        # (E,4,9)
        ok3 = np.take_along_axis(ok, np.broadcast_to(NEW, (E, 4, 3)), 2).all(-1)
        for i, o in enumerate((ok3, ok.all(-1))):
            hit[i, :, 0] += np.bincount(cat[alive].ravel(), weights=o[alive].ravel(), minlength=len(CATS))
            hit[i, :, 1] += np.bincount(cat[alive].ravel(), minlength=len(CATS))
        if mem and t > 0:                                                 # 이번 스텝의 실제 IG는 직전에 한 전이의 것
            for c in range(len(CATS)):
                real[c].append(ig.float()[live & torch.from_numpy(last_cat == c).to(dev)])
        if mem:
            cat_t = torch.from_numpy(cat).to(dev)
            if pre is not None:
                nov = torch.log1p(pre[1][2].float()).sum(-1)              # (E,4) 조회의 새로움
                for c in range(len(CATS)):
                    look[c].append(nov[live.unsqueeze(1) & (cat_t == c)])
            with agent.autocast():                                        # 한 스텝 상상의 정보이득, 행동 4개 각각
                gi = torch.stack([agent.rssm.img_step(W, z, F.one_hot(torch.full((E,), b, device=dev), 4).float())[3]
                                  for b in range(4)], 1).float()
            for c in range(len(CATS)):
                img[c].append(gi[live.unsqueeze(1) & (cat_t == c)])
        sel = alive[:probe_envs] & last_moved[:probe_envs]                # 프로브: 직전에 실제로 움직인 스텝만
        X.append(torch.cat([pfeat, feat], -1)[:probe_envs][torch.from_numpy(sel).to(dev)].float())
        Y.append(torch.from_numpy(np.stack([last_a[:probe_envs], np.arange(probe_envs)], 1)[sel]).to(dev))
        taken[ar, y, x, a] = True
        prev_action = np.eye(4, dtype=np.float32)[a]
        obs, _, term, trunc = env.step(prev_action)
        done = alive & (term | trunc)
        result[done], length[done] = term[done], t + 1
        last_a, last_moved, last_cat = a, (env.y != y) | (env.x != x), cat[ar, a]
        is_first, alive = np.zeros(E, bool), alive & ~done
        if not alive.any():
            break
    cat_all = lambda xs: [torch.cat(v) if v else torch.empty(0, device=dev) for v in xs]
    return dict(success=result.mean(), length=length.mean(), rev_rate=n["reversed"] / max(n["avoidable"], 1),
                p_rev=n["p_rev"] / max(n["avoidable"], 1), avoidable=n["avoidable"] / n["steps"],
                new_cell=n["new_cell"] / n["steps_half"], pick=n["pick"], hit=hit[..., 0] / hit[..., 1].clip(1), look=cat_all(look), img=cat_all(img), real=cat_all(real),
                X=torch.cat(X), Y=torch.cat(Y), pdim=pfeat.shape[-1])


def probe(X, Y, envs, hidden, steps=400):
    """정책 입력 X에서 직전 이동 방향(4개 중)을 맞히는 프로브. env 절반으로 학습, 나머지로 평가."""
    y, tr = Y[:, 0], Y[:, 1] < envs // 2
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    X = (X - mu) / sd
    torch.manual_seed(0)
    with torch.enable_grad():
        net = (nn.Linear(X.shape[1], 4) if not hidden else
               nn.Sequential(nn.Linear(X.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, 4))).to(X.device)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
        for _ in range(steps):
            opt.zero_grad()
            F.cross_entropy(net(X[tr]), y[tr]).backward()
            opt.step()
    return (net(X[~tr]).argmax(-1) == y[~tr]).float().mean().item()


def main():
    dev, E, seed = "cuda", 2048, 1234
    for path in sys.argv[1:]:
        agent, env, cfg, step = load(path, E, seed, dev)
        r = rollout(agent, env, cfg, dev, block=False)
        agent, env, cfg, _ = load(path, E, seed, dev)                     # 같은 미로·같은 시작점으로 다시
        b = rollout(agent, env, cfg, dev, block=True)
        print(f"\n=== {path}  (step {step}, 미로 {E}개, 첫 에피소드)")
        print(f"성공률 {r['success']:.3f} (길이 {r['length']:.0f})  →  즉시 되돌아가기를 막으면 {b['success']:.3f} (길이 {b['length']:.0f})")
        print(f"피할 수 있었던 즉시 되돌아가기: 그런 상황이 전체 스텝의 {r['avoidable']:.1%}, 그중 실제로 되돌아간 비율 "
              f"{r['rev_rate']:.1%} (정책이 준 확률 평균 {r['p_rev']:.1%})")
        print(f"새 칸 진입 비율: 전반 {r['new_cell'][0]:.1%}, 후반 {r['new_cell'][1]:.1%}")
        for i, name in enumerate(("처음 보는 칸으로 가는 길이 있을 때", "없을 때")):
            k = r["pick"][i]
            print(f"고른 행동 ({name}, 스텝의 {k.sum() / max(r['pick'].sum(), 1):.0%}): "
                  + "  ".join(f"{c} {v:.1%}" for c, v in zip(CATS, k / max(k.sum(), 1))))
        print("월드모델 한 스텝 예측 (행동 4개 각각, 종류별):")
        print("   새로 드러나는 3칸 전부 맞힘:  " + "  ".join(f"{c} {v:.3f}" for c, v in zip(CATS[1:], r["hit"][0][1:])))
        print("   9칸 전부 맞힘:              " + "  ".join(f"{c} {v:.3f}" for c, v in zip(CATS, r["hit"][1])))
        P = r["pdim"]
        for name, sl in (("정책 입력 전체", slice(0, P)), ("그중 [h, z]만", slice(P, None))):
            print(f"직전 이동 방향 프로브 ({name}, {r['X'][:, sl].shape[1]}차원): 선형 {probe(r['X'][:, sl], r['Y'], 512, 0):.3f}"
                  f"  MLP {probe(r['X'][:, sl], r['Y'], 512, 256):.3f}   (찍기 0.25)")
        for key, title in (("look", "행동별 조회의 새로움 Σlog(1+s)"), ("img", "한 스텝 상상의 정보이득 [nat]"),
                           ("real", "실제 관측의 정보이득 [nat] (직전 전이 종류별)")):
            v = r[key]
            if not sum(len(x) for x in v):
                continue
            print(f"{title}")
            print("   " + "  ".join(f"{c} {x.mean():.2f} (중앙 {x.median():.2f}, n={len(x)})" for c, x in zip(CATS, v) if len(x)))
            print(f"   분리도 P(novel > x):  back {auc(v[4], v[2]):.3f}  seen {auc(v[4], v[3]):.3f}  repeat {auc(v[4], v[1]):.3f}"
                  f"  wall {auc(v[4], v[0]):.3f}")


if __name__ == "__main__":
    main()
