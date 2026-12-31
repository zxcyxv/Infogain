"""Stage 0 — 기억 진단 (RL 없음, 월드모델만 학습).

에피소드마다 무작위 격자(벽 + 색 타일)를 만들고 랜덤워크로 돌아다닌다. 관측은 에이전트 주변 3x3.
한 칸 움직이면 3칸이 새로 드러나는데, 그 3칸을 "관측 전(prior)" 예측으로 맞히는 정확도를 잰다.
  repeat : 같은 칸에서 같은 행동을 전에 한 적 있음   → 연상 기억으로 맞힐 수 있음
  seen   : 전이는 처음이지만 드러나는 칸은 전에 봄     → 공간 지도가 있어야 맞힘
  novel  : 처음 보는 칸 포함                           → 원리상 찍기 수준 (기준선)
  back   : seen 중에서 직전 이동을 바로 되돌리는 경우   → 두 스텝 전에 본 것. "되돌아가면 원래 자리"라는 규칙이 필요

사용: python -m experiments.recall --out runs/recall/mem_h8/seed0 --updates 4000 --core mem --mem_heads 8
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

from memdreamer.agent import Agent
from memdreamer.config import Config

OY = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1])
OX = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1])
DY, DX = torch.tensor([-1, 1, 0, 0]), torch.tensor([0, 0, -1, 1])          # 북, 남, 서, 동
NEW = torch.zeros(4, 9, dtype=torch.bool)                                   # 행동별로 새로 드러나는 창 위치
NEW[0, [0, 1, 2]] = NEW[1, [6, 7, 8]] = NEW[2, [0, 3, 6]] = NEW[3, [2, 5, 8]] = True
REV = torch.tensor([1, 0, 3, 2])                                            # 반대 방향 행동


def gen_episodes(E, T, size, colors, wall_p, device, gen):
    """E개 에피소드를 한꺼번에 생성 (시간축만 순차). 타입 0 = 벽, 1..colors = 색 타일."""
    oy, ox, dy, dx, new, rev = (t.to(device) for t in (OY, OX, DY, DX, NEW, REV))
    ar = torch.arange(E, device=device)
    grid = torch.randint(1, colors + 1, (E, size, size), device=device, generator=gen)
    wall = torch.rand((E, size, size), device=device, generator=gen) < wall_p
    wall[:, 0] = wall[:, -1] = True
    wall[:, :, 0] = wall[:, :, -1] = True
    wall[:, size // 2, size // 2] = False                                   # 빈 칸이 최소 하나는 있도록
    grid[wall] = 0
    start = torch.multinomial((grid > 0).flatten(1).float(), 1, generator=gen).squeeze(1)
    y, x = start // size, start % size
    acts = torch.randint(0, 4, (E, T), device=device, generator=gen)
    seen = torch.zeros(E, size, size, dtype=torch.bool, device=device)
    done = torch.zeros(E, size, size, 4, dtype=torch.bool, device=device)   # (칸, 행동) 수행 이력
    types, newmask, cats = [], [], []
    for t in range(T):
        if t == 0:
            moved = rep = back = torch.zeros(E, dtype=torch.bool, device=device)
            nm = torch.zeros(E, 9, dtype=torch.bool, device=device)
        else:
            a = acts[:, t]
            ny, nx = y + dy[a], x + dx[a]
            back = moved & (a == rev[acts[:, t - 1]])                       # 직전에 실제로 움직였고 이번에 그 반대로
            moved = grid[ar, ny, nx] > 0
            rep = done[ar, y, x, a] & moved
            back = back & moved & ~rep
            done[ar, y, x, a] = True
            y, x = torch.where(moved, ny, y), torch.where(moved, nx, x)
            nm = new[a] & moved[:, None]
        yy, xx = y[:, None] + oy, x[:, None] + ox
        known = (seen[ar[:, None], yy, xx] | ~nm).all(1)
        seen[ar[:, None], yy, xx] = True
        types.append(grid[ar[:, None], yy, xx]); newmask.append(nm)
        cats.append(torch.stack([rep, moved & known & ~rep, moved & ~known, back], -1))
    types = torch.stack(types, 1)                                           # (E,T,9)
    prev_action = F.one_hot(acts, 4).float()
    prev_action[:, 0] = 0.0
    is_first = torch.zeros(E, T, dtype=torch.bool, device=device)
    is_first[:, 0] = True
    return dict(obs=F.one_hot(types, colors + 1).flatten(-2).float(), prev_action=prev_action,
                is_first=is_first, reward=torch.zeros(E, T, device=device), cont=torch.ones(E, T, device=device),
                types=types, newmask=torch.stack(newmask, 1), cats=torch.stack(cats, 1))   # cats (E,T,4)


@torch.no_grad()
def evaluate(agent, data, colors, bins=1):
    """prior 예측(o_t를 보기 전)으로 새로 드러난 칸을 맞힌 비율. 범주 × 시간 구간별."""
    with agent.autocast():
        out, _ = agent.rssm.observe(agent.encoder(data["obs"]), data["prev_action"], data["is_first"],
                                    keep_state=False)
        z_hat = F.one_hot(out["prior"].argmax(-1), agent.rssm.classes).flatten(-2).float()
        pred = agent.decoder(torch.cat([out["h"], z_hat], -1)).float()
    hit = (pred.unflatten(-1, (9, colors + 1)).argmax(-1) == data["types"]) & data["newmask"]   # (E,T,9)
    T = hit.shape[1]
    tbin = F.one_hot(torch.arange(T, device=hit.device) * bins // T, bins).float()           # (T,bins)
    cats = data["cats"].float()                                                               # (E,T,3)
    num = torch.einsum("et,etc,tb->cb", hit.sum(-1).float(), cats, tbin)
    den = torch.einsum("et,etc,tb->cb", data["newmask"].sum(-1).float(), cats, tbin)
    post = out["post"]
    # 놀람 [nat]: 실제로 들어온 코드를 prior가 얼마나 못 맞혔나. 결정론적 코드면 -log p(code), 아니면 KL(q ‖ p)
    target = F.one_hot(post.argmax(-1), post.shape[-1]).float() if agent.cfg.post_det else post
    surp = (target * (target.clamp_min(1e-8).log() - out["prior"].log())).sum((-2, -1))
    per_cat = lambda x: (torch.einsum("et,etc->c", x.float(), cats) / cats.sum((0, 1)).clamp_min(1)).cpu()
    return dict(acc=(num / den.clamp_min(1)).cpu(),                                           # (3,bins)
                ig=per_cat(out["ig"]), surp=per_cat(surp),
                post_ent=-(post * post.log()).sum((-2, -1)).mean().item(),        # nats (최대 stoch·ln(classes))
                flip=(1.0 - post.max(-1).values).mean().item())                   # 샘플이 최빈값과 다를 확률/변수


def main():
    argv, extra = sys.argv[1:], dict(out="runs/recall/tmp", updates=4000, eval_every=500, size=9, colors=4,
                                     wall_p=0.2, pool=250, long_len=256, latent="sample")
    rest = []
    for k, v in zip(argv[::2], argv[1::2]):
        name = k.lstrip("-")
        if name in extra:
            extra[name] = type(extra[name])(v)
        else:
            rest += [k, v]
    cfg = Config.from_args(rest)
    X = type("X", (), extra)
    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.device)
    gen = torch.Generator(dev).manual_seed(cfg.seed)
    egen = torch.Generator(dev).manual_seed(12345)                      # 평가셋은 모든 조건·시드 공통
    mk = lambda E, T, g: gen_episodes(E, T, X.size, X.colors, X.wall_p, dev, g)
    ev_short, ev_long = mk(1024, cfg.seq_len, egen), mk(256, X.long_len, egen)

    agent = Agent(cfg, (9 * (X.colors + 1),), 4, True).to(dev)
    wm_params = sum(p.numel() for p in agent.wm_modules.parameters())
    if X.latent != "sample":                 # 진단용: 잠재변수 샘플링 노이즈 제거 (mode: 이산 최빈값, soft: 확률 그대로)
        def deterministic(p):
            if X.latent == "soft":
                return p.flatten(-2)
            hard = F.one_hot(p.argmax(-1), p.shape[-1]).to(p.dtype)
            return (hard + p - p.detach()).flatten(-2)
        agent.rssm.sample = deterministic
    os.makedirs(X.out, exist_ok=True)
    log = open(os.path.join(X.out, "log.jsonl"), "w")
    names = ("repeat", "seen", "novel", "back")
    torch.cuda.reset_peak_memory_stats()
    t0, losses, pool = time.time(), [], None
    for u in range(1, X.updates + 1):
        i = (u - 1) % X.pool
        if i == 0:                                                        # 매번 새 데이터 (풀 단위로 일괄 생성)
            pool = mk(X.pool * cfg.batch_size, cfg.seq_len, gen)
        sl = slice(i * cfg.batch_size, (i + 1) * cfg.batch_size)
        _, m = agent.train_wm({k: v[sl] for k, v in pool.items()}, keep_state=False)
        losses.append(m["wm/loss"])
        if u % X.eval_every == 0 or u == X.updates:
            ev = evaluate(agent, ev_short, X.colors)
            acc_s, acc_l = ev["acc"], evaluate(agent, ev_long, X.colors, bins=X.long_len // cfg.seq_len)["acc"]
            rec = dict(update=u, loss=torch.stack(losses).mean().item(), time=time.time() - t0,
                       ms_per_update=(time.time() - t0) / u * 1e3,
                       peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                       wm_params=wm_params, state_size=agent.rssm.state_size,
                       post_ent=ev["post_ent"], flip=ev["flip"],
                       **{f"ig_{n}": ev["ig"][c].item() for c, n in enumerate(names)},
                       **{f"surp_{n}": ev["surp"][c].item() for c, n in enumerate(names)},
                       **{f"acc_{n}": acc_s[c, 0].item() for c, n in enumerate(names)},
                       **{f"long_{n}": acc_l[c].tolist() for c, n in enumerate(names)})
            losses = []
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"[{os.path.basename(os.path.dirname(X.out))}] u{u} loss {rec['loss']:.2f} "
                  f"repeat {rec['acc_repeat']:.3f} seen {rec['acc_seen']:.3f} novel {rec['acc_novel']:.3f} "
                  f"back {rec['acc_back']:.3f} "
                  f"| ig r/s/n/b {rec['ig_repeat']:.3g}/{rec['ig_seen']:.3g}/{rec['ig_novel']:.3g}/{rec['ig_back']:.3g} "
                  f"surp {rec['surp_repeat']:.3g}/{rec['surp_seen']:.3g}/{rec['surp_novel']:.3g} "
                  f"ent {rec['post_ent']:.1f} flip {rec['flip']:.3f} | {rec['ms_per_update']:.0f}ms/upd", flush=True)
    torch.save(agent.state_dict(), os.path.join(X.out, "ckpt.pt"))


if __name__ == "__main__":
    main()
