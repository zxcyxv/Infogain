"""사용법: python train.py --env CartPole-v1 --logdir runs/cartpole [--key value ...]"""
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from memdreamer.agent import Agent
from memdreamer.config import Config
from memdreamer.envs import make_env
from memdreamer.replay import Replay


def main():
    cfg = Config.from_args(sys.argv[1:])
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    env = make_env(cfg)
    E = env.num_envs
    agent = Agent(cfg, env.obs_shape, env.act_dim, env.discrete).to(device)
    replay = Replay(cfg.replay_capacity, E, env.obs_shape, env.obs_dtype, env.act_dim, cfg.seed)
    os.makedirs(cfg.logdir, exist_ok=True)
    writer = SummaryWriter(cfg.logdir)
    writer.add_text("config", str(asdict(cfg)))
    jlog = open(os.path.join(cfg.logdir, "log.jsonl"), "w")
    t_start, t_train = time.time(), 0.0
    print(f"obs={env.obs_shape} act_dim={env.act_dim} discrete={env.discrete} "
          f"params={sum(p.numel() for p in agent.parameters()) / 1e6:.1f}M device={device}")

    obs = env.reset()
    prev_action = np.zeros((E, env.act_dim), np.float32)
    reward, cont = np.zeros(E, np.float32), np.ones(E, np.float32)
    is_first, prev_done = np.ones(E, bool), np.zeros(E, bool)
    ep_ret, ep_len, ep_ig = np.zeros(E), np.zeros(E, int), np.zeros(E)
    state, credit, updates = None, 0.0, 0
    logs, ep_stats = [], []
    step, next_log, next_ckpt, t0, last_step = 0, cfg.log_every, cfg.ckpt_every, time.time(), 0

    while step < cfg.steps:
        replay.add(obs, prev_action, reward, cont, is_first)
        if step < cfg.prefill:
            action = env.random_action()
        else:
            a, state, ig = agent.act(torch.from_numpy(obs).to(device), torch.from_numpy(prev_action).to(device),
                                     torch.from_numpy(is_first).to(device), state)
            action = a.cpu().numpy()
            ep_ig += ig.cpu().numpy()
        obs, reward, term, trunc = env.step(action)
        step += E

        # NEXT_STEP autoreset: 직전 step이 종료였던 env는 이번 obs가 리셋 관측
        is_first = prev_done
        prev_action = action * ~is_first[:, None]
        cont = 1.0 - term.astype(np.float32)
        ep_ret += reward * ~is_first
        ep_len += ~is_first
        prev_done = term | trunc
        if prev_done.any():
            ep_stats += [(ep_ret[i], ep_len[i], ep_ig[i]) for i in np.flatnonzero(prev_done)]
            ep_ret[prev_done], ep_len[prev_done], ep_ig[prev_done] = 0, 0, 0

        if step >= cfg.prefill and replay.size > cfg.seq_len:
            credit += E * cfg.train_ratio / (cfg.batch_size * cfg.seq_len)
            tt = time.time()
            while credit >= 1.0:
                logs.append(agent.train_step(replay.sample(cfg.batch_size, cfg.seq_len, device)))
                credit -= 1.0
                updates += 1
            t_train += time.time() - tt

        if step >= next_log:
            next_log += cfg.log_every
            sps = (step - last_step) / (time.time() - t0)
            t0, last_step = time.time(), step
            msg = f"step {step} updates {updates} sps {sps:.0f}"
            rec = dict(step=step, updates=updates, time=time.time() - t_start,
                       ms_per_update=t_train / max(updates, 1) * 1e3)
            if ep_stats:
                r, l, g = np.mean(ep_stats, 0)
                rec.update(ep_return=r, ep_len=l, ep_ig=g, episodes=len(ep_stats))
                msg += f" | ep_return {r:.2f} ep_len {l:.0f}"
                ep_stats = []
            if hasattr(env, "pop_stats"):
                for k, v in env.pop_stats().items():
                    if v:
                        rec[k] = float(np.mean(v))
                        msg += f" {k[:4]} {rec[k]:.2f}"
            for k in ("ep_return", "ep_len", "ep_ig", "coverage", "success"):
                if k in rec:
                    writer.add_scalar(f"episode/{k}", rec[k], step)
            if logs:
                keys = sorted(set().union(*logs))                 # 상상 시작점이 없던 업데이트는 ac/* 가 빠져 있다
                mean = {k: torch.stack([m[k].float() for m in logs if k in m]).mean().item() for k in keys}
                rec.update(mean)
                for k, v in mean.items():
                    writer.add_scalar(k, v, step)
                msg += " | " + " ".join(f"{k.split('/')[1]} {v:.3g}" for k, v in mean.items()
                                         if k in ("wm/loss", "wm/kl", "ac/return", "ac/ig_img", "ac/disag_img", "ac/entropy"))
                logs = []
            writer.add_scalar("perf/sps", sps, step)
            jlog.write(json.dumps(rec) + "\n"); jlog.flush()
            print(msg, flush=True)

        if step >= next_ckpt:
            next_ckpt += cfg.ckpt_every
            torch.save({"agent": agent.state_dict(), "step": step, "config": asdict(cfg)},
                       os.path.join(cfg.logdir, "ckpt.pt"))

    torch.save({"agent": agent.state_dict(), "step": step, "config": asdict(cfg)},
               os.path.join(cfg.logdir, "ckpt.pt"))
    env.close()


if __name__ == "__main__":
    main()
