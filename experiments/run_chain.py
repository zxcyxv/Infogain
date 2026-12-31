"""단서 연쇄 과제(pymdp CueChainingEnv)에서 조건을 묶음으로 돌린다. 묶음 하나가 시드 1개, --chunk개씩 동시에.

사용: python -m experiments.run_chain --seeds 0 --conds mem_det_look_ig_1e-4 gru
      python -m experiments.run_chain --summary
조건 정의는 experiments/run_maze.py의 CONDS를 그대로 쓴다.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

from experiments.run_maze import CONDS

COMMON = ["--env", "cuechain", "--num_envs", "16", "--seq_len", "64", "--batch_size", "16", "--post", "obs",
          "--imag_full_ctx", "true", "--train_ratio", "128", "--steps", "100000", "--prefill", "3200", "--log_every", "5000"]


def summary(root, last=4):
    """마지막 `last`개 로그 구간(기본 2만 스텝)의 평균. Cheese = 맞는 보상 칸 도착, 단서1·2 = 그 단서를 본 에피소드 비율."""
    print(f"\n{'조건':28s} {'시드':>3s} {'스텝':>7s} {'Cheese':>7s} {'Shock':>6s} {'단서1':>5s} {'단서2':>5s} {'길이':>5s} {'IG/스텝':>8s} {'ms/upd':>7s} {'분':>5s}")
    for name in CONDS:
        runs = []
        for f in sorted(glob.glob(f"{root}/{name}/seed*/log.jsonl")):
            recs = [json.loads(l) for l in open(f)]
            if recs:
                tail = recs[-last:]
                avg = lambda k: float(np.mean([r[k] for r in tail if k in r])) if any(k in r for r in tail) else float("nan")
                runs.append((recs[-1]["step"], avg("success"), avg("shock"), avg("cue1"), avg("cue2"), avg("ep_len"),
                             avg("ac/ig_img"), recs[-1]["ms_per_update"], recs[-1]["time"] / 60))
        if runs:
            step, ok, bad, c1, c2, ln, ig, ms, mins = np.mean(runs, 0)
            print(f"{name:28s} {len(runs):3d} {step:7.0f} {ok:7.3f} {bad:6.3f} {c1:5.2f} {c2:5.2f} {ln:5.1f} {ig:8.3g} {ms:7.0f} {mins:5.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--root", default="runs/chain")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--conds", nargs="*", default=[])
    ap.add_argument("--chunk", type=int, default=3)
    args, extra = ap.parse_known_args()
    jobs = [(seed, name) for seed in args.seeds for name in args.conds]
    for i in range(0, len(jobs), args.chunk):                     # chunk개씩 동시에, 끝나면 다음 묶음
        procs = []
        for seed, name in jobs[i:i + args.chunk]:
            out = f"{args.root}/{name}/seed{seed}"
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "train.py", *COMMON, *CONDS[name], "--seed", str(seed), "--logdir", out, *extra]
            procs.append((out, subprocess.Popen(cmd, stdout=open(f"{out}/stdout.txt", "w"), stderr=subprocess.STDOUT)))
        for out, p in procs:
            if p.wait() != 0:
                print(f"[실패] {out}/stdout.txt 확인")
    summary(args.root)


if __name__ == "__main__":
    main()
