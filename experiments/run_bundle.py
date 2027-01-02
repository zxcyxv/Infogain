"""조건(모델) M개를 한 묶음으로 동시에 돌리고, 묶음 하나가 시드 1개. 시드는 묶음 단위로 쌓는다.

사용: python -m experiments.run_bundle --seeds 0          # 첫 묶음
      python -m experiments.run_bundle --seeds 1 2        # 시드 추가 (묶음을 순서대로 실행)
      python -m experiments.run_bundle --summary          # 지금까지 쌓인 시드 요약만
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

CONDS = {
    "gru":    ["--core", "gru"],
    "mem_h8": ["--core", "mem", "--mem_heads", "8"],
    "mem_h4": ["--core", "mem", "--mem_heads", "4"],
    "mem_h1": ["--core", "mem", "--mem_heads", "1"],
    # posterior를 관측만으로 (z_t ~ q(z|o_t)). mem은 시간축 병렬 학습
    "gru_obs":    ["--core", "gru", "--post", "obs"],
    "mem_h8_obs": ["--core", "mem", "--mem_heads", "8", "--post", "obs"],
    "mem_h4_obs": ["--core", "mem", "--mem_heads", "4", "--post", "obs"],
    "mem_h1_obs": ["--core", "mem", "--mem_heads", "1", "--post", "obs"],
    # 결정론적 posterior(최빈값) + IG를 nat으로 (쓰기 전후 예측의 KL). 뒤의 이름은 동역학 손실(det_loss)
    "mem_h8_det_kl":    ["--core", "mem", "--mem_heads", "8", "--post", "obs", "--post_det", "true", "--ig_mode", "kl",
                         "--det_loss", "kl"],
    "mem_h8_det_ce":    ["--core", "mem", "--mem_heads", "8", "--post", "obs", "--post_det", "true", "--ig_mode", "kl",
                         "--det_loss", "ce"],
    "mem_h8_det_ce_L3": ["--core", "mem", "--mem_heads", "8", "--post", "obs", "--post_det", "true", "--ig_mode", "kl",
                         "--det_loss", "ce", "--mem_layers", "3"],
    "mem_h8_det_ce_ctx2": ["--core", "mem", "--mem_heads", "8", "--post", "obs", "--post_det", "true", "--ig_mode", "kl",
                           "--det_loss", "ce", "--ctx_len", "2"],
    "mem_h8_det_cerep": ["--core", "mem", "--mem_heads", "8", "--post", "obs", "--post_det", "true", "--ig_mode", "kl",
                         "--det_loss", "ce_rep"],
    "gru_det":    ["--core", "gru", "--post", "obs", "--post_det", "true", "--det_loss", "kl"],
    # 진단: 잠재변수 샘플링 제거 (mode = 이산 최빈값, soft = 확률 그대로)
    "gru_mode":    ["--core", "gru", "--latent", "mode"],
    "mem_h8_mode": ["--core", "mem", "--mem_heads", "8", "--latent", "mode"],
    "mem_h8_soft": ["--core", "mem", "--mem_heads", "8", "--latent", "soft"],
}


def summary(root):
    print(f"\n{'조건':18s} {'시드':>4s} {'상태크기':>8s} {'ms/upd':>7s} {'GB':>5s} | {'repeat':>7s} {'seen':>7s} {'novel':>7s} {'back':>7s} "
          f"| long repeat (구간별)")
    for name in CONDS:
        recs = [json.loads(open(f).readlines()[-1]) for f in sorted(glob.glob(f"{root}/{name}/seed*/log.jsonl"))
                if os.path.getsize(f)]
        if not recs:
            continue
        m = lambda k: np.mean([r[k] for r in recs], 0)
        upd = recs[0]["update"]
        long = " ".join(f"{v:.3f}" for v in m("long_repeat"))
        back = f"{m('acc_back'):7.3f}" if all("acc_back" in r for r in recs) else f"{'-':>7s}"   # 옛 로그엔 없음
        print(f"{name:18s} {len(recs):4d} {recs[0]['state_size']:8d} {m('ms_per_update'):7.0f} {m('peak_gb'):5.1f} | "
              f"{m('acc_repeat'):7.3f} {m('acc_seen'):7.3f} {m('acc_novel'):7.3f} {back} | {long}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--root", default="runs/recall")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--conds", nargs="*", default=list(CONDS))
    args, extra = ap.parse_known_args()
    for seed in args.seeds:
        procs = []
        for name in args.conds:
            out = f"{args.root}/{name}/seed{seed}"
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "-m", "experiments.recall", "--out", out, "--seed", str(seed), *CONDS[name], *extra]
            procs.append((name, subprocess.Popen(cmd, stdout=open(f"{out}/stdout.txt", "w"), stderr=subprocess.STDOUT)))
        for name, p in procs:
            if p.wait() != 0:
                print(f"[실패] {name} seed{seed}: {args.root}/{name}/seed{seed}/stdout.txt 확인")
    summary(args.root)


if __name__ == "__main__":
    main()
