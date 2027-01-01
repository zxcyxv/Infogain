"""T-Maze 실험 (Ni et al., NeurIPS 2023의 공식 환경). 설계서 v2의 실험 1.

Passive: 보너스를 끄고(--ig_beta 0) 기억만 확인한다. Active: 제안(보너스 켬)과 보너스 끔을 비교한다.
모델 설정은 모든 과제에 같고, 길이에 따라 바뀌는 것은 시퀀스 길이와 배치 크기뿐이다 (시퀀스 길이 × 배치 ≈ 2048,
시퀀스가 에피소드 전체를 덮는다: Passive L+1, Active L+3 스텝).

GPU 메모리: 실제 최대 사용은 실행당 7.5~8.7GB인데, PyTorch 할당기가 캐시로 카드 전체(32GB)를 잡는다.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 를 걸면 실제 사용량 근처만 잡으므로 두 개를 동시에 돌릴 수 있다.
이 스크립트가 그 변수를 직접 건다.

실행 순서는 시드 우선이다 (시드 0의 모든 길이 → 시드 1 …). 모든 길이의 첫 결과가 먼저 나온다.

사용: python -m experiments.run_tmaze --variant passive --lengths 250 500 --conds noig --seeds 0 1 2 3 4
      python -m experiments.run_tmaze --summary
train.py 인자는 뒤에 그대로 붙이면 모든 실행에 적용된다 (예: --steps 500000).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

MODEL = ["--core", "mem", "--post", "obs", "--post_det", "true", "--det_loss", "ce", "--ig_mode", "kl",
         "--lookahead", "true", "--imag_full_ctx", "true", "--mem_heads", "4", "--d_key", "512"]
COMMON = [*MODEL, "--train_ratio", "128", "--num_envs", "16", "--prefill", "3200", "--steps", "1000000",
          "--log_every", "10000", "--ckpt_every", "250000"]
# 길이 → (시퀀스 길이, 배치 크기)
SHAPES = {20: (32, 64), 50: (64, 32), 100: (128, 16), 250: (256, 8), 500: (512, 4)}
CONDS = {
    "noig": ["--ig_beta", "0"],          # 보너스 끔
    "ig_1e-4": ["--ig_beta", "1e-4"],
    "ig_3e-4": ["--ig_beta", "3e-4"],
    "ig_1e-3": ["--ig_beta", "1e-3"],
}


def tail_mean(path, key="ep_return", last=10):
    """마지막 `last`개 로그 구간(기본 10만 스텝)에서 에피소드 수로 가중한 평균."""
    recs = [json.loads(l) for l in open(path)]
    tail = [r for r in recs[-last:] if key in r]
    if not tail:
        return None
    w = np.array([r.get("episodes", 1) for r in tail], float)
    return recs[-1]["step"], float(np.sum(w * [r[key] for r in tail]) / w.sum()), recs[-1]["time"] / 60


def summary(root):
    print(f"{'과제':8s} {'길이':>4s} {'조건':10s} {'시드':>3s} {'스텝':>8s} {'리턴':>7s}  시드별 리턴")
    for d in sorted(glob.glob(f"{root}/*/L*/*")):
        variant, length, cond = d.split("/")[-3:]
        runs = [(f, tail_mean(f)) for f in sorted(glob.glob(f"{d}/seed*/log.jsonl"))]
        runs = [(f, r) for f, r in runs if r]
        if runs:
            rets = [r[1] for _, r in runs]
            print(f"{variant:8s} {length[1:]:>4s} {cond:10s} {len(runs):3d} {np.mean([r[0] for _, r in runs]):8.0f} "
                  f"{np.mean(rets):7.3f}  " + " ".join(f"{x:.3f}" for x in rets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["passive", "active"], default="passive")
    ap.add_argument("--lengths", type=int, nargs="*", default=[250, 500])
    ap.add_argument("--conds", nargs="*", default=["noig"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--root", default="runs/tmaze")
    ap.add_argument("--par", type=int, default=2, help="동시에 돌릴 수")
    ap.add_argument("--summary", action="store_true")
    args, extra = ap.parse_known_args()
    if args.summary or not args.seeds:
        return summary(args.root)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    jobs = [(seed, length, cond) for seed in args.seeds for length in args.lengths for cond in args.conds]
    for i in range(0, len(jobs), args.par):                       # par개씩 동시에, 끝나면 다음 묶음
        procs = []
        for seed, length, cond in jobs[i:i + args.par]:
            out = f"{args.root}/{args.variant}/L{length}/{cond}/seed{seed}"
            if os.path.exists(f"{out}/done"):                     # 끝난 실행은 건너뛴다 (이어 돌리기)
                continue
            os.makedirs(out, exist_ok=True)
            seq, batch = SHAPES[length]
            cmd = [sys.executable, "train.py", *COMMON, "--env", f"tmaze_{args.variant}", "--tmaze_length", str(length),
                   "--seq_len", str(seq), "--batch_size", str(batch), *CONDS[cond], "--seed", str(seed),
                   "--logdir", out, *extra]
            with open(f"{out}/cmd.txt", "w") as f:
                f.write(" ".join(cmd) + "\n")
            procs.append((out, subprocess.Popen(cmd, stdout=open(f"{out}/stdout.txt", "w"), stderr=subprocess.STDOUT)))
            time.sleep(5)                                         # 같은 순간에 GPU 메모리를 잡지 않게
        for out, p in procs:
            if p.wait() == 0:
                open(f"{out}/done", "w").close()
            else:
                print(f"[실패] {out}/stdout.txt 확인", flush=True)
        summary(args.root)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
