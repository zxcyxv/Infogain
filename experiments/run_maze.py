"""미로 비교: 메모리 / 메모리+정보이득 / GRU (/ GRU+P2E). 한 번에 --chunk 개(기본 3)씩만 동시에 돌리고 순서대로 진행.

보상은 목표 +1 (희소). 탐색 보너스는 잠재 공간에서 잰 값에 계수를 곱해 더한다 (r = r̂ + β·IG, 정규화 없음).
계수가 크면 목표를 피한다: 시간 초과를 종료로 보지 않으므로 살아 있는 가치가 대략 β·(스텝당 평균 IG)/(1-γ)이고,
이 값이 목표 보상 1보다 작아야 한다.

사용: python -m experiments.run_maze --seeds 0 --layouts random --conds mem_det mem_det_ig_1e-4 mem_det_ig_1e-3
      python -m experiments.run_maze --summary
train.py 인자는 뒤에 그대로 붙이면 모든 조건에 적용된다 (예: --steps 200000).
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

COMMON = ["--env", "maze", "--num_envs", "16", "--seq_len", "128", "--batch_size", "16", "--post", "obs",
          "--imag_full_ctx", "true", "--train_ratio", "128", "--steps", "100000",
          "--prefill", "3200", "--log_every", "5000"]
# 결정론적 키(posterior 최빈값) + 쓰기 전후 예측의 KL로 잰 정보이득 (반복 전이에서 0에 가깝다)
DET = ["--core", "mem", "--post_det", "true", "--det_loss", "ce", "--ig_mode", "kl"]
CONDS = {
    "mem_det":          [*DET, "--ig_beta", "0"],
    "mem_det_ig_1e-4":  [*DET, "--ig_beta", "1e-4"],
    "mem_det_ig_1e-3":  [*DET, "--ig_beta", "1e-3"],
    # 정책·가치함수가 행동별로 메모리를 조회 (lookahead)
    "mem_look":             ["--core", "mem", "--ig_beta", "0", "--lookahead", "true"],
    "mem_det_look":         [*DET, "--ig_beta", "0", "--lookahead", "true"],
    "mem_det_look_ig_1e-3": [*DET, "--ig_beta", "1e-3", "--lookahead", "true"],
    "mem_det_look_ig_1e-4": [*DET, "--ig_beta", "1e-4", "--lookahead", "true"],   # 1e-3은 후반에 목표를 피했다
    # 위 조건 + 예측기가 직전 2스텝에 쓴 (키, 값)을 문맥으로 본다 (되돌아가기 같은 짧은 규칙을 가중치가 배우도록)
    "mem_det_look_ctx2_ig_1e-4": [*DET, "--ig_beta", "1e-4", "--lookahead", "true", "--ctx_len", "2"],
    "mem_det_look_ctx6_ig_1e-4": [*DET, "--ig_beta", "1e-4", "--lookahead", "true", "--ctx_len", "6"],   # GRU의 h는 5~6스텝을 담는다
    # 옛 샘플 키 + 조회 + 정보이득. 샘플 키에서는 KL 정보이득의 크기가 학습 중 수십 배 변해 고정 계수를 맞출 수 없다
    # → 이동평균으로 나눠 스텝당 평균 보너스를 7e-4로 고정 (새 키의 계수 1e-4와 같은 세기, 살아 있는 가치 ≈ 0.23 < 1)
    "mem_look_ig":          ["--core", "mem", "--lookahead", "true", "--ig_mode", "kl", "--bonus_norm", "true",
                             "--ig_beta", "7e-4"],
    "gru":              ["--core", "gru", "--ig_beta", "0"],          # 표준 DreamerV3식 (샘플 posterior)
    "gru_p2e_.1":       ["--core", "gru", "--ig_beta", "0", "--p2e_beta", "0.1"],
    "gru_p2e_.01":      ["--core", "gru", "--ig_beta", "0", "--p2e_beta", "0.01"],
    # 이전 묶음 (샘플 키, 가우시안 닫힌 식 IG, 보너스 정규화). 계수가 커서 목표를 피했다
    "mem":              ["--core", "mem", "--ig_beta", "0"],
    "mem_ig_.1":        ["--core", "mem", "--ig_beta", "0.1", "--bonus_norm", "true"],
    "mem_ig_.01":       ["--core", "mem", "--ig_beta", "0.01", "--bonus_norm", "true"],
}
LAYOUTS = {"random": ["--maze_fixed", "false"], "fixed": ["--maze_fixed", "true"]}


def summary(root, last=4):
    """마지막 `last`개 로그 구간(기본 2만 스텝)의 평균."""
    for layout in LAYOUTS:
        rows = []
        for name in CONDS:
            runs = []
            for f in sorted(glob.glob(f"{root}/{layout}/{name}/seed*/log.jsonl")):
                recs = [json.loads(l) for l in open(f)]
                if recs:
                    tail = recs[-last:]
                    avg = lambda k: float(np.mean([r[k] for r in tail if k in r])) if any(k in r for r in tail) else float("nan")
                    # 보상이 목표 +1뿐이라 ep_return이 곧 성공률 (success 키는 최근 로그에만 있다)
                    runs.append((recs[-1]["step"], avg("ep_return"), avg("coverage"), avg("ep_len"), avg("ac/ig_img"),
                                 recs[-1]["ms_per_update"], recs[-1]["time"] / 60))
            if runs:
                rows.append((name, len(runs), *np.mean(runs, 0)))
        if rows:
            print(f"\n[{layout} 미로]  {'조건':20s} {'시드':>3s} {'스텝':>7s} {'성공률':>6s} {'커버리지':>7s} {'길이':>5s} {'IG/스텝':>8s} {'ms/upd':>7s} {'분':>5s}")
            for name, n, step, ret, cov, ln, ig, ms, mins in rows:
                print(f"              {name:20s} {n:3d} {step:7.0f} {ret:6.3f} {cov:7.3f} {ln:5.0f} {ig:8.3g} {ms:7.0f} {mins:5.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--root", default="runs/maze")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--conds", nargs="*", default=list(CONDS))
    ap.add_argument("--layouts", nargs="*", default=list(LAYOUTS))
    ap.add_argument("--chunk", type=int, default=3)
    args, extra = ap.parse_known_args()
    jobs = [(seed, layout, name) for seed in args.seeds for layout in args.layouts for name in args.conds]
    for i in range(0, len(jobs), args.chunk):                     # chunk개씩 동시에, 끝나면 다음 묶음
        procs = []
        for seed, layout, name in jobs[i:i + args.chunk]:
            out = f"{args.root}/{layout}/{name}/seed{seed}"
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "train.py", *COMMON, *LAYOUTS[layout], *CONDS[name], "--seed", str(seed),
                   "--logdir", out, *extra]
            procs.append((out, subprocess.Popen(cmd, stdout=open(f"{out}/stdout.txt", "w"), stderr=subprocess.STDOUT)))
        for out, p in procs:
            if p.wait() != 0:
                print(f"[실패] {out}/stdout.txt 확인")
    summary(args.root)


if __name__ == "__main__":
    main()
