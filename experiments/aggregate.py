"""실행 결과를 시드에 걸쳐 모은다: 평균, IQM, 95% 부트스트랩 신뢰구간, 두 조건의 차이.

IQM과 층화 부트스트랩은 Agarwal et al. (NeurIPS 2021, rliable)의 정의를 따른다:
IQM = 가운데 50% 값의 평균 (scipy.stats.trim_mean(x, 0.25)와 같은 식), 부트스트랩은 과제별로 시드를 복원추출한다.
과제가 하나면 시드의 복원추출과 같다.

값은 실행 하나당 숫자 하나다:
  --metric ep_return   (기본) 마지막 --last개 로그 구간에서 에피소드 수로 가중한 평균 학습 리턴
  --metric cum_success 마지막 로그의 누적 성공 횟수 (MiniGrid)
  --metric success     마지막 --last개 로그 구간의 성공률

사용: python -m experiments.aggregate runs/tmaze/passive/L250/noig runs/tmaze/passive/L500/noig
      python -m experiments.aggregate --diff runs/tmaze/active/L250/ig_1e-4 runs/tmaze/active/L250/noig
조건 폴더 하나 = seed*/log.jsonl 여러 개. --diff는 (첫째 − 둘째)의 신뢰구간을 낸다 (시드를 따로 복원추출).
"""
import argparse
import glob
import json

import numpy as np


def iqm(x, axis=-1):
    """가운데 50%의 평균. rliable과 같이 양쪽에서 floor(0.25·n)개를 잘라낸다."""
    x = np.sort(np.asarray(x, float), axis=axis)
    n = x.shape[axis]
    cut = int(0.25 * n)
    return np.take(x, np.arange(cut, n - cut), axis=axis).mean(axis)


def run_value(path, metric="ep_return", last=10):
    recs = [json.loads(l) for l in open(path)]
    recs = [r for r in recs if metric in r]
    if not recs:
        return None
    if metric == "cum_success":
        return float(recs[-1][metric])
    tail = recs[-last:]
    w = np.array([r.get("episodes", 1) for r in tail], float)
    return float(np.sum(w * [r[metric] for r in tail]) / w.sum())


def load(cond_dir, metric, last, min_step=0):
    vals = []
    for f in sorted(glob.glob(f"{cond_dir}/seed*/log.jsonl")):
        lines = open(f).read().splitlines()
        if not lines or json.loads(lines[-1])["step"] < min_step:
            continue                                               # 아직 안 끝난 실행은 뺀다
        v = run_value(f, metric, last)
        if v is not None:
            vals.append(v)
    return np.array(vals)


def boot(x, stat, n=10000, seed=0):
    """시드를 복원추출한 통계량 n개."""
    rng = np.random.default_rng(seed)
    return stat(x[rng.integers(0, len(x), (n, len(x)))], axis=-1)


def ci(samples, level=0.95):
    return np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--metric", default="ep_return")
    ap.add_argument("--last", type=int, default=10)
    ap.add_argument("--min_step", type=int, default=0, help="이 스텝에 못 미친 실행은 뺀다")
    ap.add_argument("--diff", action="store_true", help="첫째 − 둘째 조건의 차이")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    data = {d: load(d, args.metric, args.last, args.min_step) for d in args.dirs}
    print(f"{'조건':44s} {'n':>2s} {'평균':>8s} {'IQM':>8s}  IQM 95% 구간         시드별")
    for d, x in data.items():
        if len(x) == 0:
            print(f"{d[-44:]:44s}  0"); continue
        lo, hi = ci(boot(x, iqm, args.boot))
        print(f"{d[-44:]:44s} {len(x):2d} {x.mean():8.3f} {iqm(x):8.3f}  [{lo:8.3f}, {hi:8.3f}]  "
              + " ".join(f"{v:.3f}" for v in x))
    if args.diff:
        a, b = (data[d] for d in args.dirs[:2])
        for name, stat in (("평균", np.mean), ("IQM", iqm)):
            d = boot(a, stat, args.boot, 0) - boot(b, stat, args.boot, 1)
            lo, hi = ci(d)
            print(f"차이({name}) = {stat(a, axis=-1) - stat(b, axis=-1):.3f}  95% 구간 [{lo:.3f}, {hi:.3f}]  "
                  f"{'0을 포함하지 않음' if lo > 0 or hi < 0 else '0을 포함함'}")


if __name__ == "__main__":
    main()
