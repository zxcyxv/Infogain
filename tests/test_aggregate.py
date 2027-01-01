"""집계 함수: IQM이 scipy의 잘라낸 평균과 같고, 부트스트랩 구간이 알려진 경우에 맞는지."""
import numpy as np

from experiments.aggregate import boot, ci, iqm


def test_iqm():
    assert iqm([1, 2, 3, 4, 100]) == 3.0                       # 5개: 양쪽 1개씩 버리고 2,3,4
    assert iqm([0, 0, 1, 1, 1, 1, 9, 9]) == 1.0                # 8개: 양쪽 2개씩
    rng = np.random.default_rng(0)
    try:
        from scipy.stats import trim_mean
    except ImportError:
        return
    for n in (5, 8, 10, 17):
        x = rng.normal(size=n)
        assert np.isclose(iqm(x), trim_mean(x, 0.25))


def test_bootstrap():
    x = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    assert tuple(ci(boot(x, iqm, 1000))) == (1.0, 1.0)         # 값이 모두 같으면 구간 폭 0
    rng = np.random.default_rng(1)
    x = rng.normal(3.0, 1.0, 400)
    lo, hi = ci(boot(x, np.mean, 4000))
    assert lo < 3.0 < hi and abs((hi - lo) - 2 * 1.96 / 20) < 0.03   # 평균의 표준오차 1/20


if __name__ == "__main__":
    test_iqm(); test_bootstrap(); print("ok")
