"""Plan2Explore 베이스라인: 잠재 앙상블 불일치(disagreement) 보너스.

이산 잠재변수판인 dreamerv2/expl.py (Plan2Explore) 를 옮겼다:
    K개 MLP f_k([feat_t, a_{t-1}]) → 타깃_{t+1} (기본 z_{t+1}),  손실 = Σ_k E[½‖f_k - 타깃‖²]  (입력·타깃 stop-gradient)
    disag = mean_차원( std_k f_k )         (모집단 표준편차, log·정규화 없음)
멤버는 Dense+ELU × layers + 선형 출력이고, 서로 다른 점은 초기화뿐이다 (부트스트랩 없음).

K개 멤버는 가중치를 (K, in, out)으로 쌓아 einsum / baddbmm 한 번씩으로 계산한다 (멤버 루프 없음).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Ensemble(nn.Module):
    def __init__(self, inp: int, out: int, models: int, layers: int, units: int):
        super().__init__()
        dims = [inp] + [units] * layers + [out]
        # Keras Dense 기본 초기화와 동일: glorot uniform (멤버별 독립), bias 0
        self.w = nn.ParameterList(nn.Parameter(torch.empty(models, i, o).uniform_(-1.0, 1.0) * (6.0 / (i + o)) ** 0.5)
                                  for i, o in zip(dims[:-1], dims[1:]))
        self.b = nn.ParameterList(nn.Parameter(torch.zeros(models, 1, o)) for o in dims[1:])

    def forward(self, x):
        """x (..., inp), 멤버 간 공유 → 예측 (K, ..., out) fp32."""
        lead = x.shape[:-1]
        x = torch.einsum("ni,kio->kno", x.flatten(0, -2), self.w[0])     # 첫 층: 공유 입력이라 GEMM 한 번
        x = x + self.b[0].to(x.dtype)
        for w, b in zip(self.w[1:], self.b[1:]):                          # 층 깊이만 순차
            x = torch.baddbmm(b, F.elu(x), w)
        return x.to(self.b[0].dtype).unflatten(1, lead)                   # autocast 결과를 fp32로

    def disagreement(self, x, dtype=torch.float16):
        """x (..., inp) → (...). 표준편차는 fp32로 계산한다.
        멤버 간 차이라 순전파의 반올림 잡음이 그대로 바닥값이 된다 (예측 오차 rms: bf16 ~1e-3, fp16 ~1e-4).
        그래서 autocast 중에는 dtype 정밀도로 순전파한다: 기본 fp16은 dreamerv2(mixed_float16)와 같고, fp32면 autocast 해제."""
        dev = x.device.type
        # cache_enabled=False: 바깥 autocast가 다른 dtype으로 캐시해 둔 가중치를 쓰지도, 남기지도 않는다
        with torch.autocast(dev, dtype=dtype, enabled=torch.is_autocast_enabled(dev) and dtype != torch.float32,
                            cache_enabled=False):
            pred = self(x)
        return pred.std(0, correction=0).mean(-1)
