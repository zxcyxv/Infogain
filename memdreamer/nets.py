import torch
import torch.nn as nn


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


def mlp(inp: int, hidden: int, layers: int, out: int | None = None) -> nn.Sequential:
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden, bias=False), nn.LayerNorm(hidden, eps=1e-3), nn.SiLU()]
        d = hidden
    if out is not None:
        mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


def zero_last(net: nn.Sequential) -> nn.Sequential:
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class TwoHot(nn.Module):
    """symlog 공간의 two-hot 분포 (reward / critic 헤드)."""

    def __init__(self, n: int = 255, low: float = -20.0, high: float = 20.0):
        super().__init__()
        self.register_buffer("bins", torch.linspace(low, high, n), persistent=False)

    def mean(self, logits):
        return symexp((logits.float().softmax(-1) * self.bins).sum(-1))

    def nll(self, logits, target):
        b = self.bins
        x = symlog(target.float()).clamp(b[0], b[-1]).contiguous()
        hi = torch.bucketize(x, b).clamp(1, b.numel() - 1)
        lo = hi - 1
        w = (x - b[lo]) / (b[hi] - b[lo])
        logp = logits.float().log_softmax(-1)
        lp_lo = logp.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
        lp_hi = logp.gather(-1, hi.unsqueeze(-1)).squeeze(-1)
        return -((1 - w) * lp_lo + w * lp_hi)


class ChannelLN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c, eps=1e-3)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvEncoder(nn.Module):
    def __init__(self, shape, depth: int, mults=(1, 2, 4, 8)):
        super().__init__()
        h, w, c = shape
        assert h % 16 == 0 and w % 16 == 0, "이미지 크기는 16의 배수여야 합니다"
        layers = []
        for m in mults:
            layers += [nn.Conv2d(c, depth * m, 4, 2, 1, bias=False), ChannelLN(depth * m), nn.SiLU()]
            c = depth * m
        self.net = nn.Sequential(*layers)
        self.out_dim = c * (h // 16) * (w // 16)

    def forward(self, obs):                       # (..., H, W, C) uint8
        lead = obs.shape[:-3]
        x = obs.reshape(-1, *obs.shape[-3:]).permute(0, 3, 1, 2).float() / 255.0 - 0.5
        return self.net(x).flatten(1).reshape(*lead, -1)


class ConvDecoder(nn.Module):
    def __init__(self, feat_dim: int, shape, depth: int, mults=(1, 2, 4, 8)):
        super().__init__()
        h, w, c_out = shape
        c = depth * mults[-1]
        self.base = (c, h // 16, w // 16)
        self.fc = nn.Linear(feat_dim, c * self.base[1] * self.base[2])
        layers = []
        for m in reversed(mults[:-1]):
            layers += [nn.ConvTranspose2d(c, depth * m, 4, 2, 1, bias=False), ChannelLN(depth * m), nn.SiLU()]
            c = depth * m
        layers.append(nn.ConvTranspose2d(c, c_out, 4, 2, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, feat):                      # → (..., H, W, C), 픽셀/255 - 0.5 스케일
        lead = feat.shape[:-1]
        x = self.net(self.fc(feat).reshape(-1, *self.base))
        return x.permute(0, 2, 3, 1).reshape(*lead, *x.shape[2:], x.shape[1])

    def loss(self, feat, obs):
        target = obs.float() / 255.0 - 0.5
        return ((self(feat).float() - target) ** 2).sum((-3, -2, -1))


class VecEncoder(nn.Module):
    def __init__(self, dim, hidden, layers):
        super().__init__()
        self.net = mlp(dim, hidden, layers)
        self.out_dim = hidden

    def forward(self, obs):
        return self.net(symlog(obs.float()))


class VecDecoder(nn.Module):
    def __init__(self, feat_dim, dim, hidden, layers):
        super().__init__()
        self.net = mlp(feat_dim, hidden, layers, out=dim)

    def forward(self, feat):
        return self.net(feat)

    def loss(self, feat, obs):
        return ((self(feat).float() - symlog(obs.float())) ** 2).sum(-1)
