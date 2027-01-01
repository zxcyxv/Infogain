"""RoPE를 넣은 메모리의 검증: python -m pytest tests/test_rope.py

RoPE는 시각 t의 키를 R^t k_t로 돌려 쓰는 것이다. 구현은 키를 그대로 두고 메모리를 한 스텝마다 돌린다(age).
세 계산이 같은 값을 내는지 본다: (가) 미리 돌린 키를 RoPE 없는 셀에 넣은 것, (나) 순차 경로, (다) 병렬 경로.
"""
import torch
import torch.nn.functional as F

from memdreamer.config import Config
from memdreamer.memory import MemoryCell
from memdreamer.rssm import MemRSSM


def _firsts(B, T):
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True; first[1, 7] = True; first[2, 3] = first[2, 15] = True
    return first


def test_rope_three_ways(G=2):
    torch.manual_seed(0)
    B, dv, dk, T, alpha = 3, 6, 8, 20, 0.3
    ref = MemoryCell(dv * G, dk * G, G, alpha, 0.0).double()
    mem = MemoryCell(dv * G, dk * G, G, alpha, 0.0, rope=True, rope_base=100.0).double()
    k_raw = torch.randn(B, T, G * dk, dtype=torch.double)
    V = torch.randn(B, T, G * dv, dtype=torch.double)
    first = _firsts(B, T)
    pos = torch.arange(T, dtype=torch.double)
    k_abs = mem.rot(k_raw.unflatten(-1, (G, dk)), pos.view(1, T, 1)).flatten(-2)      # (가)의 키: R^t k_t
    Wa, Wb = ref.init(B, "cpu").double(), mem.init(B, "cpu").double()
    seq = []
    for t in range(T):
        keep = 1.0 - first[:, t].double()
        Wa, Wb = ref.decay(Wa, keep), mem.decay(Wb, keep)
        _, va, ra, sa, iga = ref.read(Wa, k_abs[:, t])
        kb, vb, rb, sb, igb = mem.read(Wb, k_raw[:, t])
        assert torch.allclose(va, vb, atol=1e-9) and torch.allclose(sa, sb, atol=1e-9) and torch.allclose(iga, igb, atol=1e-9)
        Wa, Wb = ref.write(Wa, V[:, t] - va, ra, sa), mem.write(Wb, V[:, t] - vb, rb, sb)
        assert torch.allclose(mem.age(Wa, float(t)), Wb, atol=1e-9)                    # 절대 틀 → 스텝 t의 틀
        seq.append((kb, vb, sb, igb, Wb))
    k, v_hat, ig, s, W_all, W_last = mem.parallel(k_raw, V, first, True)               # (다): 내부가 fp32
    for t, (kb, vb, sb, igb, Wb) in enumerate(seq):
        assert torch.allclose(k[:, t].double(), kb, atol=1e-5)                         # 밖으로 나가는 키는 돌리기 전 것
        assert torch.allclose(v_hat[:, t].double(), vb, atol=1e-4)
        assert torch.allclose(s[:, t].double(), sb, atol=1e-4) and torch.allclose(ig[:, t].double(), igb, atol=1e-3)
        assert torch.allclose(W_all[:, t].double(), Wb, atol=1e-4), (t, (W_all[:, t].double() - Wb).abs().max())
    assert torch.allclose(W_last.double(), seq[-1][4], atol=1e-4)


def test_rope_meaning():
    """같은 키를 한 번 쓰고 n 스텝 뒤에 다시 읽으면 s = (1 - c²/(1+α))/α, c = kᵀ R^n k. n = 0이면 RoPE 없는 값 1/(1+α)."""
    torch.manual_seed(0)
    dv, dk, alpha = 4, 16, 0.1
    mem = MemoryCell(dv, dk, 1, alpha, 0.0, rope=True).double()
    k_raw = torch.randn(1, dk, dtype=torch.double)
    k, v_hat, r, s, _ = mem.read(mem.init(1, "cpu").double(), k_raw)
    assert torch.allclose(s, torch.full_like(s, 1.0 / alpha))                          # 빈 메모리: 가장 새롭다
    W = mem.write(mem.init(1, "cpu").double(), torch.randn(1, dv, dtype=torch.double), r, s)
    prev = None
    for n in range(0, 12):
        s_n = mem.read(W, k_raw)[3]
        c = (k.unflatten(-1, (1, dk)) * mem.rot(k.unflatten(-1, (1, dk)), float(n))).sum(-1)
        assert torch.allclose(s_n, (1.0 - c.square() / (1.0 + alpha)) / alpha, atol=1e-9), n
        if n == 0:
            assert torch.allclose(s_n, torch.full_like(s_n, 1.0 / (1.0 + alpha)))
        prev = s_n
        W = mem.decay(W)                                                               # 한 스텝 지남
    assert prev.item() > 1.0 / (1.0 + alpha) + 0.5                                     # 시간이 지나면 다시 새것처럼 보인다


def test_rope_parallel_observe():
    """RSSM 수준: RoPE를 켠 병렬 observe == 순차 observe (에피소드 경계 포함)."""
    B, T, A, E = 3, 24, 4, 20
    outs = []
    for par in (False, True):
        torch.manual_seed(0)
        cfg = Config(core="mem", post="obs", mem_parallel=par, hidden=64, d_key=32, d_val=64, mem_heads=4,
                     stoch=8, classes=8, mem_rope=True, mem_rope_base=100.0)
        rssm = MemRSSM(cfg, A, E)
        torch.manual_seed(1)
        embed, act = torch.randn(B, T, E), torch.randn(B, T, A)
        first = torch.zeros(B, T, dtype=torch.bool)
        first[:, 0] = True; first[1, 9] = True; first[2, 5] = first[2, 17] = True
        out, (W, z) = rssm.observe(embed, act, first)
        outs.append((out, W))
    (a, Wa), (b, Wb) = outs
    for k in ("h", "z", "prior", "ig", "W"):
        assert torch.allclose(a[k], b[k], atol=2e-4, rtol=1e-3), (k, (a[k] - b[k]).abs().max())
    assert torch.allclose(Wa, Wb, atol=2e-4)


def test_rope_lookahead_matches_step():
    """행동별 조회가 본 것 == 그 행동으로 실제로 한 스텝 갔을 때 코어가 읽는 것 (조회도 한 스텝 나이 든 메모리를 본다)."""
    torch.manual_seed(0)
    cfg = Config(core="mem", post="obs", post_det=True, hidden=64, d_key=64, d_val=64, mem_heads=4,
                 stoch=8, classes=8, lookahead=True, mem_rope=True)
    B, T, A, E = 3, 6, 4, 20
    rssm = MemRSSM(cfg, A, E)
    act = F.one_hot(torch.randint(0, A, (B, T)), A).float()
    first = torch.zeros(B, T, dtype=torch.bool); first[:, 0] = True
    with torch.no_grad():
        _, (S, z) = rssm.observe(torch.randn(B, T, E), act, first)
        h_all, aux_all = rssm.lookahead(S, z)
        a = F.one_hot(torch.randint(0, A, (B,)), A).float()
        torch.manual_seed(1); ref = rssm.img_step(S, z, a)
        torch.manual_seed(1); got = rssm.img_step(S, z, a, (h_all, aux_all))
        assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(ref, got))
        rows, idx = torch.arange(B), a.argmax(-1)
        assert torch.allclose(ref[2], h_all[rows, idx], atol=1e-5)
