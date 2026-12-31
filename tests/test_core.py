"""수식 검증: python -m tests.test_core  (루프 참조 구현은 테스트에서만 사용)"""
import copy

import torch
import torch.nn.functional as F

import memdreamer.agent as agent_mod
from memdreamer.agent import Agent, lambda_return
from memdreamer.config import Config
from memdreamer.memory import MemoryCell
from memdreamer.p2e import Ensemble


def test_memory_matches_ridge(G=1):
    """헤드별로 A, M, ΣIG가 닫힌 해(ridge / logdet)와 일치하는지."""
    torch.manual_seed(0)
    B, dv, dk, T, alpha = 3, 7, 16, 40, 0.3
    mem = MemoryCell(dv * G, dk * G, G, alpha, 0.0).double()
    W = mem.init(B, "cpu").double()
    K = torch.nn.functional.normalize(torch.randn(B, T, G, dk, dtype=torch.double), dim=-1)
    V = torch.randn(B, T, G, dv, dtype=torch.double)
    ig_sum = 0
    for t in range(T):
        k, v_hat, r, s, ig = mem.read(W, K[:, t].flatten(-2))
        W = mem.write(W, V[:, t].flatten(-2) - v_hat, r, s)
        ig_sum = ig_sum + ig
    Kh, Vh = K.transpose(1, 2), V.transpose(1, 2)               # (B,G,T,·)
    gram = Kh.transpose(-1, -2) @ Kh                            # Σ k kᵀ
    eye = torch.eye(dk, dtype=torch.double)
    A_ref = eye - torch.linalg.inv(eye + gram / alpha)
    M_ref = Vh.transpose(-1, -2) @ Kh @ torch.linalg.inv(gram + alpha * eye)   # ridge 해
    ig_ref = 0.5 * dv * torch.logdet(eye + gram / alpha).sum(-1)
    assert torch.allclose(W[..., dv:, :], A_ref, atol=1e-9)
    assert torch.allclose(W[..., :dv, :], M_ref, atol=1e-9)
    assert torch.allclose(ig_sum, ig_ref, atol=1e-8)


def test_lambda_return():
    torch.manual_seed(0)
    H, N, lam = 15, 5, 0.95
    rew, val = torch.randn(H, N), torch.randn(H + 1, N)
    disc = 0.997 * torch.rand(H, N).round()                    # cont=0 포함
    ref, nxt = [], val[-1]
    for t in reversed(range(H)):
        nxt = rew[t] + disc[t] * ((1 - lam) * val[t + 1] + lam * nxt)
        ref.append(nxt)
    assert torch.allclose(lambda_return(rew, disc, val, lam), torch.stack(ref[::-1]), atol=1e-5)


def test_ensemble_matches_members():
    """배치 앙상블의 순전파·그래디언트·불일치가 멤버별 개별 계산과 일치하는지."""
    torch.manual_seed(0)
    K, I, O, L, U = 5, 7, 6, 3, 9
    ens = Ensemble(I, O, K, L, U).double()
    for b in ens.b:
        torch.nn.init.normal_(b)                                # 0이 아닌 bias로 검증
    x, y = torch.randn(4, 3, I, dtype=torch.double), torch.randn(4, 3, O, dtype=torch.double)
    pred = ens(x)
    (0.5 * (pred - y).square().sum(-1)).mean((1, 2)).sum().backward()
    ref = []
    for k in range(K):
        ws = [w[k].detach().requires_grad_() for w in ens.w]
        h = x
        for i, (w, b) in enumerate(zip(ws, ens.b)):
            h = (torch.nn.functional.elu(h) if i else h) @ w + b[k]
        ref.append(h)
        (0.5 * (h - y).square().sum(-1)).mean().backward()      # 멤버 k만의 손실
        for w, g in zip(ens.w, ws):
            assert torch.allclose(w.grad[k], g.grad, atol=1e-12)
    ref = torch.stack(ref)
    assert pred.shape == (K, 4, 3, O) and torch.allclose(pred, ref, atol=1e-12)
    disag = (ref - ref.mean(0)).square().mean(0).sqrt().mean(-1)    # 모집단 표준편차의 차원 평균
    assert torch.allclose(ens.disagreement(x), disag.detach(), atol=1e-12)


def _tiny_agent(**kw):
    torch.manual_seed(0)
    cfg = Config(stoch=4, classes=4, hidden=32, d_val=32, d_key=16, mem_heads=4, horizon=5, **kw)
    B, T = 3, 8
    is_first = torch.zeros(B, T, dtype=torch.bool)
    is_first[:, 0] = is_first[1, 4] = True
    act = torch.nn.functional.one_hot(torch.randint(0, 3, (B, T)), 3).float() * ~is_first[..., None]
    batch = dict(obs=torch.randn(B, T, 5), prev_action=act, reward=torch.randn(B, T), cont=torch.ones(B, T),
                 is_first=is_first)
    return Agent(cfg, (5,), 3, True), batch


def test_p2e_training(core="gru", target="stoch"):
    """앙상블 학습이 월드모델/actor/critic을 건드리지 않고, 경계를 넘는 쌍을 빼며, 기본값에서는 꺼져 있는지."""
    off, _ = _tiny_agent(core=core)
    agent, batch = _tiny_agent(core=core, p2e_beta=1.0, p2e_models=3, p2e_layers=2, p2e_units=16, p2e_target=target)
    assert off.p2e is None and "p2e.w.0" not in off.state_dict() and agent.p2e.w[0].shape[0] == 3
    out, _ = agent.train_wm(batch)
    rest = [p for n, p in agent.named_parameters() if not n.startswith("p2e.")]
    before = [p.detach().clone() for p in rest]
    for p in rest:
        p.grad = None
    inp = torch.cat([out["h"], out["z"], batch["prev_action"]], -1)[:, :-1].detach()
    nll = 0.5 * (agent.p2e(inp) - out[agent.p2e_key][:, 1:].detach()).square().sum(-1)      # (K, B, T-1)
    keep = ~batch["is_first"][:, 1:]
    m = agent.train_p2e(out, batch)
    assert torch.allclose(m["p2e/loss"], nll[:, keep].mean(-1).sum(), rtol=1e-5)
    assert all(p.grad is None for p in rest) and all(torch.equal(a, p) for a, p in zip(before, rest))
    assert all(w.grad.abs().sum() > 0 for w in agent.p2e.w)
    assert {"p2e/loss", "ac/disag_img"} <= set(agent.train_step(batch)) and "ac/disag_img" not in off.train_step(batch)


def test_p2e_reward():
    """상상 보상이 r̂ + ig_beta·IG + p2e_beta·disag 인지: beta만 바꿔 같은 롤아웃을 두 번 돌려 차이를 본다."""
    agent, batch = _tiny_agent(core="mem", p2e_beta=1.0, p2e_models=3, p2e_layers=2, p2e_units=16)
    out, _ = agent.train_wm(batch)
    state, rews, orig = copy.deepcopy(agent.state_dict()), [], agent_mod.lambda_return
    agent_mod.lambda_return = lambda rew, *a: (rews.append(rew), orig(rew, *a))[1]
    try:
        for beta in (1.0, 3.0):
            agent.load_state_dict(state)
            agent.cfg.p2e_beta = beta
            torch.manual_seed(1)
            m = agent.train_ac(out)
    finally:
        agent_mod.lambda_return = orig
    disag = (rews[1] - rews[0]) / 2.0
    assert rews[0].shape == (5, 24) and (disag > 0).all()
    assert torch.allclose(disag.mean(), m["ac/disag_img"], rtol=1e-4)
    assert torch.allclose(rews[0].mean(), m["ac/rew_ext"] + agent.cfg.ig_beta * m["ac/ig_img"] + disag.mean(), atol=1e-5)


def test_parallel_observe(ctx_len=0):
    """post=obs에서 시간축 병렬 observe가 순차 재귀와 같은 값·그래디언트를 내는지 (에피소드 경계 포함)."""
    from memdreamer.config import Config
    from memdreamer.rssm import MemRSSM
    B, T, A, E = 3, 24, 4, 20
    outs = []
    for par in (False, True):
        torch.manual_seed(0)
        cfg = Config(core="mem", post="obs", mem_parallel=par, hidden=64, d_key=32, d_val=64, mem_heads=4,
                     stoch=8, classes=8, ctx_len=ctx_len)
        rssm = MemRSSM(cfg, A, E)
        torch.manual_seed(1)
        embed, act = torch.randn(B, T, E), torch.randn(B, T, A)
        first = torch.zeros(B, T, dtype=torch.bool)
        first[:, 0] = True; first[1, 9] = True; first[2, 5] = first[2, 17] = True
        out, (W, z) = rssm.observe(embed, act, first)
        grad = torch.autograd.grad(out["h"].square().sum() + out["prior"].log().sum(), list(rssm.parameters()),
                                   allow_unused=True)
        outs.append((out, W, torch.cat([g.flatten() for g in grad if g is not None])))
    (a, Wa, ga), (b, Wb, gb) = outs
    for k in ("h", "z", "prior", "ig", "W"):                  # fp32라 허용 오차를 넉넉히
        assert torch.allclose(a[k], b[k], atol=2e-4, rtol=1e-3), (k, (a[k] - b[k]).abs().max())
    assert torch.allclose(Wa, Wb, atol=2e-4)
    assert torch.nn.functional.cosine_similarity(ga, gb, dim=0) > 0.9999 and (ga - gb).norm() < 1e-2 * ga.norm()


def test_lookahead(ctx_len=0):
    """행동별 조회 == 행동 하나씩 넣은 core. 조회 결과를 재사용한 img_step == 다시 계산한 img_step.
    그리고 방금 메모리에 쓴 전이는 조회에서 새로움이 꺾여 보인다: 한 번 쓴 키는 s' = s/(1+s) ≤ 1/(1+α) < 1."""
    torch.manual_seed(0)
    from memdreamer.rssm import make_rssm
    cfg = Config(core="mem", post="obs", post_det=True, hidden=64, d_key=256, d_val=64, mem_heads=4,
                 stoch=8, classes=8, lookahead=True, ctx_len=ctx_len)
    B, T, A, E = 3, 6, 4, 20
    rssm = make_rssm(cfg, A, E)
    act = F.one_hot(torch.randint(0, A, (B, T)), A).float()
    first = torch.zeros(B, T, dtype=torch.bool); first[:, 0] = True
    with torch.no_grad():
        out, (S, z) = rssm.observe(torch.randn(B, T, E).float(), act, first, state=rssm.initial(B, "cpu"))
        h_all, aux_all = rssm.lookahead(S, z)                               # (B,A,d), ...
        eye = torch.eye(A).float()
        h_ref, aux_ref = rssm.core(S.repeat_interleave(A, 0), z.repeat_interleave(A, 0), rssm.in_a(eye.repeat(B, 1)))
        assert torch.allclose(h_all.flatten(0, 1), h_ref, atol=1e-5)
        assert all(torch.allclose(x.flatten(0, 1), y, atol=1e-5) for x, y in zip(aux_all, aux_ref))
        a = F.one_hot(torch.randint(0, A, (B,)), A).float()
        torch.manual_seed(1); ref = rssm.img_step(S, z, a)
        torch.manual_seed(1); got = rssm.img_step(S, z, a, (h_all, aux_all))
        assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(ref, got))
        # 마지막 전이 (z_{T-2}, a_{T-1})는 방금 썼다 → 그 직전 상태에서 조회하면 해당 행동만 s < 1, 나머지는 그보다 크다
        s = rssm.lookahead(S, out["z"][:, -2])[1][2]                        # (B,A,G)
        done = act[:, -1].bool()
        bound = 1.0 / (1.0 + cfg.mem_alpha)
        assert s[done].max() <= bound + 1e-4 and s[~done].min() > 1.0, (s[done].max(), s[~done].min())


def test_context_window():
    """ctx_len: 각 t의 문맥 == 같은 에피소드 안 직전 n스텝의 쌍을 루프로 모은 것. 미래(t 이상)는 섞이지 않는다."""
    from memdreamer.rssm import MemRSSM
    torch.manual_seed(0)
    cfg = Config(core="mem", post="obs", post_det=True, ctx_len=2, hidden=64, d_val=64, d_key=32, mem_heads=4,
                 stoch=8, classes=8)
    rssm = MemRSSM(cfg, 4, 16)
    B, T, G, R, n = 3, 12, 4, 24, cfg.ctx_len
    x = torch.randn(B, T, G, R)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True; first[1, 5] = True; first[2, 1] = True; first[2, 2] = True
    seg = first.long().cumsum(1)
    ref = torch.zeros(B, T, G, R, n)
    for b in range(B):
        for t in range(T):
            for j in range(n):                                   # j=0이 가장 오래된 스텝
                u = t - n + j
                if u >= 0 and seg[b, u] == seg[b, t]:
                    ref[b, t, :, :, j] = x[b, u]
    assert torch.equal(rssm.recent(x, first), ref)
    # 병렬 observe 전체: t의 prior는 t 이후 관측을 바꿔도 그대로여야 한다 (문맥이 미래를 흘리지 않음)
    emb, act = torch.randn(B, T, 16), F.one_hot(torch.randint(0, 4, (B, T)), 4).float()
    emb2 = emb.clone(); emb2[:, 7:] = torch.randn(B, T - 7, 16)
    out1, out2 = rssm.observe(emb, act, first)[0], rssm.observe(emb2, act, first)[0]
    assert torch.allclose(out1["prior"][:, :8], out2["prior"][:, :8], atol=1e-5)
    assert not torch.allclose(out1["prior"][:, 8:], out2["prior"][:, 8:], atol=1e-5)
    # 문맥이 실제로 예측에 들어가는가: 메모리(W)는 그대로 두고 문맥 열만 지우면 h가 달라진다
    S = out1["W"][:, 9]
    z, a_proj = out1["z"][:, 9], rssm.in_a(act[:, 10])
    S0 = S.clone(); S0[..., rssm.mem.dk:] = 0
    assert not torch.allclose(rssm.core(S, z, a_proj)[0], rssm.core(S0, z, a_proj)[0], atol=1e-4)


if __name__ == "__main__":
    test_context_window()
    test_lookahead()
    test_lookahead(ctx_len=2)
    test_memory_matches_ridge(1)
    test_memory_matches_ridge(4)
    test_lambda_return()
    test_parallel_observe()
    test_parallel_observe(ctx_len=2)
    test_ensemble_matches_members()
    for core in ("gru", "mem"):
        for target in ("stoch", "embed", "deter"):
            test_p2e_training(core, target)
    test_p2e_reward()
    print("ok")
