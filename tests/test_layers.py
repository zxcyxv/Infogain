"""쌓은 메모리(mem_layers > 1, rssm.StackRSSM)의 정의를 확인한다: python -m tests.test_layers"""
import torch
import torch.nn.functional as F

from memdreamer.config import Config
from memdreamer.rssm import GRURSSM, MemRSSM, StackRSSM, make_rssm
from tests.test_core import _tiny_agent

MEM = dict(core="mem", post="obs", post_det=True, det_loss="ce", ig_mode="kl")
SMALL = dict(hidden=48, d_key=32, d_val=64, mem_heads=4, stoch=8, classes=8)
B, T, A, E, G = 3, 24, 4, 20, SMALL["mem_heads"]


def _rssm(layers, seed=0, **kw):
    torch.manual_seed(seed)
    return StackRSSM(Config(mem_layers=layers, **{**MEM, **SMALL, **kw}), A, E)


def _data(seed=1):
    torch.manual_seed(seed)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True; first[1, 9] = True; first[2, 5] = first[2, 17] = True
    act = F.one_hot(torch.randint(0, A, (B, T)), A).float() * ~first[..., None]
    return torch.randn(B, T, E), act, first


def _kl(rssm, h_after, h_before):
    p, q = rssm.probs(rssm.prior(h_after)), rssm.probs(rssm.prior(h_before))
    return (p * (p.log() - q.log())).sum((-2, -1))


def test_which_model():
    """mem_layers = 1은 지금까지의 한 층짜리 모델, 2 이상이면 쌓은 모델, GRU는 층 수와 무관."""
    kind = lambda **kw: type(make_rssm(Config(**{**SMALL, **kw}), A, E))
    assert kind() is MemRSSM and kind(mem_layers=3) is StackRSSM and kind(core="gru", mem_layers=3) is GRURSSM


def test_formula():
    """정의대로 손으로 계산한 h와 같다. 메모리는 그때까지의 (키, 값)에 대한 릿지 회귀 V K^T (K K^T + αI)^-1 로 직접 푼다."""
    rssm, (emb, act, first) = _rssm(3), _data()
    with torch.no_grad():
        out, _ = rssm.observe(emb[:1], act[:1], first[:1])                           # 0번 줄은 에피소드 하나
        rssm, z = rssm.double(), out["z"][0].double()                                # 손 계산은 64비트로
        z_prev = torch.cat([torch.zeros_like(z[:1]), z[:-1]])
        x = z_prev @ rssm.in_z.weight.T + act[0].double() @ rssm.in_a.weight.T + rssm.in_a.bias
        x = F.silu(rssm.in_norm[0](x))                                               # x^0 (T,H)
        for m in rssm.layers:
            y = F.silu(m.mlp[1](x @ m.mlp[0].weight.T)) @ m.mlp[3].weight.T + m.mlp[3].bias
            y = m.mlp_norm(x + y)                                                    # 섞기 y^l
            K = F.normalize((y @ m.key.weight.T).view(T, G, -1), dim=-1)
            V = m.val[1](m.val[0](torch.cat([z, y], -1))).view(T, G, -1)
            v_hat = torch.zeros(T, G, V.shape[-1], dtype=x.dtype)
            for t in range(1, T):
                for g in range(G):
                    k, v = K[:t, g], V[:t, g]
                    v_hat[t, g] = v.T @ k @ torch.linalg.inv(k.T @ k + rssm.mem.alpha * torch.eye(k.shape[1])) @ K[t, g]
            x = m.out_norm(y + v_hat.flatten(1) @ m.out.weight.T)
    assert torch.allclose(out["h"][0], x.float(), atol=1e-4), (out["h"][0] - x).abs().max()


def test_parallel(layers):
    """층마다 닫힌 해를 푼 병렬 observe가 한 스텝씩 읽고 적는 재귀와 같은 값·상태·그래디언트를 낸다."""
    for mode in ("kl", "gauss"):
        outs = []
        for par in (False, True):
            rssm = _rssm(layers, mem_parallel=par, ig_mode=mode)
            assert rssm.can_parallel == par
            out, (S, z) = rssm.observe(*_data())
            grad = torch.autograd.grad(out["h"].square().sum() + out["prior"].log().sum(), list(rssm.parameters()),
                                       allow_unused=True)
            outs.append((out, S, torch.cat([g.flatten() for g in grad if g is not None])))
        (a, Sa, ga), (b, Sb, gb) = outs
        for k in ("h", "z", "prior", "ig", "W"):
            assert torch.allclose(a[k], b[k], atol=5e-4, rtol=1e-3), (k, (a[k] - b[k]).abs().max())
        assert Sa.shape == (B, layers * G, 16 + 8, 8) and torch.allclose(Sa, Sb, atol=5e-4)
        assert F.cosine_similarity(ga, gb, dim=0) > 0.9999 and (ga - gb).norm() < 1e-2 * ga.norm()
        for (n, _), g in zip(rssm.named_parameters(), grad):
            assert not n.startswith("layers.") or g.abs().sum() > 0, f"{n}에 그래디언트가 없다"


def test_lookahead():
    """행동별 조회 == 행동 하나씩 넣은 core. 조회를 재사용한 상상 한 스텝 == 다시 계산한 한 스텝."""
    rssm = _rssm(3)
    with torch.no_grad():
        _, (S, z) = rssm.observe(*_data())
        h_all, aux_all = rssm.lookahead(S, z)
        h_ref, aux_ref = rssm.core(S.repeat_interleave(A, 0), z.repeat_interleave(A, 0), rssm.in_a(torch.eye(A).repeat(B, 1)))
        assert torch.allclose(h_all.flatten(0, 1), h_ref, atol=1e-5) and aux_all[2].shape == (B, A, 3 * G)
        assert all(torch.allclose(x.flatten(0, 1), y, atol=1e-5) for x, y in zip(aux_all, aux_ref))
        a = F.one_hot(torch.randint(0, A, (B,)), A).float()
        torch.manual_seed(1); ref = rssm.img_step(S, z, a)
        torch.manual_seed(1); got = rssm.img_step(S, z, a, (h_all, aux_all))
        assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(ref, got))


def test_key_sees_history():
    """직전 (장면, 행동)이 같고 그 전의 이력만 다른 두 판: 1층의 입력 y^1은 같고, 그 위층들의 입력(= 키를 만드는 것)은 다르다."""
    emb, act, _ = _data()
    emb, act = emb[:1].repeat(2, 1, 1), act[:1].repeat(2, 1, 1)
    emb[1, :10], act[1, 1:10] = torch.randn(10, E), act[1, 1:10].roll(1, -1)          # 스텝 10부터는 두 판이 같다
    first = torch.zeros(2, T, dtype=torch.bool); first[:, 0] = True
    rssm = _rssm(3)
    with torch.no_grad():
        out, _ = rssm.observe(emb, act, first)
        ys = rssm.core(out["W"][:, 14], out["z"][:, 14], rssm.in_a(act[:, 15]))[1][3]
    assert [torch.allclose(ys[0, i], ys[1, i], atol=1e-5) for i in range(3)] == [True, False, False]


def test_bonus():
    """정보이득 == 모든 층에 적고, 층마다 같은 키로 다시 읽어 올렸을 때 예측이 바뀐 양(KL)."""
    rssm = _rssm(3)
    with torch.no_grad():
        _, (S, z) = rssm.observe(*_data())
        h, aux = rssm.core(S, z, rssm.in_a(torch.eye(A)[:B]))
        z_new = rssm.sample(rssm.probs(rssm.prior(h)))
        S_new, ig = rssm.write(S, h, z_new, aux, True)
        for i, m in enumerate(rssm.layers):
            v_after = rssm.one.read(S_new[:, i * G: (i + 1) * G], m.key(aux[3][:, i]))[1]
            x = m.up(m.mix(x) if i else aux[3][:, 0], v_after)
        assert not any(torch.allclose(S_new[:, i * G: (i + 1) * G], S[:, i * G: (i + 1) * G]) for i in range(3))
    assert torch.allclose(ig, _kl(rssm, x, h), rtol=1e-3, atol=1e-4) and (ig > 0).all()


def test_write_off():
    """적기 끔: 상상하는 동안 모든 층이 출발할 때 그대로다. 첫 스텝의 나머지 값은 적기 켬과 같다."""
    on, off = _rssm(3), _rssm(3, img_write=False)
    a = torch.eye(A)[:B]
    with torch.no_grad():
        _, (S, z) = on.observe(*_data())
        torch.manual_seed(1); S_on, *rest_on = on.img_step(S, z, a)
        torch.manual_seed(1); S_off, *rest_off = off.img_step(S, z, a)
    assert torch.equal(S_off, S) and not torch.equal(S_on, S)
    assert all(torch.equal(x, y) for x, y in zip(rest_on, rest_off))


def test_agent():
    """에이전트 전체가 세 층으로 학습한다. 정책은 행동마다 h와 모든 층의 새로움을 본다."""
    for kw in ({}, {"img_write": False}, {"reward_free": True}, {"head_look": True}, {"ig_mode": "gauss"}):
        agent, batch = _tiny_agent(lookahead=True, mem_layers=3, **{**MEM, **kw})
        assert agent.actor.net[0].in_features == agent.rssm.feat_dim + 3 * (32 + 3 * 4)        # 행동 3개 × (h + 층 3 × 헤드 4)
        before = [p.detach().clone() for p in agent.rssm.layers.parameters()]
        m = agent.train_step(batch)
        assert all(torch.isfinite(torch.as_tensor(v)).all() for v in m.values())
        assert all(not torch.equal(a, p) for a, p in zip(before, agent.rssm.layers.parameters()))
        act, state, _ = agent.act(batch["obs"][:, 0], batch["prev_action"][:, 0], batch["is_first"][:, 0], None)
        assert act.shape == (3, 3) and state[0].shape == agent.rssm.init_core(3, "cpu").shape


if __name__ == "__main__":
    test_which_model()
    test_formula()
    for n in (1, 2, 3):
        test_parallel(n)
    test_lookahead()
    test_key_sees_history()
    test_bonus()
    test_write_off()
    test_agent()
    print("ok")
