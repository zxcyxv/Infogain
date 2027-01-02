"""메모리 층 쌓기(mem_layers)의 정의를 확인한다: python -m tests.test_layers"""
import torch
import torch.nn.functional as F

from memdreamer.config import Config
from memdreamer.rssm import MemRSSM
from tests.test_core import _tiny_agent

MEM = dict(core="mem", post="obs", post_det=True, det_loss="ce", ig_mode="kl")
SMALL = dict(hidden=64, d_key=32, d_val=64, mem_heads=4, stoch=8, classes=8)
B, T, A, E = 3, 24, 4, 20


def _rssm(layers, seed=0, **kw):
    torch.manual_seed(seed)
    return MemRSSM(Config(mem_layers=layers, **{**MEM, **SMALL, **kw}), A, E)


def _data(seed=1):
    torch.manual_seed(seed)
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True; first[1, 9] = True; first[2, 5] = first[2, 17] = True
    act = F.one_hot(torch.randint(0, A, (B, T)), A).float() * ~first[..., None]
    return torch.randn(B, T, E), act, first


def test_parallel(layers):
    """층마다 닫힌 해를 푼 병렬 observe가 한 스텝씩 읽고 적는 재귀와 같은 값·상태·그래디언트를 낸다."""
    outs = []
    for par in (False, True):
        rssm = _rssm(layers, mem_parallel=par)
        assert rssm.can_parallel == par
        out, (S, z) = rssm.observe(*_data())
        grad = torch.autograd.grad(out["h"].square().sum() + out["prior"].log().sum(), list(rssm.parameters()),
                                   allow_unused=True)
        outs.append((out, S, torch.cat([g.flatten() for g in grad if g is not None])))
    (a, Sa, ga), (b, Sb, gb) = outs
    for k in ("h", "z", "prior", "ig", "W"):
        assert torch.allclose(a[k], b[k], atol=5e-4, rtol=1e-3), (k, (a[k] - b[k]).abs().max())
    assert Sa.shape[1] == layers * SMALL["mem_heads"] and torch.allclose(Sa, Sb, atol=5e-4)
    assert F.cosine_similarity(ga, gb, dim=0) > 0.9999 and (ga - gb).norm() < 1e-2 * ga.norm()
    used = [n for (n, _), g in zip(rssm.named_parameters(), grad) if g is not None and g.abs().sum() > 0]
    assert sum(n.startswith("lower.") for n in used) == sum(1 for _ in rssm.lower.parameters()), "아래층에 그래디언트가 없다"


def test_lookahead():
    """행동별 조회 == 행동 하나씩 넣은 core. 조회를 재사용한 상상 한 스텝 == 다시 계산한 한 스텝 (아래층 상태 포함)."""
    rssm = _rssm(3)
    with torch.no_grad():
        _, (S, z) = rssm.observe(*_data())
        h_all, aux_all = rssm.lookahead(S, z)
        h_ref, aux_ref = rssm.core(S.repeat_interleave(A, 0), z.repeat_interleave(A, 0), rssm.in_a(torch.eye(A).repeat(B, 1)))
        assert torch.allclose(h_all.flatten(0, 1), h_ref, atol=1e-5) and len(aux_all) == len(aux_ref) == 5 + 4 * 2
        assert all(torch.allclose(x.flatten(0, 1), y, atol=1e-5) for x, y in zip(aux_all, aux_ref))
        a = F.one_hot(torch.randint(0, A, (B,)), A).float()
        torch.manual_seed(1); ref = rssm.img_step(S, z, a)
        torch.manual_seed(1); got = rssm.img_step(S, z, a, (h_all, aux_all))
        assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(ref, got))


def test_key_sees_history():
    """직전 (장면, 행동)이 같고 그 전의 이력만 다른 두 판: 한 층이면 맨 위층의 키가 같고, 쌓으면 다르다."""
    emb, act, _ = _data()
    emb, act = emb[:1].repeat(2, 1, 1), act[:1].repeat(2, 1, 1)
    emb[1, :10], act[1, 1:10] = torch.randn(10, E), act[1, 1:10].roll(1, -1)          # 스텝 10부터는 두 판이 같다
    first = torch.zeros(2, T, dtype=torch.bool); first[:, 0] = True
    for layers in (1, 3):
        rssm = _rssm(layers)
        with torch.no_grad():
            out, _ = rssm.observe(emb, act, first)
            k = rssm.core(out["W"][:, 14], out["z"][:, 14], rssm.in_a(act[:, 15]))[1][4]
        assert torch.allclose(k[0], k[1], atol=1e-5) == (layers == 1)


def test_bonus_is_top_layer():
    """정보이득 == 맨 위층에 적고 같은 키로 다시 읽었을 때 예측이 바뀐 양(KL)."""
    rssm = _rssm(3)
    with torch.no_grad():
        _, (S, z) = rssm.observe(*_data())
        h, aux = rssm.core(S, z, rssm.in_a(torch.eye(A)[:B]))
        before, z_new = rssm.probs(rssm.prior(h)), rssm.sample(rssm.probs(rssm.prior(h)))
        S_new, ig = rssm.write(S, h, z_new, aux, True)
        v_after = rssm.mem.read(rssm.layer(S_new, 2), aux[4])[1]
        after = rssm.probs(rssm.prior(rssm.readout(v_after, aux[4])))
    assert torch.allclose(ig, (after * (after.log() - before.log())).sum((-2, -1)), rtol=1e-3, atol=1e-4) and (ig > 0).all()


def test_write_off():
    """적기 끔: 상상에서 맨 위층은 출발할 때 그대로, 아래층은 적힌다. 첫 스텝의 나머지 값은 적기 켬과 같다."""
    on, off = _rssm(3), _rssm(3, img_write=False)
    a, G = torch.eye(A)[:B], SMALL["mem_heads"]
    with torch.no_grad():
        _, (S, z) = on.observe(*_data())
        torch.manual_seed(1); S_on, *rest_on = on.img_step(S, z, a)
        torch.manual_seed(1); S_off, *rest_off = off.img_step(S, z, a)
    assert torch.equal(S_off[:, -G:], S[:, -G:]) and not torch.equal(S_on[:, -G:], S[:, -G:])
    assert torch.equal(S_off[:, :-G], S_on[:, :-G]) and not torch.equal(S_on[:, :-G], S[:, :-G])
    assert all(torch.equal(x, y) for x, y in zip(rest_on, rest_off))


def test_agent():
    """에이전트 전체가 세 층으로 한 번 학습한다. 정책 입력의 크기는 층 수와 무관하다."""
    one, _ = _tiny_agent(lookahead=True, **MEM)
    for kw in ({}, {"img_write": False}, {"reward_free": True}):
        agent, batch = _tiny_agent(lookahead=True, mem_layers=3, **kw, **MEM)
        assert agent.actor.net[0].in_features == one.actor.net[0].in_features
        before = [p.detach().clone() for p in agent.rssm.lower.parameters()]
        m = agent.train_step(batch)
        assert all(torch.isfinite(torch.as_tensor(v)).all() for v in m.values())
        assert all(not torch.equal(a, p) for a, p in zip(before, agent.rssm.lower.parameters()))


if __name__ == "__main__":
    for n in (1, 2, 3):
        test_parallel(n)
    test_lookahead()
    test_key_sees_history()
    test_bonus_is_top_layer()
    test_write_off()
    test_agent()
    print("ok")
