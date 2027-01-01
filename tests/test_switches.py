"""실험 스위치 두 개의 정의를 확인한다: reward_free (보상 없는 탐험), img_write=False (적기 끔)."""
import copy

import torch

import memdreamer.agent as agent_mod
from memdreamer.config import Config
from memdreamer.rssm import MemRSSM
from tests.test_core import _tiny_agent

MEM = dict(core="mem", post="obs", post_det=True, det_loss="ce", ig_mode="kl", lookahead=True)


def _rewards(agent, out):
    """train_ac가 람다 리턴에 넘기는 보상 (H, N)을 가로챈다."""
    rews, orig = [], agent_mod.lambda_return
    agent_mod.lambda_return = lambda rew, *a: (rews.append(rew), orig(rew, *a))[1]
    try:
        torch.manual_seed(1)
        m = agent.train_ac(out)
    finally:
        agent_mod.lambda_return = orig
    return rews[0], m


def test_reward_free():
    """보상 없는 탐험: 정책의 보상은 IG뿐이고 (ig_beta와 무관), 보상 예측기는 학습되지 않는다."""
    agent, batch = _tiny_agent(reward_free=True, ig_beta=123.0, **MEM)
    head = [p.detach().clone() for p in agent.reward.parameters()]
    out, m_wm = agent.train_wm(batch)
    assert float(m_wm["wm/reward"]) == 0.0
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in agent.reward.parameters())
    assert all(torch.equal(a, p) for a, p in zip(head, agent.reward.parameters()))
    state = copy.deepcopy(agent.state_dict())
    rew, m = _rewards(agent, out)
    assert float(m["ac/rew_ext"]) == 0.0 and (rew >= 0).all() and float(rew.sum()) > 0
    assert torch.allclose(rew.mean(), m["ac/ig_img"], rtol=1e-5)            # r = IG, 계수 없이
    # 같은 가중치·같은 난수에서 보상을 켜면: r = r̂ + β·IG (β=123이라 IG 쪽이 다르게 나와야 한다)
    agent.load_state_dict(state)
    agent.cfg.reward_free = False
    rew_on, m_on = _rewards(agent, out)
    assert torch.allclose(rew_on.mean(), m_on["ac/rew_ext"] + 123.0 * m_on["ac/ig_img"], rtol=1e-4)


def test_img_write_off():
    """적기 끔: 상상하는 동안 코어 상태 [M; A]가 출발할 때 그대로다. 같은 곳을 다시 가도 보너스가 줄지 않는다."""
    torch.manual_seed(0)
    kw = dict(hidden=64, d_key=32, d_val=64, mem_heads=4, stoch=4, classes=4, **{k: v for k, v in MEM.items()
                                                                                 if k != "lookahead"})
    rs = {}
    for write in (True, False):
        rs[write] = MemRSSM(Config(img_write=write, **kw), 3, 16)
    rs[False].load_state_dict(rs[True].state_dict())
    B, T = 2, 6
    first = torch.zeros(B, T, dtype=torch.bool); first[:, 0] = True
    act = torch.nn.functional.one_hot(torch.randint(0, 3, (B, T)), 3).float() * ~first[..., None]
    with torch.no_grad():
        _, (S, z) = rs[True].observe(torch.randn(B, T, 16), act, first)
        a = torch.nn.functional.one_hot(torch.tensor([1, 2]), 3).float()
        torch.manual_seed(1); S_on, z_on, h_on, ig_on = rs[True].img_step(S, z, a)
        torch.manual_seed(1); S_off, z_off, h_off, ig_off = rs[False].img_step(S, z, a)
        # 첫 스텝: 상태만 다르고 나머지(ẑ, h, IG)는 같다 — IG는 '쓴다면 얻을 양'으로 똑같이 계산된다
        assert torch.equal(S_off, S) and not torch.equal(S_on, S)
        assert torch.equal(z_on, z_off) and torch.equal(h_on, h_off) and torch.equal(ig_on, ig_off)
        # 같은 (z, a)를 한 번 더: 적기 끔은 상태가 같으니 h가 그대로, 적기 켬은 방금 쓴 것이 읽혀 h가 달라진다
        torch.manual_seed(1); _, _, h_off2, ig_off2 = rs[False].img_step(S_off, z, a)
        torch.manual_seed(1); _, _, h_on2, ig_on2 = rs[True].img_step(S_on, z, a)
        assert torch.equal(h_off2, h_off) and torch.equal(ig_off2, ig_off)
        assert not torch.allclose(h_on2, h_on)


def test_img_write_off_agent():
    """에이전트 전체에서 적기 끔으로 한 번 학습이 돈다 (lookahead 포함)."""
    agent, batch = _tiny_agent(img_write=False, **MEM)
    m = agent.train_step(batch)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in m.values())


def test_head_look():
    """head_look: 보상·종료 헤드 입력이 정책 입력과 같다. 학습 때(관측)와 상상 때 같은 상태에서 같은 값이 들어간다."""
    agent, batch = _tiny_agent(head_look=True, **MEM)
    P = agent.actor.net[0].in_features
    assert agent.reward[0].in_features == P and agent.cont[0].in_features == P
    for g in agent.wm_opt.param_groups:                                   # 가중치가 안 바뀌게 (갱신 전후 비교를 위해)
        g["lr"] = 0.0
    seen = {}
    agent.reward.register_forward_hook(lambda mod, inp, out: seen.setdefault("x", []).append(inp[0].detach().clone()))
    out, m = agent.train_wm(batch)
    wm_in = seen["x"][0]                                                   # (B, T, P): 월드모델 학습 때 보상 헤드 입력
    feat = torch.cat([out["h"], out["z"]], -1).detach()
    B, T = feat.shape[:2]
    with torch.no_grad():
        pf = agent.policy_feat(out["W"].flatten(0, 1), out["z"].flatten(0, 1).detach(), feat.flatten(0, 1))[0]
    assert torch.allclose(wm_in, pf.unflatten(0, (B, T)), atol=1e-6)
    # 상상: 보상 헤드에 들어가는 값 == 정책 입력 pfeats[1:]
    seen["x"].clear()
    W, h, z = (out[k].flatten(0, 1).detach() for k in ("W", "h", "z"))
    torch.manual_seed(3)
    with torch.no_grad():
        feats, pfeats, acts, ig = agent.imagine(W, h, z)
    assert torch.allclose(pfeats[0], pf, atol=1e-6)                        # 상상 출발점의 정책 입력 == 학습 때 헤드 입력
    seen["x"].clear()
    torch.manual_seed(3)
    agent.train_ac(out)
    assert seen["x"][0].shape == pfeats[1:].shape and torch.allclose(seen["x"][0], pfeats[1:], atol=1e-6)
    m = agent.train_step(batch)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in m.values())
    # 꺼져 있으면 예전 그대로: 헤드 입력은 [h, z]
    off, _ = _tiny_agent(**MEM)
    assert off.reward[0].in_features == off.rssm.feat_dim


if __name__ == "__main__":
    test_reward_free()
    test_img_write_off()
    test_img_write_off_agent()
    test_head_look()
    print("ok")
