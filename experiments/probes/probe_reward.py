"""체크포인트 점검: 보상 예측기와 정책이 '쉬지 않고 오른쪽으로 왔는가'를 구분하는가.

정해진 행동 순서로 공식 T-Maze를 실제로 밟으면서 매 스텝 다음을 잰다.
  실제 보상 r_t  /  모델이 관측을 보고 난 뒤 예측한 보상 (Mode A)
  그 상태에서 행동별로 한 스텝 상상했을 때의 예측 보상 r̂(a)  /  정책의 행동 확률  /  가치
사용: python probe_reward.py <코드 폴더> <실행 폴더> [--fresh]     (--fresh: 학습 안 된 가중치로 스크립트만 확인)
"""
import shlex
import sys

import numpy as np
import torch

code, run = sys.argv[1], sys.argv[2]
fresh = "--fresh" in sys.argv
sys.path.insert(0, code)
from memdreamer.agent import Agent          # noqa: E402
from memdreamer.config import Config        # noqa: E402
from memdreamer.envs import make_env        # noqa: E402

R, U, L_, D = 0, 1, 2, 3
K = 40
plans = {
    "A 계속 오른쪽": [R] * K,
    "B 첫 행동이 위": [U] + [R] * (K - 1),
    "C 둘째 행동이 위": [R, U] + [R] * (K - 2),
    "D 여섯째 행동이 위": [R] * 5 + [U] + [R] * (K - 6),
    "E 21번째 행동이 왼쪽": [R] * 20 + [L_] + [R] * (K - 21),
}
rng = np.random.default_rng(0)
plans["F 무작위"] = list(rng.integers(0, 4, K))
names = list(plans)
E = len(names)

argv = shlex.split(open(f"{run}/cmd.txt").read())[2:]
cfg = Config.from_args(argv)
step_ck = 0
if not fresh:
    ck = torch.load(f"{run}/ckpt.pt", map_location="cpu")
    cfg = Config(**ck["config"]); step_ck = ck["step"]
cfg.num_envs, cfg.device, cfg.compile = E, "cpu", False
torch.manual_seed(0)
env = make_env(cfg)
agent = Agent(cfg, env.obs_shape, env.act_dim, env.discrete)
if not fresh:
    agent.load_state_dict(ck["agent"])
agent.eval()
Lc = cfg.tmaze_length
print(f"env {cfg.env} L={Lc}  체크포인트 step {step_ck}  벌점 {-1 / Lc:.5f}")

eye = np.eye(4, dtype=np.float32)
obs = env.reset()
prev_action = np.zeros((E, 4), np.float32)
is_first = np.ones(E, bool)
state = agent.rssm.initial(E, "cpu")
rows = {n: [] for n in names}
reward = np.zeros(E, np.float32)
with torch.no_grad():
    for t in range(K + 1):
        o, pa, f = torch.from_numpy(obs), torch.from_numpy(prev_action), torch.from_numpy(is_first)
        W, z, h, _, ig = agent.rssm.obs_step(*state, agent.rssm.in_a(pa), agent.rssm.post_e(agent.encoder(o)), f)
        state = (W, z)
        feat = torch.cat([h, z], -1)
        pfeat, pre = agent.policy_feat(W, z, feat)
        look_head = getattr(cfg, 'head_look', False)
        r_obs = agent.twohot.mean(agent.reward(pfeat if look_head else feat))   # 방금 받은 보상에 대한 예측
        probs = agent.actor._params(pfeat)
        val = agent.twohot.mean(agent.critic(pfeat))
        r_img = torch.zeros(E, 4)
        for a in range(4):                                                  # 행동별 한 스텝 상상 (ẑ 표본 16개 평균)
            act = torch.from_numpy(np.tile(eye[a], (E, 1)))
            acc = 0.0
            for _ in range(16):
                W2, z2, h2, _ = agent.rssm.img_step(W, z, act)
                f2 = torch.cat([h2, z2], -1)
                acc = acc + agent.twohot.mean(agent.reward(agent.policy_feat(W2, z2, f2)[0] if look_head else f2))
            r_img[:, a] = acc / 16
        for i, n in enumerate(names):
            e = env.envs[i]
            rows[n].append(dict(t=t, x=e.x, on=bool(e.x >= e.time_step), r=float(reward[i]), r_obs=float(r_obs[i]),
                                p=probs[i].numpy().copy(), r_img=r_img[i].numpy().copy(), v=float(val[i])))
        if t == K:
            break
        action = eye[[plans[n][t] for n in names]]
        obs, reward, term, _ = env.step(action)
        prev_action, is_first = action, np.zeros(E, bool)

pen = -1.0 / Lc
show = [0, 1, 2, 3, 4, 5, 6, 7, 10, 20, 21, 22, 30, 40]
for n in names:
    print(f"\n=== {n} ===")
    print("  t   x  제때  실제보상   예측(관측후)   상상 r̂(오른쪽)  상상 r̂(나머지 평균)   p(오른쪽)    가치")
    for d in rows[n]:
        if d["t"] in show:
            print(f"{d['t']:3d} {d['x']:3d}   {'O' if d['on'] else 'X'}   {d['r']:8.5f}   {d['r_obs']:9.5f}     "
                  f"{d['r_img'][0]:9.5f}      {d['r_img'][1:].mean():9.5f}         {d['p'][0]:.3f}   {d['v']:8.4f}")

# 요약 1: 관측 후 보상 예측이 제때/늦음을 가르는가 (t>=1). 실제 보상은 제때면 0, 늦으면 벌점
on = [d["r_obs"] for n in names for d in rows[n] if d["t"] >= 1 and d["on"]]
off = [d["r_obs"] for n in names for d in rows[n] if d["t"] >= 1 and not d["on"]]
print(f"\n[요약] 벌점 = {pen:.5f}")
print(f"관측 후 예측 보상: 제때인 스텝 {np.mean(on):.5f} (실제 0, n={len(on)})   늦은 스텝 {np.mean(off):.5f} (실제 {pen:.5f}, n={len(off)})")
# 요약 2: 제때인 상태에서 오른쪽을 상상하면 벌점이 없다고 예측하는가. 실제로는 오른쪽 0, 나머지 벌점
A = rows["A 계속 오른쪽"]
for lo, hi in ((0, 0), (1, 1), (2, 5), (6, 39)):
    seg = [d for d in A if lo <= d["t"] <= hi]
    print(f"계속 오른쪽으로 온 상태 t={lo}~{hi}: 상상 r̂(오른쪽) {np.mean([d['r_img'][0] for d in seg]):.5f} (실제 0)   "
          f"r̂(나머지) {np.mean([d['r_img'][1:].mean() for d in seg]):.5f} (실제 {pen:.5f})   "
          f"p(오른쪽) {np.mean([d['p'][0] for d in seg]):.3f}")
# 요약 3: 같은 시점에 제때인 상태와 늦은 상태의 가치·상상 보상 차이 (t=10, 30)
for t in (10, 30):
    a, b = rows["A 계속 오른쪽"][t], rows["B 첫 행동이 위"][t]
    print(f"t={t}: 제때(A) 가치 {a['v']:.4f}, 상상 r̂(오른쪽) {a['r_img'][0]:.5f}   |   늦음(B) 가치 {b['v']:.4f}, 상상 r̂(오른쪽) {b['r_img'][0]:.5f}")
