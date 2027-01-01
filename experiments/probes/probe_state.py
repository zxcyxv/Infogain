"""같은 시점에 '계속 오른쪽으로 온 판'과 '한 번 벗어난 판'의 모델 상태가 얼마나 다른가.
h: 보상 예측기가 보는 상태.  look: 정책·가치함수만 추가로 보는 행동별 조회 [h(a), log(1+s(a))].
사용: python probe_state.py <코드 폴더> <실행 폴더> [--fresh]"""
import shlex, sys
import numpy as np, torch
code, run = sys.argv[1], sys.argv[2]
fresh = "--fresh" in sys.argv
sys.path.insert(0, code)
from memdreamer.agent import Agent
from memdreamer.config import Config
from memdreamer.envs import make_env
R, U = 0, 1
K = 40
plans = [[R] * K, [R] * 5 + [U] + [R] * (K - 6), [U] + [R] * (K - 1)]      # A 제때, D 여섯째에 위, B 첫째에 위
cfg = Config.from_args(shlex.split(open(f"{run}/cmd.txt").read())[2:])
if not fresh:
    ck = torch.load(f"{run}/ckpt.pt", map_location="cpu"); cfg = Config(**ck["config"])
cfg.num_envs, cfg.device, cfg.compile = len(plans), "cpu", False
torch.manual_seed(0); np.random.seed(0)
env = make_env(cfg)
for e in env.envs:                       # 세 판의 목표를 같게 (첫 관측이 같도록)
    pass
agent = Agent(cfg, env.obs_shape, env.act_dim, env.discrete)
if not fresh:
    agent.load_state_dict(ck["agent"])
agent.eval()
eye = np.eye(4, dtype=np.float32)
while True:                              # 세 판의 목표가 같아질 때까지 리셋
    obs = env.reset()
    if len({float(o[1]) for o in obs}) == 1:
        break
E = len(plans)
pa, first = np.zeros((E, 4), np.float32), np.ones(E, bool)
state = agent.rssm.initial(E, "cpu")
rel = lambda a, b: float((a - b).norm() / a.norm().clamp_min(1e-9))
print("  t | h 차이: 제때 vs 여섯째에 벗어남 | 제때 vs 첫째에 벗어남 || 조회 s 차이: vs 여섯째 | vs 첫째   (상대 크기, 0이면 완전히 같음)")
with torch.no_grad():
    for t in range(K + 1):
        W, z, h, _, _ = agent.rssm.obs_step(*state, agent.rssm.in_a(torch.from_numpy(pa)),
                                            agent.rssm.post_e(agent.encoder(torch.from_numpy(obs))), torch.from_numpy(first))
        state = (W, z)
        pre = agent.rssm.lookahead(W, z)
        s = torch.log1p(pre[1][2]).flatten(1)                 # (E, A·G): 행동별·헤드별 새로움
        if t in (1, 2, 5, 6, 7, 8, 10, 15, 20, 30, 40):
            print(f"{t:3d} |        {rel(h[0], h[1]):.4f}              |      {rel(h[0], h[2]):.4f}        ||        {rel(s[0], s[1]):.4f}      |  {rel(s[0], s[2]):.4f}")
        if t == K:
            break
        act = eye[[p[t] for p in plans]]
        obs, _, _, _ = env.step(act)
        pa, first = act, np.zeros(E, bool)
