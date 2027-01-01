"""복도 관측에서 행동별 키가 얼마나 다른가 (헤드별 코사인 유사도). 학습 전과 학습 후 비교.
사용: python probe_keys.py <코드 폴더> <실행 폴더>"""
import shlex, sys
import numpy as np, torch
code, run = sys.argv[1], sys.argv[2]
sys.path.insert(0, code)
from memdreamer.agent import Agent
from memdreamer.config import Config
from memdreamer.envs import make_env
import torch.nn.functional as F
ck = torch.load(f"{run}/ckpt.pt", map_location="cpu")
cfg = Config(**ck["config"]); cfg.num_envs, cfg.device, cfg.compile = 1, "cpu", False
env = make_env(cfg)
names = ["오른쪽", "위", "왼쪽", "아래"]
def keys(agent, obs_vec):
    r = agent.rssm
    with torch.no_grad():
        z = r.sample_post(r.posterior(None, r.post_e(agent.encoder(torch.tensor([obs_vec], dtype=torch.float32)))))
        a_proj = r.in_a.weight.T + r.in_a.bias                       # (A, H)
        k = r.key_mlp(r.in_z(z) + a_proj)                             # (A, d_key)
        return F.normalize(k.float().unflatten(-1, (r.mem.G, r.mem.dk)), dim=-1)   # (A, G, dk)
for label, load in (("학습 전", False), ("학습 후 (25만 스텝)", True)):
    torch.manual_seed(0)
    agent = Agent(cfg, env.obs_shape, env.act_dim, env.discrete)
    if load:
        agent.load_state_dict(ck["agent"])
    agent.eval()
    for oname, o in (("복도 [0,0]", [0.0, 0.0]), ("단서 자리 [0,+1]", [0.0, 1.0])):
        k = keys(agent, o)
        cos = torch.einsum("agd,bgd->abg", k, k).mean(-1)            # 헤드 평균 코사인 (A, A)
        off = cos[~torch.eye(4, dtype=bool)]
        print(f"{label:16s} {oname:14s}: 서로 다른 행동의 키 코사인 유사도 평균 {off.mean():.4f} (최소 {off.min():.4f}, 최대 {off.max():.4f})  | 오른쪽-위 {cos[0,1]:.4f}")
    kc, ko = keys(agent, [0.0, 0.0]), keys(agent, [0.0, 1.0])
    print(f"{label:16s} 같은 행동, 복도 대 단서 자리의 키 코사인: {torch.einsum('agd,agd->ag', kc, ko).mean():.4f}")
