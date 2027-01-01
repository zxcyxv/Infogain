"""TMazeVecEnv가 공식 T-Maze (twni2016/Memory-RL) 그대로인지 대조한다: python -m tests.test_tmaze

공식 저장소가 memdreamer/tmaze.py에 적힌 자리에 있어야 한다. 대조하는 것:
  - 불러온 파일이 기록한 커밋의 envs/tmaze.py 그대로인가
  - 환경을 만드는 인자가 공식 설정 파일이 register에 넘기는 것과 같은가 (설정 파일을 실제로 실행해 받아 낸다)
  - 정해 둔 정책의 수익: 최적 1, 기억 없이 오른쪽으로 간 뒤 팔을 찍기 0.5, 최악 -1 (Active는 -(L+1)/L)
"""
import importlib.util
import os
import subprocess
import sys
import types

import numpy as np
import torch

from memdreamer import tmaze
from memdreamer.agent import Agent
from memdreamer.config import Config
from memdreamer.envs import make_env
from memdreamer.replay import Replay

EYE = np.eye(4, dtype=np.float32)
RIGHT, UP, LEFT, DOWN = 0, 1, 2, 3
LENGTHS = (10, 250)


def make(name, L, E, seed=0):
    return make_env(Config(env=name, tmaze_length=L, num_envs=E, seed=seed))


def official_register_args(name, L):
    """공식 설정 파일 configs/envs/<name>.py를 실행해 gym register에 넘기는 인자를 받아 낸다.
    설정 파일이 import하는 것 중 지금 환경에 없는 것(ml_collections, gym 0.21, configs 패키지)은 빈 껍데기로 채운다."""
    calls = []
    stub = {n: types.ModuleType(n) for n in ("ml_collections", "gym", "gym.envs", "gym.envs.registration",
                                             "configs", "configs.envs", "configs.envs.terminal_fns")}
    stub["ml_collections"].ConfigDict = type("ConfigDict", (), {})
    stub["gym.envs.registration"].register = lambda *a, **kw: calls.append((a, kw))
    stub["configs.envs.terminal_fns"].finite_horizon_terminal = "finite_horizon_terminal"
    path = os.path.join(tmaze.official_dir(), "configs", "envs", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"memory_rl_config_{name}", path)
    module = importlib.util.module_from_spec(spec)
    saved = {n: sys.modules.get(n) for n in stub}
    sys.modules.update(stub)
    try:
        spec.loader.exec_module(module)
        config = module.get_config()
        assert config.terminal_fn == "finite_horizon_terminal" and config.distract_reward == 0.0
        config.env_name = L                                       # --config_env.env_name L
        module.create_fn(config)
    finally:
        for n, m in saved.items():
            if m is None:
                del sys.modules[n]
            else:
                sys.modules[n] = m
    (args, kw), = calls
    return kw


def test_official_source():
    """불러온 모듈이 기록한 커밋의 공식 파일이다. 저장소가 git 클론이면 HEAD와 작업 트리도 확인한다."""
    root, mod = tmaze.official_dir(), tmaze.load_official()
    assert os.path.samefile(mod.__file__, os.path.join(root, "envs", "tmaze.py"))
    assert "gym" not in sys.modules or sys.modules["gym"] is not mod.gym      # shim은 불러오는 동안만
    if os.path.isdir(os.path.join(root, ".git")):
        git = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True, text=True, check=True).stdout
        assert git("rev-parse", "HEAD").strip() == tmaze.OFFICIAL_COMMIT
        assert git("status", "--porcelain", "--", "envs", "configs").strip() == ""


def test_matches_official_config():
    """어댑터가 만든 환경의 클래스·인자·에피소드 길이 == 공식 설정이 register에 넘기는 것."""
    for name, (cls, extra) in tmaze.VARIANTS.items():
        for L in LENGTHS:
            kw = official_register_args(name, L)
            env = make(name, L, 2)
            assert kw["entry_point"] == f"envs.tmaze:{cls}" and kw["max_episode_steps"] == L + extra
            assert kw["kwargs"] == dict(corridor_length=L, penalty=-1.0 / L, distract_reward=0.0)
            for e in env.envs:
                assert type(e) is getattr(tmaze.load_official(), cls)
                assert (e.corridor_length, e.penalty, e.distract_reward) == tuple(kw["kwargs"].values())
                assert e.episode_length == kw["max_episode_steps"] == env.episode_length
                assert e.goal_reward == 1.0 and e.oracle_length == (extra - 1) // 2
                assert e.ambiguous_position and not e.expose_goal and not e.add_timestep
            assert env.obs_shape == (2,) and env.act_dim == 4 and env.discrete and env.obs_dtype == np.float32


def test_observations():
    """관측은 O에 처음 들어갔을 때 [0, goal], J·G1·G2에서 [1, y], 그 밖에는 [0, 0]. 목표는 균등하게 뽑힌다."""
    L, E = 5, 4000
    for name in tmaze.VARIANTS:
        env = make(name, L, E)
        obs = env.reset()
        goal = np.array([e.goal_y for e in env.envs], np.float32)
        assert set(np.unique(goal)) == {-1.0, 1.0} and abs((goal == 1).mean() - 0.5) < 0.03
        step = lambda a: env.step(EYE[np.full(E, a)])[0]
        if name == "tmaze_passive":                               # O에서 출발: 리셋 관측에 목표가 보인다
            assert np.array_equal(obs, np.stack([0 * goal, goal], 1))
        else:                                                     # O 오른쪽 칸에서 출발: 빈 관측, 왼쪽으로 가면 보인다
            assert not obs.any()
            assert np.array_equal(step(LEFT), np.stack([0 * goal, goal], 1))
        assert not step(RIGHT).any()
        assert not step(LEFT).any() and all(e.x == 0 for e in env.envs)       # O 재방문: 다시 보여 주지 않는다
        env = make(name, L, 2)                                    # 복도 끝까지: 복도는 빈 관측, J / G1 / G2는 [1, y]
        env.reset()
        for _ in range(L - 1):
            assert not env.step(EYE[[RIGHT, RIGHT]])[0].any()
        assert np.array_equal(env.step(EYE[[RIGHT, RIGHT]])[0], [[1, 0], [1, 0]])
        assert np.array_equal(env.step(EYE[[UP, DOWN]])[0], [[1, 1], [1, -1]])
        assert [(e.x - e.oracle_length, e.y) for e in env.envs] == [(L, 1), (L, -1)]


def rollout(name, L, policy, E, episodes, seed=0):
    """어댑터의 step만으로 에피소드를 굴려 수익을 모은다 (train.py와 같은 방식: 종료 다음 step은 리셋).
    policy(t, goal) → 행동 (E,). goal은 지금까지 관측에서 본 목표 (없으면 0): 기억이 있는 정책만 쓴다."""
    env = make(name, L, E, seed)
    obs, rets = env.reset(), []
    for _ in range(episodes):
        ret, goal = np.zeros(E), np.zeros(E)
        for t in range(env.episode_length):
            goal = np.where((obs[:, 0] == 0) & (obs[:, 1] != 0), obs[:, 1], goal)
            obs, rew, term, trunc = env.step(EYE[policy(t, goal)])
            ret += rew
            assert term.all() == (t == env.episode_length - 1) and term.all() == term.any() and not trunc.any()
        rets.append(ret)
        obs, rew, term, trunc = env.step(EYE[np.zeros(E, int)])   # 리셋 step: 행동은 무시된다
        assert not rew.any() and not term.any() and all(e.time_step == 0 for e in env.envs)
    return np.concatenate(rets), env


def scripted_returns(name, L):
    T, active = L + tmaze.VARIANTS[name][1], name == "tmaze_active"
    seed = L + active                                             # (과제, 길이)마다 다른 목표열·팔 선택
    rng = np.random.default_rng(1000 + seed)
    const = lambda a: (lambda t, goal: np.full(len(goal), a))
    arm = lambda goal: np.where(goal > 0, UP, DOWN)
    optimal = lambda t, goal: (const(LEFT)(t, goal) if active and t == 0 else arm(goal) if t == T - 1
                               else const(RIGHT)(t, goal))
    guess = lambda t, goal: rng.choice([UP, DOWN], len(goal)) if t == T - 1 else const(RIGHT)(t, goal)
    out = {}
    out["optimal"], env = rollout(name, L, optimal, 8, 3)
    stats = env.pop_stats()
    assert stats["success"] == [1.0] * 24 and stats.get("oracle", [1.0] * 24) == [1.0] * 24
    out["guess"], env = rollout(name, L, guess, 128, 8, seed)    # 1024 에피소드
    stats = env.pop_stats()
    assert np.array_equal(stats["success"], out["guess"]) and not any(stats.get("oracle", []))
    out["stay"], _ = rollout(name, L, const(UP), 8, 2)            # 출발점에서 벽만 민다
    out["left"], _ = rollout(name, L, const(LEFT), 8, 2)          # Passive: 제자리 / Active: O로 가서 머문다
    return out


def test_scripted_returns(verbose=False):
    for name in tmaze.VARIANTS:
        for L in LENGTHS:
            r = scripted_returns(name, L)
            if verbose:
                print(name, L, {k: round(float(v.mean()), 6) for k, v in r.items()})
            assert np.allclose(r["optimal"], 1.0, atol=1e-6)
            assert set(np.unique(r["guess"])) == {0.0, 1.0} and abs(r["guess"].mean() - 0.5) < 0.05
            assert np.allclose(r["stay"], -1.0, atol=1e-5)
            # 최악: Passive -1. Active는 O로 가서 머물면 벌점 스텝이 L+1개라 -(L+1)/L (공식 코드, 논문 설명의 -1과 다르다)
            worst = -(L + 1) / L if name == "tmaze_active" else -1.0
            assert np.allclose(r["left"], worst, atol=1e-5)


def test_return_range():
    """짧은 복도에서 행동열 전부(4^T개) × 목표 둘을 굴려 수익의 최댓값·최솟값을 확인한다."""
    for name, (_, extra) in tmaze.VARIANTS.items():
        for L in (2, 3):
            T = L + extra
            seqs = np.stack(np.meshgrid(*[np.arange(4)] * T, indexing="ij"), -1).reshape(-1, T)      # (4^T, T)
            rets = []
            for goal in (-1, 1):
                env = make(name, L, len(seqs))
                env.reset()
                for e in env.envs:
                    e.goal_y = goal                               # 행동열이 관측을 보지 않으므로 목표만 고정한다
                ret = np.zeros(len(seqs))
                for t in range(T):
                    obs, rew, term, _ = env.step(EYE[seqs[:, t]])
                    ret += rew
                assert term.all()
                rets.append(ret)
            rets = np.stack(rets)
            worst = -(L + 1) / L if name == "tmaze_active" else -1.0
            assert np.isclose(rets.max(), 1.0) and np.isclose(rets.min(), worst, atol=1e-6)
            if name == "tmaze_passive":                           # 수익 1인 행동열은 목표마다 하나뿐이다
                assert (np.isclose(rets, 1.0).sum(1) == 1).all()  # (Active는 두 스텝 여유가 있어 O를 건너뛴 찍기도 1이 된다)


def test_step_interface():
    """종료는 에피소드 길이에서 terminal (truncation 없음), 다음 step은 리셋 관측·보상 0, 시드가 같으면 목표열이 같다."""
    goals = []
    for actions in ("random", "up"):                              # 목표열은 행동과 무관하다
        env = make("tmaze_active", 4, 3, seed=5)                  # 생성자가 전역 난수 시드를 건다
        env.reset()
        seq = [[e.goal_y for e in env.envs]]
        for t in range(7):
            obs, rew, term, trunc = env.step(env.random_action() if actions == "random" else EYE[[UP] * 3])
            assert obs.shape == (3, 2) and obs.dtype == np.float32 and rew.dtype == np.float32
            assert term.tolist() == [t == 6] * 3 and not trunc.any()
        obs, rew, term, trunc = env.step(EYE[[LEFT] * 3])         # 리셋 step: 행동은 무시된다
        assert not obs.any() and not rew.any() and not term.any() and all(e.x == 1 for e in env.envs)
        goals.append(seq + [[e.goal_y for e in env.envs]])
        assert env.pop_stats().keys() == {"success", "oracle"} and env.pop_stats() == {"success": [], "oracle": []}
    assert goals[0] == goals[1]


def test_train_step():
    """어댑터 → Replay → Agent.act / train_step 이 이어진다 (작은 모델, CPU, train.py와 같은 순서)."""
    torch.manual_seed(0)
    cfg = Config(env="tmaze_passive", tmaze_length=6, num_envs=2, device="cpu", stoch=4, classes=4, hidden=32, d_val=32,
                 d_key=16, mem_heads=4, horizon=3, post="obs", post_det=True, lookahead=True, imag_full_ctx=True,
                 ig_mode="kl")
    env = make_env(cfg)
    agent = Agent(cfg, env.obs_shape, env.act_dim, env.discrete)
    replay = Replay(100, env.num_envs, env.obs_shape, env.obs_dtype, env.act_dim)
    obs, prev, first, prev_done = env.reset(), np.zeros((2, 4), np.float32), np.ones(2, bool), np.zeros(2, bool)
    rew, cont, state = np.zeros(2, np.float32), np.ones(2, np.float32), None
    for _ in range(40):
        replay.add(obs, prev, rew, cont, first)
        a, state, _ = agent.act(torch.from_numpy(obs), torch.from_numpy(prev), torch.from_numpy(first), state)
        obs, rew, term, trunc = env.step(a.numpy())
        first = prev_done
        prev, cont, prev_done = a.numpy() * ~first[:, None], 1.0 - term.astype(np.float32), term | trunc
    m = agent.train_step(replay.sample(3, 16, "cpu"))
    assert {"wm/loss", "ac/actor_loss", "ac/critic_loss"} <= set(m)
    assert all(torch.isfinite(v).all() for v in m.values())


if __name__ == "__main__":
    test_official_source()
    test_matches_official_config()
    test_observations()
    test_return_range()
    test_step_interface()
    test_train_step()
    test_scripted_returns(verbose=True)
    print("ok")
