"""MiniGridVecEnv가 minigrid 패키지의 과제를 바꾸지 않고 전달하는지 확인한다: python -m tests.test_minigrid

  - 행동 7개, 관측 (64,64,3) uint8, 스텝 제한 140 / 480 / 576
  - 보상·종료·관측이 패키지로 직접 만든 환경과 스텝마다 같다 (관측은 최근접 이웃 확대만 다르다)
  - 배치가 reset마다 바뀐다
  - 성공 표시: 실제 에피소드에서 목표에 닿으면 한 번 세고, 한 에피소드에서 두 번 세지 않는다
"""
import gymnasium as gym
import numpy as np
import torch
from minigrid.core.actions import Actions
from minigrid.core.constants import DIR_TO_VEC
from minigrid.envs import KeyCorridorEnv, MultiRoomEnv, ObstructedMaze_Full_V1
from minigrid.wrappers import ImgObsWrapper, RGBImgPartialObsWrapper

from memdreamer.agent import Agent
from memdreamer.config import Config
from memdreamer.envs import make_env
from memdreamer.minigrid_env import MiniGridVecEnv, resize_nearest
from memdreamer.nets import ConvEncoder
from memdreamer.replay import Replay

MULTIROOM = "MiniGrid-MultiRoom-N7-S8-v0"
TASKS = {MULTIROOM: (MultiRoomEnv, 140), "MiniGrid-KeyCorridorS4R3-v0": (KeyCorridorEnv, 480),
         "MiniGrid-ObstructedMaze-2Dlhb-v1": (ObstructedMaze_Full_V1, 576)}
EYE = np.eye(7, dtype=np.float32)


def make(name, E, seed=0):
    env = make_env(Config(env=name, num_envs=E, seed=seed))
    assert isinstance(env, MiniGridVecEnv)
    return env


def layout(e):
    u = e.unwrapped
    return u.grid.encode().tobytes(), tuple(int(x) for x in u.agent_pos), int(u.agent_dir)


def test_spec():
    for name, (cls, max_steps) in TASKS.items():
        env = make(name, 2)
        obs = env.reset()
        assert env.discrete and env.act_dim == 7 and env.obs_shape == (64, 64, 3) and env.obs_dtype == np.uint8
        assert obs.shape == (2, 64, 64, 3) and obs.dtype == np.uint8 and obs.max() > 0
        assert env.max_steps == max_steps
        for e in env.envs:
            u = e.unwrapped
            assert type(u) is cls and u.max_steps == max_steps and u.agent_view_size == 7
            assert e.action_space == gym.spaces.Discrete(7) and u.actions is Actions
            assert [a.name for a in Actions] == ["left", "right", "forward", "pickup", "drop", "toggle", "done"]
            assert e.observation_space.shape == (56, 56, 3)
            if name == MULTIROOM:                                 # 등록된 id가 아니라 직접 만든다
                assert (u.minNumRooms, u.maxNumRooms, u.maxRoomSize, len(u.rooms)) == (7, 7, 8, 7)
            else:
                assert u.spec.id == name
        obs, rew, term, trunc = env.step(env.random_action())
        assert obs.shape == (2, 64, 64, 3) and obs.dtype == np.uint8 and rew.dtype == np.float32
        assert rew.shape == term.shape == trunc.shape == (2,)
        env.close()


def test_resize():
    """56 → 64 최근접 이웃: 입력 픽셀을 하나도 버리지 않고, PIL의 NEAREST와 같다."""
    img = np.random.default_rng(0).integers(0, 256, (56, 56, 3), dtype=np.uint8)
    out = resize_nearest(img)
    idx = ((np.arange(64) + 0.5) * 56 / 64).astype(int)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8 and np.array_equal(np.unique(idx), np.arange(56))
    assert np.array_equal(out[np.searchsorted(idx, np.arange(56))][:, np.searchsorted(idx, np.arange(56))], img)
    try:
        from PIL import Image
    except ImportError:
        return
    assert np.array_equal(out, np.array(Image.fromarray(img).resize((64, 64), Image.NEAREST)))


def test_matches_package(steps=620):
    """같은 시드·같은 행동열로 패키지 환경을 직접 굴린 것과 보상·종료·관측이 스텝마다 같다 (자동 리셋 구간 포함)."""
    for name, (cls, max_steps) in TASKS.items():
        E, seed = 2, 3
        env = make(name, E, seed)
        base = lambda: (MultiRoomEnv(minNumRooms=7, maxNumRooms=7, maxRoomSize=8) if name == MULTIROOM
                        else gym.make(name))
        refs = [ImgObsWrapper(RGBImgPartialObsWrapper(base(), tile_size=8)) for _ in range(E)]
        seeds = np.random.default_rng(seed).integers(0, 2 ** 31 - 1, E)
        obs = env.reset()
        want = [r.reset(seed=int(s))[0] for r, s in zip(refs, seeds)]
        assert all(w.shape == (56, 56, 3) for w in want) and np.array_equal(obs, np.stack([resize_nearest(w) for w in want]))
        rng, done, ends = np.random.default_rng(1), np.zeros(E, bool), 0
        for _ in range(steps):
            a = rng.integers(0, 7, E)
            obs, rew, term, trunc = env.step(EYE[a])
            for i, r in enumerate(refs):
                if done[i]:                                       # 끝난 다음 step: 새 배치의 리셋 관측, 보상 0
                    o, (rw, tm, tr) = r.reset()[0], (0.0, False, False)
                else:
                    o, rw, tm, tr, _ = r.step(int(a[i]))
                    assert not tr or r.unwrapped.step_count == max_steps      # 스텝 제한은 과제 기본값
                assert np.array_equal(obs[i], resize_nearest(o)) and rew[i] == np.float32(rw)
                assert (term[i], trunc[i]) == (tm, tr)
                assert layout(env.envs[i]) == layout(r)
            done = term | trunc
            ends += int(done.sum())
        assert ends >= 1
        env.close()


def test_layout_resampled():
    """배치는 reset마다, env마다 다르다. 아무것도 하지 않으면 정확히 max_steps에서 truncate되고 성공은 0이다."""
    for name, (cls, max_steps) in TASKS.items():
        env = make(name, 2)
        env.reset()
        first = [layout(e) for e in env.envs]
        noop = EYE[[Actions.done, Actions.done]]
        for t in range(max_steps):
            obs, rew, term, trunc = env.step(noop)
            assert not rew.any() and not term.any() and trunc.tolist() == [t == max_steps - 1] * 2
        assert env.pop_stats() == {"success": [0.0, 0.0], "cum_success": [0.0]}
        obs, rew, term, trunc = env.step(noop)                    # 리셋 step
        second = [layout(e) for e in env.envs]
        assert not rew.any() and not term.any() and not trunc.any()
        assert all(e.unwrapped.step_count == 0 for e in env.envs)
        assert len(set(first + second)) == 4
        env.close()


def put_in_front_of_goal(e):
    """에이전트를 목표 칸 바로 앞에 목표를 보도록 옮긴다 (패키지 환경의 상태를 직접 고친다)."""
    u = e.unwrapped
    (gx, gy), = [(x, y) for x in range(u.width) for y in range(u.height)
                 if u.grid.get(x, y) is not None and u.grid.get(x, y).type == "goal"]
    for d, (dx, dy) in enumerate(DIR_TO_VEC):
        if u.grid.get(gx - dx, gy - dy) is None:                  # 빈 칸에서 d 방향을 보면 목표가 정면이다
            u.agent_pos, u.agent_dir = (gx - dx, gy - dy), d
            return
    raise AssertionError("목표 옆에 빈 칸이 없다")


def test_success_flag():
    """MultiRoom 실제 에피소드: 목표 칸에 들어가면 보상 1 - 0.9·t/140, terminated, 성공 1회. 다음 에피소드는 다시 0부터."""
    env = make(MULTIROOM, 2)
    env.reset()
    fwd_noop, noop = EYE[[Actions.forward, Actions.done]], EYE[[Actions.done, Actions.done]]
    for _ in range(4):
        obs, rew, term, trunc = env.step(noop)
    assert env.cum_success == 0 and not env.succeeded.any()
    put_in_front_of_goal(env.envs[0])
    obs, rew, term, trunc = env.step(fwd_noop)                    # 5번째 스텝에 도달
    assert np.isclose(rew[0], 1 - 0.9 * 5 / 140) and rew[1] == 0
    assert term.tolist() == [True, False] and not trunc.any()
    assert env.cum_success == 1 and env.succeeded.tolist() == [True, False]
    assert env.pop_stats() == {"success": [1.0], "cum_success": [1.0]}
    obs, rew, term, trunc = env.step(fwd_noop)                    # env 0은 리셋만: 성공 표시가 지워지고 누적은 그대로
    assert not rew.any() and not term.any() and env.cum_success == 1 and not env.succeeded.any()
    assert env.envs[0].unwrapped.step_count == 0 and env.envs[1].unwrapped.step_count == 6
    put_in_front_of_goal(env.envs[0])                             # 새 에피소드에서 다시 성공
    obs, rew, term, trunc = env.step(fwd_noop)
    assert np.isclose(rew[0], 1 - 0.9 * 1 / 140) and term[0] and env.cum_success == 2
    for _ in range(140 - 7):                                      # env 1은 스텝 제한까지: 실패로 기록된다
        obs, rew, term, trunc = env.step(noop)
    assert trunc[1] and not term[1] and env.cum_success == 2
    stats = env.pop_stats()
    assert stats["cum_success"] == [2.0] and sorted(stats["success"]) == [0.0, 1.0]
    env.close()


class RewardEveryStep:
    """매 스텝 보상을 주고 n스텝 뒤에 끝나는 가짜 환경 (성공을 에피소드당 한 번만 세는지 보기 위한 것)."""

    def __init__(self, n):
        self.n, self.t, self.obs = n, 0, np.zeros((56, 56, 3), np.uint8)

    def reset(self, seed=None):
        self.t = 0
        return self.obs, {}

    def step(self, action):
        self.t += 1
        return self.obs, 1.0, self.t >= self.n, False, {}

    def close(self):
        pass


def test_success_counted_once():
    env = make(MULTIROOM, 2)
    env.envs[1].close()
    env.envs[1] = RewardEveryStep(3)
    env.reset()
    noop = EYE[[Actions.done, Actions.done]]
    for t in range(3):
        obs, rew, term, trunc = env.step(noop)
        assert rew[1] == 1.0 and env.cum_success == 1             # 보상은 세 번, 성공은 한 번
    assert term[1] and env.pop_stats() == {"success": [1.0], "cum_success": [1.0]}
    env.step(noop)                                                # 리셋 step
    assert env.cum_success == 1 and not env.succeeded[1]
    for t in range(3):
        env.step(noop)
    assert env.pop_stats() == {"success": [1.0], "cum_success": [2.0]}
    env.close()


def test_train_step():
    """이미지 관측이 Replay → Agent.act / train_step 까지 들어간다 (작은 모델, CPU). 인코더는 16의 배수 크기만 받는다."""
    try:
        ConvEncoder((56, 56, 3), 4)
        raise RuntimeError("56x56을 받으면 64x64로 늘릴 이유가 없다")
    except AssertionError:
        pass
    torch.manual_seed(0)
    cfg = Config(env=MULTIROOM, num_envs=2, device="cpu", stoch=4, classes=4, hidden=32, d_val=32, d_key=16, mem_heads=4,
                 cnn_depth=4, horizon=3, post="obs", post_det=True, lookahead=True, imag_full_ctx=True, ig_mode="kl")
    env = make_env(cfg)
    agent = Agent(cfg, env.obs_shape, env.act_dim, env.discrete)
    assert agent.is_image
    replay = Replay(100, env.num_envs, env.obs_shape, env.obs_dtype, env.act_dim)
    obs, prev, first, prev_done = env.reset(), np.zeros((2, 7), np.float32), np.ones(2, bool), np.zeros(2, bool)
    rew, cont, state = np.zeros(2, np.float32), np.ones(2, np.float32), None
    for _ in range(24):
        replay.add(obs, prev, rew, cont, first)
        a, state, _ = agent.act(torch.from_numpy(obs), torch.from_numpy(prev), torch.from_numpy(first), state)
        obs, rew, term, trunc = env.step(a.numpy())
        first = prev_done
        prev, cont, prev_done = a.numpy() * ~first[:, None], 1.0 - term.astype(np.float32), term | trunc
    m = agent.train_step(replay.sample(3, 24, "cpu"))            # 에피소드 시작이 든 청크 (imag_full_ctx의 상상 시작 조건)
    assert {"wm/loss", "ac/actor_loss", "ac/critic_loss"} <= set(m)
    assert all(torch.isfinite(v).all() for v in m.values())
    env.close()


if __name__ == "__main__":
    for f in (test_spec, test_resize, test_matches_package, test_layout_resampled, test_success_flag,
              test_success_counted_once, test_train_step):
        f()
    print("ok")
