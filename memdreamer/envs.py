import gymnasium as gym
import numpy as np


class ActionRepeat(gym.Wrapper):
    def __init__(self, env, n):
        super().__init__(env)
        self.n = n

    def step(self, action):
        total = 0.0
        for _ in range(self.n):          # 환경 상호작용 자체가 순차적
            obs, r, term, trunc, info = self.env.step(action)
            total += r
            if term or trunc:
                break
        return obs, total, term, trunc, info


def make_env(cfg):
    if cfg.env == "maze":
        from .maze import MazeVecEnv
        return MazeVecEnv(cfg)
    if cfg.env == "cuechain":
        from .cue_chain import CueChainVecEnv
        return CueChainVecEnv(cfg)
    if cfg.env in ("tmaze_passive", "tmaze_active"):
        from .tmaze import TMazeVecEnv
        return TMazeVecEnv(cfg)
    if cfg.env.startswith("MiniGrid-"):
        from .minigrid_env import MiniGridVecEnv
        return MiniGridVecEnv(cfg)
    return VecEnv(cfg)


class VecEnv:
    """gymnasium 벡터 env 래퍼 (autoreset NEXT_STEP: 종료 다음 step에서 리셋 관측 반환).

    행동은 에이전트 표현(이산: one-hot, 연속: [-1,1])으로 받아 env 표현으로 변환한다.
    """

    def __init__(self, cfg):
        def thunk():
            env = gym.make(cfg.env)
            return ActionRepeat(env, cfg.action_repeat) if cfg.action_repeat > 1 else env

        cls = gym.vector.AsyncVectorEnv if cfg.async_envs else gym.vector.SyncVectorEnv
        self.envs = cls([thunk] * cfg.num_envs)
        self.num_envs = cfg.num_envs
        ospace, aspace = self.envs.single_observation_space, self.envs.single_action_space
        self.obs_shape, self.obs_dtype = ospace.shape, (np.uint8 if len(ospace.shape) == 3 else np.float32)
        if len(self.obs_shape) not in (1, 3):
            raise ValueError(f"지원하지 않는 관측 shape: {self.obs_shape}")
        self.discrete = isinstance(aspace, gym.spaces.Discrete)
        self.act_dim = aspace.n if self.discrete else aspace.shape[0]
        if not self.discrete:
            self.low, self.high = aspace.low, aspace.high
        self.seed = cfg.seed
        self.rng = np.random.default_rng(cfg.seed)

    def reset(self):
        obs, _ = self.envs.reset(seed=self.seed)
        return obs.astype(self.obs_dtype, copy=False)

    def random_action(self):
        if self.discrete:
            return np.eye(self.act_dim, dtype=np.float32)[self.rng.integers(0, self.act_dim, self.num_envs)]
        return self.rng.uniform(-1, 1, (self.num_envs, self.act_dim)).astype(np.float32)

    def step(self, action):
        if self.discrete:
            env_action = action.argmax(-1)
        else:
            env_action = self.low + (np.clip(action, -1, 1) + 1) * 0.5 * (self.high - self.low)
        obs, rew, term, trunc, _ = self.envs.step(env_action)
        return obs.astype(self.obs_dtype, copy=False), rew.astype(np.float32), term, trunc

    def close(self):
        self.envs.close()
