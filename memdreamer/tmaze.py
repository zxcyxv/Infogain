"""T-Maze (Ni et al., NeurIPS 2023, arXiv 2307.03864) 공식 환경을 그대로 쓰는 벡터 환경.

환경은 다시 구현하지 않는다. 공식 저장소 twni2016/Memory-RL (커밋 OFFICIAL_COMMIT)의 envs/tmaze.py를 파일 경로로
불러와 TMazeClassicPassive / TMazeClassicActive 클래스를 수정 없이 쓴다. 이 파일이 하는 일은 세 가지뿐이다.
  1. 호환 shim: 공식 파일은 `import gym` (gym 0.21)을 하는데 지금 환경에는 gymnasium만 있다. 공식 파일이 쓰는
     gym.Env / gym.spaces.Discrete / gym.spaces.Box는 gymnasium에도 같은 이름으로 있으므로, 불러오는 동안만 `gym`이
     gymnasium을 가리키게 한다. reset() → obs, step() → (obs, rew, done, info)인 옛 API는 아래에서 직접 받는다.
  2. 공식 설정(configs/envs/tmaze_{passive,active}.py)과 같은 인자로 환경을 만든다. 길이 L = config_env.env_name:
         corridor_length=L, penalty=-1/L, distract_reward=0 (goal_reward는 기본값 1)
     에피소드 길이(공식 max_episode_steps)는 Passive L+1, Active L+3 스텝으로 환경이 스스로 끝낸다.
  3. 학습 루프 인터페이스(one-hot 행동, 종료 다음 step에 리셋 관측)에 맞춘다.

공식 저장소는 $MEMORY_RL_DIR, 없으면 <이 저장소>/../third_party/Memory-RL 에서 찾는다:
    git clone https://github.com/twni2016/Memory-RL <경로> && git -C <경로> checkout c9b8b398d4aedc8b25abc8b021c5019a6d12b85d
envs/tmaze.py의 SHA-256이 OFFICIAL_SHA256과 다르면 불러오지 않는다 (환경이 모르는 사이에 바뀌는 것을 막는다).

과제 (공식 코드 기준). 지도는  O - S - ... - J  에 J 위아래로 G1(y=+1) / G2(y=-1). 맞는 목표 goal_y ∈ {-1, +1}은
에피소드마다 균등하게 뽑힌다.
  관측 (2,) float32: O에 처음 들어간 순간 [0, goal_y] / J·G1·G2 [1, y] / 그 밖의 모든 칸과 O 재방문 [0, 0]
  행동 4개: 0 오른쪽(x+1), 1 위(y+1), 2 왼쪽(x-1), 3 아래(y-1). 벽 쪽으로는 움직이지 않는다
  보상: 마지막 스텝은 1[y == goal_y], 그 전 스텝 t는 x < t - o 이면 penalty (o = 출발점과 O의 거리: Passive 0, Active 1)
  Passive: O에서 출발하므로 리셋 관측에 goal_y가 보인다. 최적 1, 기억 없는 최선 0.5, 최악 -1
  Active : O가 출발점 왼쪽 한 칸. 최적 1 (왼쪽 1, 오른쪽 L+1, 팔 1), 기억 없는 최선 0.5, 최악 -(L+1)/L
           (벌점을 받을 수 있는 스텝은 L+1개인데 벌점은 -1/L이다. 논문 식의 분모 T-2 = L+1과 다르다)
  종료: 공식 설정의 terminal_fn = finite_horizon_terminal 을 따라 마지막 스텝을 terminal로 돌려준다 (truncation 없음).
  난수: 공식 환경은 goal_y를 전역 np.random으로 뽑는다. 공식 main.py (system.reproduce)처럼 생성자에서
        np.random.seed(cfg.seed)를 건다.
"""
import contextlib
import hashlib
import importlib.util
import io
import os
import sys

import gymnasium
import numpy as np

OFFICIAL_COMMIT = "c9b8b398d4aedc8b25abc8b021c5019a6d12b85d"
OFFICIAL_SHA256 = "f14c10cb5f3e39e76c355817ae2f1dab10f146e6a2f99842ffd4fe8a6d3c6527"     # envs/tmaze.py
DEFAULT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           "third_party", "Memory-RL")
# env 이름 → (공식 클래스, 에피소드 길이 - L)
VARIANTS = {"tmaze_passive": ("TMazeClassicPassive", 1), "tmaze_active": ("TMazeClassicActive", 3)}
_module = None


def official_dir():
    return os.environ.get("MEMORY_RL_DIR", DEFAULT_DIR)


def load_official():
    """공식 envs/tmaze.py를 모듈로 불러온다 (한 번만). 공식 저장소를 sys.path에 넣지 않는다."""
    global _module
    if _module is not None:
        return _module
    path = os.path.join(official_dir(), "envs", "tmaze.py")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"공식 T-Maze 파일이 없습니다: {path} (받는 방법은 memdreamer/tmaze.py 맨 위)")
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != OFFICIAL_SHA256:
        raise RuntimeError(f"{path} 가 커밋 {OFFICIAL_COMMIT[:7]}의 파일과 다릅니다 (sha256 {digest})")
    spec = importlib.util.spec_from_file_location("memory_rl_tmaze", path)
    module = importlib.util.module_from_spec(spec)
    saved = sys.modules.get("gym")
    sys.modules["gym"] = gymnasium                                # shim: 공식 파일의 `import gym`
    try:
        spec.loader.exec_module(module)
    finally:
        if saved is None:
            del sys.modules["gym"]
        else:
            sys.modules["gym"] = saved
    _module = module
    return module


class TMazeVecEnv:
    discrete, act_dim, obs_dtype = True, 4, np.float32

    def __init__(self, cfg):
        name, extra = VARIANTS[cfg.env]
        cls, L = getattr(load_official(), name), cfg.tmaze_length
        self.num_envs = E = cfg.num_envs
        with contextlib.redirect_stdout(io.StringIO()):               # 공식 생성자가 지도 배열을 print한다
            self.envs = [cls(corridor_length=L, penalty=-1.0 / L, distract_reward=0.0) for _ in range(E)]
        self.episode_length = L + extra                               # 공식 설정의 max_episode_steps
        assert all(e.episode_length == self.episode_length for e in self.envs)
        assert self.envs[0].action_space.n == self.act_dim
        self.obs_shape = self.envs[0].observation_space.shape         # (2,)
        np.random.seed(cfg.seed)                                      # 공식 환경의 goal_y 샘플링 (전역 난수)
        self.rng = np.random.default_rng(cfg.seed)                    # random_action 전용
        self.eye = np.eye(self.act_dim, dtype=np.float32)
        self.prev_done = np.zeros(E, bool)
        # 끝난 에피소드: 맞는 목표에서 끝났는가 (+ Active: O를 방문했는가)
        self.stats = {k: [] for k in (("success", "oracle") if cfg.env == "tmaze_active" else ("success",))}

    def reset(self):
        self.prev_done[:] = False
        return np.stack([e.reset() for e in self.envs])

    def random_action(self):
        return self.eye[self.rng.integers(0, self.act_dim, self.num_envs)]

    def step(self, action):
        a = action.argmax(-1)
        E = self.num_envs
        obs, rew, term = np.zeros((E, *self.obs_shape), np.float32), np.zeros(E, np.float32), np.zeros(E, bool)
        for i, e in enumerate(self.envs):                             # 환경 상호작용 자체가 순차적
            if self.prev_done[i]:                                     # 직전에 끝난 env는 이번 step에 리셋만 한다
                obs[i] = e.reset()
                continue
            obs[i], rew[i], term[i], _ = e.step(int(a[i]))
            if term[i]:
                self.stats["success"].append(float(rew[i] > 0))
                if "oracle" in self.stats:
                    self.stats["oracle"].append(float(e.oracle_visited))
        self.prev_done = term
        return obs, rew, term, np.zeros(E, bool)

    def pop_stats(self):
        out, self.stats = self.stats, {k: [] for k in self.stats}
        return out

    def close(self):
        pass
