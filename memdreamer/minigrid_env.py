"""MiniGrid (Farama `minigrid` 패키지)를 학습 루프에 꽂는 벡터 환경. 규칙·보상·스텝 제한은 패키지 그대로다.

CIG 논문 (arXiv 2605.20878, 부록 A.4.1)이 쓴 세 과제:
    MiniGrid-MultiRoom-N7-S8-v0        등록된 id가 아니다 → MultiRoomEnv(minNumRooms=7, maxNumRooms=7, maxRoomSize=8)
                                       max_steps 140 (기본값 maxNumRooms * 20)
    MiniGrid-KeyCorridorS4R3-v0        max_steps 480
    MiniGrid-ObstructedMaze-2Dlhb-v1   max_steps 576
다른 "MiniGrid-…" id는 gym.make로 만든다.

행동: 표준 7개 (left, right, forward, pickup, drop, toggle, done).
관측: 64x64x3 uint8, 에이전트 시점의 부분 관측. 논문은 64x64를 만드는 방법을 적지 않았다. 여기서는
      RGBImgPartialObsWrapper(tile_size=8) (7x7칸 → 56x56) + ImgObsWrapper 뒤에 최근접 이웃으로 64x64로 늘린다
      (출력 픽셀 i ← 입력 픽셀 floor((i + 0.5) * 56 / 64), PIL의 NEAREST와 같다).
배치: 매 reset마다 새로 뽑힌다 (MiniGrid 기본 동작). env별 시드는 cfg.seed에서 뽑아 첫 reset에만 준다.
종료: 패키지가 주는 terminated / truncated 그대로 (성공하면 terminated, max_steps에서 truncated).
성공: 스텝마다 보상 > 0 (보상을 주는 상태에 도달)인지 보고 에피소드당 한 번만 센다.
      pop_stats()의 "success"는 끝난 에피소드별 0/1, "cum_success"는 학습 시작부터의 누적 성공 수 (원소 하나)다.
"""
import gymnasium as gym
import numpy as np
from minigrid.envs import MultiRoomEnv
from minigrid.wrappers import ImgObsWrapper, RGBImgPartialObsWrapper

SIZE, TILE = 64, 8
DIRECT = {"MiniGrid-MultiRoom-N7-S8-v0": lambda: MultiRoomEnv(minNumRooms=7, maxNumRooms=7, maxRoomSize=8)}


def make_single(name):
    env = DIRECT[name]() if name in DIRECT else gym.make(name)
    return ImgObsWrapper(RGBImgPartialObsWrapper(env, tile_size=TILE))


def resize_nearest(img, size=SIZE):
    """(H,W,C) → (size,size,C) 최근접 이웃."""
    iy = ((np.arange(size) + 0.5) * img.shape[0] / size).astype(np.int64)
    ix = ((np.arange(size) + 0.5) * img.shape[1] / size).astype(np.int64)
    return img[iy[:, None], ix]


class MiniGridVecEnv:
    discrete, obs_dtype, obs_shape = True, np.uint8, (SIZE, SIZE, 3)

    def __init__(self, cfg):
        self.num_envs = E = cfg.num_envs
        self.envs = [make_single(cfg.env) for _ in range(E)]
        self.act_dim = int(self.envs[0].action_space.n)               # 7
        self.max_steps = self.envs[0].unwrapped.max_steps
        self.rng = np.random.default_rng(cfg.seed)
        self.eye = np.eye(self.act_dim, dtype=np.float32)
        self.prev_done = np.zeros(E, bool)
        self.succeeded = np.zeros(E, bool)                            # 이번 에피소드에서 성공을 이미 셌는가
        self.cum_success = 0
        self.stats = {"success": []}

    def reset(self):
        seeds = self.rng.integers(0, 2 ** 31 - 1, self.num_envs)
        self.prev_done[:], self.succeeded[:] = False, False
        return np.stack([resize_nearest(e.reset(seed=int(s))[0]) for e, s in zip(self.envs, seeds)])

    def random_action(self):
        return self.eye[self.rng.integers(0, self.act_dim, self.num_envs)]

    def step(self, action):
        a = action.argmax(-1)
        E = self.num_envs
        obs, rew = np.zeros((E, *self.obs_shape), np.uint8), np.zeros(E, np.float32)
        term, trunc = np.zeros(E, bool), np.zeros(E, bool)
        for i, e in enumerate(self.envs):                             # 환경 상호작용 자체가 순차적
            if self.prev_done[i]:                                     # 직전에 끝난 env는 이번 step에 리셋만 한다
                obs[i], self.succeeded[i] = resize_nearest(e.reset()[0]), False
                continue
            o, rew[i], term[i], trunc[i], _ = e.step(int(a[i]))
            obs[i] = resize_nearest(o)
            if rew[i] > 0 and not self.succeeded[i]:
                self.succeeded[i] = True
                self.cum_success += 1
            if term[i] or trunc[i]:
                self.stats["success"].append(float(self.succeeded[i]))
        self.prev_done = term | trunc
        return obs, rew, term, trunc

    def pop_stats(self):
        out, self.stats = self.stats, {"success": []}
        out["cum_success"] = [float(self.cum_success)]
        return out

    def close(self):
        for e in self.envs:
            e.close()
