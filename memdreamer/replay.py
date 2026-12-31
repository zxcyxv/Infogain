import numpy as np
import torch


class Replay:
    """env별 연속 스트림을 저장하는 링버퍼. 시퀀스 샘플링은 인덱스 배열로 일괄 수행."""

    def __init__(self, capacity, num_envs, obs_shape, obs_dtype, act_dim, seed=0):
        self.cap, self.E = max(capacity // num_envs, 1), num_envs
        self.obs = np.zeros((self.cap, num_envs, *obs_shape), obs_dtype)
        self.prev_action = np.zeros((self.cap, num_envs, act_dim), np.float32)
        self.reward = np.zeros((self.cap, num_envs), np.float32)
        self.cont = np.zeros((self.cap, num_envs), np.float32)
        self.is_first = np.zeros((self.cap, num_envs), bool)
        self.ptr = self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, prev_action, reward, cont, is_first):
        i = self.ptr
        self.obs[i], self.prev_action[i], self.reward[i] = obs, prev_action, reward
        self.cont[i], self.is_first[i] = cont, is_first
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch, seq_len, device):
        oldest = (self.ptr - self.size) % self.cap
        off = self.rng.integers(0, self.size - seq_len + 1, batch)
        t = (oldest + off[:, None] + np.arange(seq_len)) % self.cap          # (B, T)
        e = self.rng.integers(0, self.E, batch)[:, None]                      # (B, 1)
        out = {k: torch.from_numpy(getattr(self, k)[t, e]).to(device, non_blocking=True)
               for k in ("obs", "prev_action", "reward", "cont", "is_first")}
        # ctx: 그 위치가 속한 에피소드의 시작이 청크 안에 있는지 (청크 앞쪽의 잘린 에피소드는 False)
        out["ctx"] = out["is_first"].cumsum(1) > 0
        # 시퀀스 첫 스텝은 메모리 W가 0에서 시작하므로 에피소드 시작과 동일하게 취급
        out["is_first"][:, 0] = True
        out["prev_action"][:, 0] = 0.0
        return out
