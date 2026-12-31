"""pymdp 공식 환경 CueChainingEnv (pymdp/envs/cue_chaining.py, examples/envs/cue_chaining_demo.ipynb)를 옮긴 벡터 환경.

능동추론 문헌의 "단서 연쇄(epistemic chaining)" 과제. 5x7 격자, 에피소드마다 숨은 상태 두 개가 새로 뽑힌다:
어느 2차 단서 칸이 유효한가 (4곳 중), 보상이 어느 칸인가 (2곳 중).
  1. 단서1 칸 (2,0)에 가면 2차 단서 후보 4곳 중 어디가 유효한지 보인다
  2. 유효한 2차 단서 칸에 가면 보상이 위/아래 중 어디인지 보인다
  3. 보상 칸 두 곳 중 맞는 곳은 Cheese, 틀린 곳은 Shock
관측은 pymdp와 같은 범주 4개의 one-hot을 이어 붙인 것: 위치 35 + 단서1 5 + 단서2 3 + 보상 3 = 46.
행동 5개: UP, DOWN, LEFT, RIGHT, STAY (격자 밖으로는 못 나간다). 전이·관측은 전부 결정론적이다.
원본과 같은지는 tests/test_cue_chain.py가 pymdp에서 뽑은 A·B·D 텐서와 실제 롤아웃으로 대조한다.

pymdp 환경에는 보상도 종료도 없다 (능동추론 에이전트는 선호 C로 행동을 고른다). 강화학습 비교용으로 다음만 덧붙인다:
  보상 : 데모의 선호 C[reward] = (0, +3, -6)을 1/3로 줄여 Cheese +1, Shock -chain_shock (기본 2)
  종료 : 보상 칸에 처음 들어간 순간 (chain_terminal). 능동추론 T-미로에서 팔이 흡수 상태인 것과 같은 이유다:
         끝나지 않으면 "아무 쪽이나 가 보고 Shock이면 옆 칸으로"가 단서 없이도 통한다
  제한 : chain_steps 스텝. 단서를 차례로 따라가는 최단 경로는 숨은 상태에 따라 8~12스텝이다
         (데모는 L4·BOTTOM 한 경우만 T=10으로 굴린다. 그 경우의 최단 경로가 10스텝)
"""
import numpy as np

ROWS, COLS = 5, 7
START, CUE1 = (0, 0), (2, 0)
CUE2 = ((0, 2), (1, 3), (3, 3), (4, 2))                           # L1..L4
REWARD = ((1, 5), (3, 5))                                         # TOP, BOTTOM
DR, DC = np.array([-1, 1, 0, 0, 0]), np.array([0, 0, -1, 1, 0])   # UP, DOWN, LEFT, RIGHT, STAY
SIZES = (ROWS * COLS, 1 + len(CUE2), 1 + len(REWARD), 3)          # 관측 범주별 크기
OFFSETS = np.cumsum((0,) + SIZES[:-1])
flat = lambda rc: np.array(rc).reshape(-1, 2) @ np.array([COLS, 1])


class CueChainVecEnv:
    discrete, act_dim, obs_dtype = True, 5, np.float32
    obs_shape = (sum(SIZES),)

    def __init__(self, cfg):
        self.num_envs = E = cfg.num_envs
        self.max_steps, self.shock, self.terminal = cfg.chain_steps, cfg.chain_shock, cfg.chain_terminal
        self.rng = np.random.default_rng(cfg.seed)
        self.ar, self.eye = np.arange(E), np.eye(self.act_dim, dtype=np.float32)
        self.start, self.cue1_loc, self.cue2_loc, self.rew_loc = flat(START)[0], flat(CUE1)[0], flat(CUE2), flat(REWARD)
        self.loc, self.cue2, self.cond, self.t = (np.zeros(E, np.int64) for _ in range(4))
        self.saw1, self.saw2, self.prev_done = (np.zeros(E, bool) for _ in range(3))
        self.first = np.zeros(E, np.int64)                        # 보상 칸 첫 결과: 0 없음, 1 Cheese, 2 Shock
        self.stats = {k: [] for k in ("success", "shock", "cue1", "cue2")}

    def _reset(self, idx):
        m = len(idx)
        self.loc[idx], self.t[idx], self.first[idx] = self.start, 0, 0
        self.cue2[idx] = self.rng.integers(0, len(CUE2), m)       # D: 위치는 시작 칸, 나머지는 균등
        self.cond[idx] = self.rng.integers(0, len(REWARD), m)
        self.saw1[idx] = self.saw2[idx] = False

    def obs_index(self):
        """현재 숨은 상태의 관측 범주 인덱스 4개 (E,). pymdp의 A 텐서와 같은 규칙."""
        at_rew = self.loc[:, None] == self.rew_loc                # (E,2)
        cue1 = np.where(self.loc == self.cue1_loc, 1 + self.cue2, 0)
        cue2 = np.where(self.loc == self.cue2_loc[self.cue2], 1 + self.cond, 0)
        rew = np.where(at_rew.any(1), np.where(at_rew.argmax(1) == self.cond, 1, 2), 0)
        return self.loc, cue1, cue2, rew

    def _obs(self):
        out = np.zeros((self.num_envs, self.obs_shape[0]), np.float32)
        out[self.ar[:, None], np.stack(self.obs_index(), 1) + OFFSETS] = 1.0
        return out

    def reset(self):
        self._reset(self.ar)
        self.prev_done[:] = False
        return self._obs()

    def random_action(self):
        return self.eye[self.rng.integers(0, self.act_dim, self.num_envs)]

    def step(self, action):
        a = action.argmax(-1)
        live = ~self.prev_done                                    # 직전에 끝난 env는 이번 step에 리셋만 한다
        r, c = self.loc // COLS + DR[a], self.loc % COLS + DC[a]
        self.loc = np.where(live, r.clip(0, ROWS - 1) * COLS + c.clip(0, COLS - 1), self.loc)
        self.t += live
        _, cue1, cue2, rew = self.obs_index()
        self.saw1 |= live & (cue1 > 0)
        self.saw2 |= live & (cue2 > 0)
        self.first = np.where(live & (self.first == 0), rew, self.first)
        reward = live * ((rew == 1) * 1.0 - (rew == 2) * self.shock)
        term = live & (rew > 0) & self.terminal
        trunc = live & ~term & (self.t >= self.max_steps)
        done = term | trunc
        if done.any():
            for k, v in (("success", self.first == 1), ("shock", self.first == 2), ("cue1", self.saw1), ("cue2", self.saw2)):
                self.stats[k] += v[done].astype(float).tolist()
        obs = self._obs()                                         # 끝난 env는 마지막 관측을 돌려주고 다음 step에 리셋
        if self.prev_done.any():
            self._reset(np.flatnonzero(self.prev_done))
            obs = self._obs()
        self.prev_done = done
        return obs, reward.astype(np.float32), term, trunc

    def pop_stats(self):
        out, self.stats = self.stats, {k: [] for k in self.stats}
        return out

    def close(self):
        pass
