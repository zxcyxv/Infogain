"""부분 관측 미로 (벡터화 numpy, env 축 루프 없음).

- 격자 (2n+1)x(2n+1). binary-tree 알고리즘으로 완전 미로(모든 칸 연결)를 한 번에 생성하고, loops 확률로 벽을 더 뚫는다.
- 빈 칸에는 무작위 색(랜드마크), 목표 칸 하나. 관측은 에이전트 주변 3x3의 타입 one-hot (벽 / 색 / 목표).
- 행동 4개(북·남·서·동). 목표 도달 시 보상 1 + 종료, max_steps에서 truncate. 그 외 보상 0 (희소).
  step_cost=c>0이면 보상을 로그선호도(nat)로 준다: 목표 0, 그 외 스텝 -c. 정보이득(nat)과 계수 없이 더할 수 있다.
- fixed=True면 미로·목표가 모든 에피소드에서 같고(시작 위치만 무작위), False면 에피소드마다 새로 생성.
- 종료 다음 step에서 리셋 관측을 돌려준다 (gymnasium NEXT_STEP autoreset과 동일 → VecEnv와 인터페이스 호환).
"""
import numpy as np

OY = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1])
OX = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1])
DY, DX = np.array([-1, 1, 0, 0]), np.array([0, 0, -1, 1])


def gen_mazes(E, n, colors, loops, rng):
    """E개 미로를 한꺼번에 생성. 반환: grid (E,S,S) 타입 0=벽, 1..colors=색, colors+1=목표 ; 목표 좌표 (E,2)."""
    S = 2 * n + 1
    wall = np.ones((E, S, S), bool)
    wall[:, 1::2, 1::2] = False                                  # 셀
    north = rng.random((E, n, n)) < 0.5                          # 각 셀이 북쪽/동쪽 중 한쪽 벽을 뚫는다
    north[:, 0, :] = False                                       # 맨 윗줄은 동쪽만
    north[:, 1:, -1] = True                                      # 맨 오른쪽 열은 북쪽만
    wall[:, 2:-1:2, 1::2] &= ~north[:, 1:, :]
    wall[:, 1::2, 2:-1:2] &= north[:, :, :-1]
    ii, jj = np.mgrid[0:S, 0:S]
    between = ((ii + jj) % 2 == 1) & (ii > 0) & (ii < S - 1) & (jj > 0) & (jj < S - 1)   # 셀 사이 벽 위치
    wall &= ~((rng.random((E, S, S)) < loops) & between)
    grid = np.where(wall, 0, rng.integers(1, colors + 1, (E, S, S)))
    g = rng.integers(0, n * n, E)
    goal = np.stack([2 * (g // n) + 1, 2 * (g % n) + 1], 1)
    grid[np.arange(E), goal[:, 0], goal[:, 1]] = colors + 1
    return grid, goal


class MazeVecEnv:
    discrete, act_dim, obs_dtype = True, 4, np.float32

    def __init__(self, cfg):
        self.num_envs = E = cfg.num_envs
        self.n, self.colors, self.loops = (cfg.maze_size - 1) // 2, cfg.maze_colors, cfg.maze_loops
        self.max_steps, self.fixed, self.step_cost = cfg.maze_steps, cfg.maze_fixed, cfg.maze_step_cost
        self.S = 2 * self.n + 1
        self.obs_shape = (9 * (self.colors + 2),)
        self.rng = np.random.default_rng(cfg.seed)
        self.eye = np.eye(self.colors + 2, dtype=np.float32)
        self.ar = np.arange(E)
        if self.fixed:                                            # 시드와 무관하게 같은 미로 (조건 간 공정 비교)
            self.fixed_grid, _ = gen_mazes(1, self.n, self.colors, self.loops, np.random.default_rng(cfg.maze_seed))
        self.grid = np.zeros((E, self.S, self.S), np.int64)
        self.visited = np.zeros((E, self.S, self.S), bool)
        self.y, self.x, self.t = np.zeros(E, np.int64), np.zeros(E, np.int64), np.zeros(E, np.int64)
        self.prev_done = np.zeros(E, bool)
        self.stats = {"coverage": [], "success": []}              # 끝난 에피소드: 방문 칸 비율, 목표 도달 여부

    def _reset(self, idx):
        m = len(idx)
        if self.fixed:
            self.grid[idx] = self.fixed_grid
        else:
            self.grid[idx], _ = gen_mazes(m, self.n, self.colors, self.loops, self.rng)
        free = (self.grid[idx] > 0) & (self.grid[idx] <= self.colors)          # 목표가 아닌 빈 칸에서 시작
        p = free.reshape(m, -1) / free.reshape(m, -1).sum(1, keepdims=True)
        start = (self.rng.random((m, 1)) < p.cumsum(1)).argmax(1)              # 행별 범주 샘플링
        self.y[idx], self.x[idx], self.t[idx] = start // self.S, start % self.S, 0
        self.visited[idx] = False
        self.visited[idx, self.y[idx], self.x[idx]] = True

    def _obs(self):
        types = self.grid[self.ar[:, None], self.y[:, None] + OY, self.x[:, None] + OX]   # (E,9)
        return self.eye[types].reshape(self.num_envs, -1)

    def reset(self):
        self._reset(self.ar)
        self.prev_done[:] = False
        return self._obs()

    def random_action(self):
        return self.eye[:4, :4][self.rng.integers(0, 4, self.num_envs)]

    def step(self, action):
        a = action.argmax(-1)
        live = ~self.prev_done                                    # 직전에 끝난 env는 이번 step에 리셋만 한다
        ny, nx = self.y + DY[a], self.x + DX[a]
        move = live & (self.grid[self.ar, ny, nx] != 0)
        self.y, self.x = np.where(move, ny, self.y), np.where(move, nx, self.x)
        self.t += live
        self.visited[self.ar, self.y, self.x] = True
        term = live & (self.grid[self.ar, self.y, self.x] == self.colors + 1)
        trunc = live & ~term & (self.t >= self.max_steps)
        done = term | trunc
        if done.any():
            self.stats["coverage"] += (self.visited[done].sum((1, 2)) / (self.grid[done] > 0).sum((1, 2))).tolist()
            self.stats["success"] += term[done].astype(float).tolist()
        if self.prev_done.any():
            self._reset(np.flatnonzero(self.prev_done))
        self.prev_done = done
        rew = -self.step_cost * (live & ~term) if self.step_cost > 0 else term
        return self._obs(), rew.astype(np.float32), term, trunc

    def pop_stats(self):
        out, self.stats = self.stats, {k: [] for k in self.stats}
        return out

    def close(self):
        pass
