"""CueChainVecEnv가 pymdp 원본 CueChainingEnv와 같은 과제인지 대조한다.

기준 파일 tests/data/pymdp_cue_chaining_ref.npz는 pymdp (infer-actively/pymdp, 커밋 73b61eb)를 격리된 환경에 설치해
원본 환경에서 직접 뽑은 것이다: A·B·D 텐서 전체와, 원본 reset()/step()으로 굴린 롤아웃 24개 (숨은 상태 8가지 × [특수 칸 순회 1 + 무작위 2]).
"""
import numpy as np

from memdreamer.config import Config
from memdreamer.cue_chain import COLS, CUE1, CUE2, OFFSETS, REWARD, SIZES, START, CueChainVecEnv

REF = np.load("tests/data/pymdp_cue_chaining_ref.npz")


def make(E, **kw):
    env = CueChainVecEnv(Config(env="cuechain", num_envs=E, **kw))
    env.reset()
    return env


def test_layout():
    assert tuple(REF["start"]) == START and tuple(REF["cue1"]) == CUE1
    assert tuple(map(tuple, REF["cue2"])) == CUE2 and tuple(map(tuple, REF["reward"])) == REWARD
    assert list(REF["actions"]) == ["UP", "DOWN", "LEFT", "RIGHT", "STAY"]
    assert tuple(REF[f"A{m}"].shape[0] for m in range(4)) == SIZES


def test_matches_pymdp_tensors():
    """숨은 상태 280개 × 행동 5개 전부: 다음 위치와 관측 4개가 원본의 B·A 텐서가 주는 것과 같다."""
    A, B = [REF[f"A{m}"] for m in range(4)], REF["B0"]
    assert all(set(np.unique(x)) <= {0.0, 1.0} for x in A + [B])            # 원본은 전부 결정론적
    assert np.array_equal(REF["B1"][..., 0], np.eye(4)) and np.array_equal(REF["B2"][..., 0], np.eye(2))   # 단서·보상 상태는 불변
    loc, cue2, cond = (g.ravel() for g in np.meshgrid(np.arange(35), np.arange(4), np.arange(2), indexing="ij"))
    for a in range(5):
        env = make(len(loc), chain_terminal=False, chain_steps=10 ** 6)
        env.loc, env.cue2, env.cond = loc.copy(), cue2.copy(), cond.copy()
        obs, *_ = env.step(np.eye(5, dtype=np.float32)[np.full(len(loc), a)])
        nxt = B[:, loc, a].argmax(0)
        want = [nxt, A[1][:, nxt, cue2].argmax(0), A[2][:, nxt, cue2, cond].argmax(0), A[3][:, nxt, cond].argmax(0)]
        assert np.array_equal(env.loc, nxt) and np.array_equal(A[0][:, nxt].argmax(0), nxt)
        for got, w in zip(env.obs_index(), want):
            assert np.array_equal(got, w)
        onehot = np.zeros_like(obs)                                          # 관측 벡터 = 범주 4개의 one-hot을 이어 붙인 것
        onehot[np.arange(len(loc))[:, None], np.stack(want, 1) + OFFSETS] = 1
        assert np.array_equal(obs, onehot)


def test_initial_state():
    """D: 위치는 시작 칸으로 확정, 나머지 두 상태는 균등."""
    assert REF["D0"].argmax() == START[0] * COLS + START[1] and REF["D0"].max() == 1.0
    assert np.allclose(REF["D1"], 0.25) and np.allclose(REF["D2"], 0.5)
    env = make(40000)
    assert (env.loc == REF["D0"].argmax()).all()
    joint = np.bincount(env.cue2 * 2 + env.cond, minlength=8) / env.num_envs
    assert np.abs(joint - 1 / 8).max() < 0.01


def test_matches_pymdp_rollouts():
    """원본 reset()/step()으로 굴린 롤아웃과 관측열이 같다 (초기 관측 포함)."""
    state, acts, want = REF["roll_state"], REF["roll_act"], REF["roll_obs"]  # (N,2), (N,T), (N,T+1,4)
    env = make(len(state), chain_terminal=False, chain_steps=10 ** 6)
    env.cue2, env.cond = state[:, 0].copy(), state[:, 1].copy()
    assert np.array_equal(np.stack(env.obs_index(), 1), want[:, 0])
    for t in range(acts.shape[1]):
        env.step(np.eye(5, dtype=np.float32)[acts[:, t]])
        assert np.array_equal(np.stack(env.obs_index(), 1), want[:, t + 1]), t
    # 기준 롤아웃이 과제의 모든 관측을 실제로 포함한다: 단서1의 답 4가지, 단서2의 답 2가지, Cheese와 Shock
    assert set(np.unique(want[..., 1])) == set(range(5)) and set(np.unique(want[..., 2])) == set(range(3))
    assert set(np.unique(want[..., 3])) == set(range(3))


def test_reward_and_termination():
    """덧붙인 부분: Cheese +1 / Shock -chain_shock, 보상 칸에 처음 들어가면 종료, 시간 제한, 다음 step에 리셋."""
    env = make(3, chain_steps=4)
    env.cue2[:], env.cond[:] = 0, [0, 1, 0]
    env.loc[:] = [1 * COLS + 4, 1 * COLS + 4, 0]                             # 둘은 TOP 보상 칸 왼쪽, 하나는 시작 칸
    right, stay = np.eye(5, dtype=np.float32)[[3, 3, 4]], np.eye(5, dtype=np.float32)[[4, 4, 4]]
    obs, rew, term, trunc = env.step(right)
    assert rew.tolist() == [1.0, -2.0, 0.0] and term.tolist() == [True, True, False] and not trunc.any()
    assert obs[0, OFFSETS[3] + 1] == 1 and obs[1, OFFSETS[3] + 2] == 1       # 마지막 관측에 Cheese / Shock이 보인다
    obs, rew, term, trunc = env.step(stay)                                   # 끝난 env는 이번 step에 리셋만
    assert rew.tolist() == [0.0, 0.0, 0.0] and (env.loc[:2] == 0).all() and (env.t[:2] == 0).all()
    assert obs[0, 0] == 1 and obs[0, OFFSETS[3]] == 1
    env.step(stay); _, _, term, trunc = env.step(stay)
    assert trunc.tolist() == [False, False, True] and not term.any()         # 세 번째만 4스텝을 채웠다
    st = env.pop_stats()
    assert st["success"] == [1.0, 0.0, 0.0] and st["shock"] == [0.0, 1.0, 0.0]


if __name__ == "__main__":
    for f in (test_layout, test_matches_pymdp_tensors, test_initial_state, test_matches_pymdp_rollouts,
              test_reward_and_termination):
        f()
    print("ok")
