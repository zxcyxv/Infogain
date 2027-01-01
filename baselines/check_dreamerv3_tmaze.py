"""dreamerv3_tmaze.py 어댑터 검증 (CPU, GPU를 쓰지 않는다):

    /workspace/venvs/dreamerv3/bin/python /workspace/Infogain/baselines/check_dreamerv3_tmaze.py

대조하는 것 (전부 어댑터 자체를 거친다. 우리 torch 어댑터 TMazeVecEnv는 쓰지 않는다):
  1. 출처: 불러온 공식 파일·클래스, 생성 인자 (corridor_length=L, penalty=-1/L, distract_reward=0), DreamerV3 클론이 깨끗한가
  2. space: obs/act 키·dtype·shape, 저장소 wrapper (UnifyDtypes, CheckSpaces)를 통과하는가
  3. 투명성·플래그: 같은 시드로 공식 클래스를 직접 굴린 것과 관측·보상·done이 스텝마다 같은가.
     is_first는 리셋 관측에서만, is_last = is_terminal = 공식 done, 리셋 관측의 보상 0, done 다음에는 reset 없이도 리셋
  4. 난수: env의 목표열 = np.random.seed(s) 뒤 공식 env가 뽑는 열, (seed, index)마다 다르고 같으면 같다, 전역 상태 보존
  5. 정해 둔 정책의 수익과 에피소드 길이: DreamerV3의 embodied.Driver + make_env (학습 루프가 쓰는 그대로)로 굴리고,
     embodied/run/train.py 의 logfn 과 같은 식 (is_first에서 0으로, 보상 합·스텝 수)으로 score / length 를 낸다.
     최적 1.0, 오른쪽으로 간 뒤 팔 찍기 약 0.5 (1024 에피소드), 제자리 -1.0, 환경 행동 수 L+1 (Passive) / L+3 (Active)
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"                              # embodied 가 jax 를 import 한다. GPU 를 건드리지 않게 한다
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import contextlib  # noqa: E402
import io  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dreamerv3_tmaze as adapter  # noqa: E402

import elements  # noqa: E402
import embodied  # noqa: E402
import ruamel.yaml as yaml  # noqa: E402

RIGHT, UP, LEFT, DOWN = 0, 1, 2, 3
CASES = [("passive", 10), ("passive", 250), ("active", 10), ("active", 250)]
dv3main = adapter.install()


def make_config(task, seed=0):
    """dreamerv3/main.py 의 main()과 같은 방법으로 기본 설정을 읽는다."""
    text = elements.Path(os.path.join(adapter.DREAMERV3_DIR, "dreamerv3", "configs.yaml")).read()
    defaults = yaml.YAML(typ="safe").load(text)["defaults"]
    return elements.Config(defaults).update(task=task, seed=seed)


def act(a, reset=False):
    return {"action": np.int32(a), "reset": np.bool_(reset)}


def same_state(a, b):
    """np.random.get_state() 두 개가 같은가."""
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def official_env(name, L):
    """어댑터를 거치지 않고 공식 클래스를 직접 만든다 (대조용). 생성자가 지도 배열을 print하므로 막는다."""
    with contextlib.redirect_stdout(io.StringIO()):
        return getattr(adapter.loader().load_official(), name)(corridor_length=L, penalty=-1.0 / L, distract_reward=0.0)


def check_source():
    loader = adapter.loader()
    official = loader.load_official()
    root = loader.official_dir()
    assert os.path.samefile(official.__file__, os.path.join(root, "envs", "tmaze.py"))
    git = lambda d, *a: subprocess.run(["git", "-C", d, *a], capture_output=True, text=True, check=True).stdout.strip()
    assert git(root, "rev-parse", "HEAD") == loader.OFFICIAL_COMMIT
    assert git(root, "status", "--porcelain", "--", "envs", "configs") == ""
    dv3_commit, dv3_dirty = git(adapter.DREAMERV3_DIR, "rev-parse", "HEAD"), git(adapter.DREAMERV3_DIR, "status", "--porcelain")
    assert dv3_dirty == "", dv3_dirty                             # DreamerV3 클론을 고치지 않았다
    assert "gym" not in sys.modules                               # gym→gymnasium shim은 불러오는 동안만
    for variant, L in CASES + [("passive", 500), ("active", 500)]:
        name, extra = loader.VARIANTS[f"tmaze_{variant}"]
        env = adapter.TMaze(f"{variant}_{L}", seed=0)
        e = env.env
        assert type(e) is getattr(official, name) and name == {"passive": "TMazeClassicPassive", "active": "TMazeClassicActive"}[variant]
        assert (e.corridor_length, e.penalty, e.distract_reward, e.goal_reward) == (L, -1.0 / L, 0.0, 1.0)
        assert e.episode_length == L + extra == L + {"passive": 1, "active": 3}[variant]
        assert e.oracle_length == {"passive": 0, "active": 1}[variant]
        assert e.ambiguous_position and not e.expose_goal and not e.add_timestep
    print(f"[source] official T-Maze {root} @ {loader.OFFICIAL_COMMIT[:12]} (sha256 ok), "
          f"dreamerv3 {adapter.DREAMERV3_DIR} @ {dv3_commit[:12]} (git status clean)")


def check_spaces():
    for variant, L in CASES:
        raw = adapter.TMaze(f"{variant}_{L}", seed=0)
        env = dv3main.make_env(make_config(f"tmaze_{variant}_{L}"), 0)        # wrap_env: UnifyDtypes → CheckSpaces
        assert type(env) is embodied.wrappers.CheckSpaces and type(env.env) is embodied.wrappers.UnifyDtypes
        assert type(env.env.env) is adapter.TMaze
        for e in (raw, env):
            obs, acts = e.obs_space, e.act_space
            assert set(obs) == {"vector", "reward", "is_first", "is_last", "is_terminal"}
            assert (obs["vector"].dtype, obs["vector"].shape) == (np.float32, (2,)) and not obs["vector"].discrete
            assert (obs["vector"].low == -1).all() and (obs["vector"].high == 1).all()
            assert (obs["reward"].dtype, obs["reward"].shape) == (np.float32, ())
            assert all(obs[k].dtype == bool and obs[k].shape == () for k in ("is_first", "is_last", "is_terminal"))
            assert set(acts) == {"action", "reset"} and acts["reset"].dtype == bool
            assert (acts["action"].dtype, acts["action"].shape) == (np.int32, ()) and acts["action"].discrete
            assert acts["action"].classes == 4
        out = env.step(act(0, reset=True))                        # CheckSpaces 가 값마다 space를 확인한다
        assert {k: (np.asarray(v).dtype, np.asarray(v).shape) for k, v in out.items()} == {
            k: (s.dtype, s.shape) for k, s in env.obs_space.items()}
    space = adapter.TMaze("passive_10").obs_space["vector"]
    print(f"[spaces] obs vector {space}, action {adapter.TMaze('passive_10').act_space['action']} (4 classes), "
          f"wrappers UnifyDtypes+CheckSpaces ok")


def check_transparent():
    """어댑터 == 같은 시드로 직접 굴린 공식 클래스 (관측·보상·done), 그리고 플래그."""
    rows = []
    for variant, L in CASES:
        name, _, T = adapter.parse_task(f"{variant}_{L}")
        seed = adapter.env_seed(3, 5)
        env = adapter.TMaze(f"{variant}_{L}", seed=seed)
        ref = official_env(name, L)
        rng = np.random.default_rng(L)
        outer = np.random.get_state()
        ref_state = np.random.RandomState(seed).get_state()       # = np.random.seed(seed)
        for episode in range(6):
            np.random.set_state(ref_state)
            ref_obs = ref.reset()
            ref_state = np.random.get_state()
            np.random.set_state(outer)
            # 에피소드 경계: 첫 에피소드와 짝수 번째는 reset=True (Driver가 하는 방식), 홀수 번째는 reset 없이 (자동 리셋)
            out = env.step(act(rng.integers(4), reset=(episode % 2 == 0)))
            assert out["is_first"] and not out["is_last"] and not out["is_terminal"] and out["reward"] == 0.0
            assert out["vector"].dtype == np.float32 and np.array_equal(out["vector"], ref_obs)
            assert env.env.goal_y == ref.goal_y and env.env.time_step == 0
            if variant == "passive":                              # 리셋 관측에 목표가 보인다
                assert np.array_equal(out["vector"], [0, ref.goal_y])
            else:
                assert not out["vector"].any()
            for t in range(1, T + 1):
                a = int(rng.integers(4))
                if episode >= 4:                                  # 두 에피소드는 최적 행동열 (J·G 관측과 보상 1까지 대조)
                    a = (LEFT if variant == "active" and t == 1 else (UP if ref.goal_y > 0 else DOWN) if t == T else RIGHT)
                ref_obs, ref_rew, ref_done, _ = ref.step(a)
                out = env.step(act(a))
                assert np.array_equal(out["vector"], ref_obs) and out["reward"] == np.float32(ref_rew)
                assert out["reward"].dtype == np.float32 and not out["is_first"]
                assert out["is_last"] == out["is_terminal"] == ref_done == (t == T)
            if episode >= 4:
                assert out["reward"] == 1.0 and np.array_equal(out["vector"], [1, ref.goal_y])
        assert same_state(outer, np.random.get_state())          # 어댑터는 전역 난수 상태를 그대로 돌려놓는다
        rows.append(f"{variant} L={L}: T={T}")
    print("[transparent] adapter == official class stepped directly (obs, reward, done), 6 episodes each: " + "; ".join(rows))
    print("[flags] reset obs: is_first=1 is_last=0 is_terminal=0 reward=0 | steps 1..T-1: all 0 | step T: is_last=1 "
          "is_terminal=1 | after done: auto-reset with or without reset=True")


def check_seeding():
    def goals(seed, index, n=64, task="active_10"):
        env = adapter.TMaze(task, seed=adapter.env_seed(seed, index))
        out = []
        for _ in range(n):
            env.step(act(0, reset=True))
            out.append(int(env.env.goal_y))
        return out

    before = np.random.get_state()
    a = goals(0, 0)
    assert same_state(before, np.random.get_state())
    assert a == goals(0, 0) and a != goals(0, 1) and a != goals(1, 0) and set(a) == {-1, 1}
    assert a == goals(0, 0, task="passive_250")                  # 목표열은 (seed, index)만의 함수
    np.random.seed(adapter.env_seed(0, 0))                        # 공식 방식: 전역 시드를 걸고 공식 env를 그대로 reset
    ref = official_env("TMazeClassicActive", 10)
    assert a == [(ref.reset(), int(ref.goal_y))[1] for _ in range(64)]
    allg = np.array([goals(0, i, n=256) for i in range(16)])      # 학습 기본값: env 16개
    corr = np.corrcoef(allg)[np.triu_indices(16, 1)]
    print(f"[seeding] goal sequence = f(seed, env index) = official env after np.random.seed(s); global np.random state "
          f"preserved; 16 envs x 256 resets: P(goal=+1)={np.mean(allg == 1):.3f}, max |corr| between envs={np.abs(corr).max():.3f}")
    assert abs(np.mean(allg == 1) - 0.5) < 0.03 and np.abs(corr).max() < 0.3


def scripted(kind, variant, T, rng):
    """embodied 정책 (carry, obs) → (carry, acts, outs). carry = (에피소드 안 행동 번호, 지금까지 본 목표)."""

    def policy(carry, obs):
        t, goal = carry
        first, vec = obs["is_first"], obs["vector"]
        t = np.where(first, 0, t + 1)
        goal = np.where(first, 0, goal)
        goal = np.where((vec[:, 0] == 0) & (vec[:, 1] != 0), vec[:, 1], goal)
        n = len(t)
        if kind == "stay":                                        # 출발점에서 벽만 민다
            a = np.full(n, UP)
        else:
            arm = np.where(goal > 0, UP, DOWN) if kind == "optimal" else rng.choice([UP, DOWN], n)
            a = np.where(t == T - 1, arm, RIGHT)
            if kind == "optimal" and variant == "active":
                a = np.where(t == 0, LEFT, a)
        return (t, goal), {"action": a.astype(np.int32)}, {}

    return policy


def rollout(kind, variant, L, envs, episodes, seed):
    """embodied.Driver (학습 루프와 같은 직렬 드라이버)로 굴린다. score / length 는 train.py 의 logfn 과 같은 식."""
    _, _, T = adapter.parse_task(f"{variant}_{L}")
    config = make_config(f"tmaze_{variant}_{L}", seed)
    driver = embodied.Driver([lambda i=i: dv3main.make_env(config, i) for i in range(envs)], parallel=False)
    score, length, steps = np.zeros(envs), np.zeros(envs, int), np.zeros(envs, int)
    done, flags = [], {"first": 0, "last": 0, "terminal": 0, "transitions": 0}

    def logfn(tran, worker):
        if tran["is_first"]:
            score[worker], length[worker], steps[worker] = 0, 0, 0
            assert tran["reward"] == 0 and not tran["is_last"]
        score[worker] += tran["reward"]
        length[worker] += 1
        steps[worker] += not tran["is_first"]                     # 환경 행동이 실제로 실행된 스텝
        assert tran["is_last"] == tran["is_terminal"]
        assert tran["vector"].dtype == np.float32 and tran["reward"].dtype == np.float32 and tran["action"].dtype == np.int32
        for k in ("first", "last", "terminal"):
            flags[k] += bool(tran[f"is_{k}"])
        flags["transitions"] += 1
        if tran["is_last"]:
            done.append((score[worker], length[worker], steps[worker]))

    driver.on_step(logfn)
    driver.reset(lambda n: (np.zeros(n, int), np.zeros(n)))
    driver(scripted(kind, variant, T, np.random.default_rng(1000 + seed)), episodes=envs * episodes)
    driver.close()
    done = np.array(done)
    assert len(done) == envs * episodes and flags["first"] == flags["last"] == flags["terminal"] == len(done)
    assert flags["transitions"] == len(done) * (T + 1)
    return done[:, 0], done[:, 1].astype(int), done[:, 2].astype(int)


def check_scripted():
    print("[scripted policies through embodied.Driver + dreamerv3 make_env/wrap_env; score/length as in embodied/run/train.py logfn]")
    print(f"{'task':<18}{'optimal':>9}{'guess(mean, n)':>18}{'stay':>8}{'env steps/ep':>14}{'episode/length':>16}")
    for variant, L in CASES:
        T = L + (1 if variant == "passive" else 3)
        opt, length, steps = rollout("optimal", variant, L, 8, 3, seed=0)
        guess, length2, steps2 = rollout("guess", variant, L, 64, 16, seed=L + (variant == "active"))
        stay, length3, steps3 = rollout("stay", variant, L, 8, 2, seed=1)
        assert np.allclose(opt, 1.0, atol=1e-6)
        assert len(guess) >= 512 and set(np.unique(guess)) == {0.0, 1.0} and abs(guess.mean() - 0.5) < 0.05
        assert np.allclose(stay, -1.0, atol=1e-5)
        for s, l in ((steps, length), (steps2, length2), (steps3, length3)):
            assert (s == T).all() and (l == T + 1).all()
        print(f"{'tmaze_' + variant + '_' + str(L):<18}{opt.mean():>9.4f}{guess.mean():>11.4f} n={len(guess):<4}"
              f"{stay.mean():>8.4f}{T:>9} (L+{T - L}){T + 1:>16}")


if __name__ == "__main__":
    check_source()
    check_spaces()
    check_transparent()
    check_seeding()
    check_scripted()
    print("ok")
