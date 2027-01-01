"""공식 DreamerV3 (danijar/dreamerv3, JAX)를 공식 T-Maze (Ni et al., NeurIPS 2023) 위에서 돌리는 어댑터 + 실행기.

DreamerV3 쪽 코드는 고치지 않는다 (클론 /workspace/third_party/dreamerv3, 커밋 e01491fad6434b2245a3b8ca201dd7faedcc458c,
git status 깨끗한 그대로. 패치 파일 없음). 이 파일이 하는 일:
  1. TMaze: 공식 T-Maze 클래스를 DreamerV3의 `embodied.Env` 인터페이스로 감싼다. 환경은 다시 구현하지 않는다.
     공식 파일을 불러오는 코드는 memdreamer/tmaze.py 의 load_official() (sha256 확인 + 불러오는 동안만 gym→gymnasium)을
     파일 경로로 불러와 그대로 쓴다 (memdreamer 패키지를 import하지 않으므로 torch가 필요 없다).
     생성 인자도 우리 어댑터와 같다: cls(corridor_length=L, penalty=-1/L, distract_reward=0).
  2. main(): dreamerv3/main.py 의 make_env 에 suite 이름 `tmaze` 하나를 런타임에 더한 뒤 (다른 suite는 원래 함수로 넘긴다)
     dreamerv3/main.py 의 main()을 그대로 부른다. 설정·모델·학습 루프·로깅은 전부 저장소 것이다.
     (저장소와 다른 점은 아래 "XLA 플래그" 하나뿐이다.)

과제 이름: --task tmaze_<passive|active>_<L>   예) tmaze_passive_250, tmaze_active_500

embodied 인터페이스 (embodied/envs/dummy.py, from_gym.py 와 같은 규약)
  obs   vector      float32 (2,)  공식 관측 그대로 (Box(-1, 1)). 2차원 이하이므로 DreamerV3가 MLP 인코더/디코더로 다룬다
        reward      float32 ()    리셋 관측에서는 0
        is_first    리셋 관측에서만 True
        is_last     공식 환경이 done=True를 돌려준 스텝 (Passive L+1번째, Active L+3번째 행동 뒤)
        is_terminal is_last와 같다. 공식 설정의 terminal_fn = finite_horizon_terminal(env, done, info) = done 이므로
                    마지막 스텝은 truncation이 아니라 terminal이다
  act   action      int32 (), 4가지: 0 오른쪽, 1 위, 2 왼쪽, 3 아래 (공식 번호 그대로)
        reset       bool. True이거나 직전 스텝이 done이었으면 행동을 무시하고 리셋 관측을 돌려준다
  DreamerV3의 스텝 수(logger step, --run.steps)는 리셋 관측까지 센다: 에피소드 하나가 Passive L+2, Active L+4 스텝이다
  (환경 행동 수는 L+1 / L+3). episode/length 도 이 값으로 기록된다. 우리 train.py 의 step (리셋 전용 step 포함)과 같은 셈법이다.

난수: 공식 환경은 reset()에서 goal_y를 전역 np.random.choice로 뽑는다. 환경마다 np.random.seed(s)와 같은 상태
  (RandomState(s))를 따로 들고 있다가 reset() 동안만 전역 상태와 바꿔 끼운다. 그래서 env i의 목표열은 (--seed, i)만의
  함수이고 (s = hash((seed, i)) % (2**32 - 1), dreamerv3/main.py 의 use_seed와 같은 식), 환경 수·다른 전역 난수 사용·
  드라이버가 프로세스를 나누는지와 무관하다. 전역 np.random 상태는 건드리지 않은 채로 돌려놓는다.

실행 (저장소 기본 설정 그대로. --jax.prealloc False 는 아래 "GPU 메모리" 참고):
  /workspace/venvs/dreamerv3/bin/python /workspace/Infogain/baselines/dreamerv3_tmaze.py \
      --task tmaze_passive_250 --seed 0 --logdir <LOGROOT>/tmaze_passive_250/seed0 --run.steps <N> --jax.prealloc False
  Passive 500 / Active 250 / Active 500 은 --task 와 --logdir 만 바꾼다. --run.steps 는 위에서 말한 DreamerV3 스텝 수.
  logdir 는 실행마다 새로 준다 (이미 체크포인트가 있는 logdir 를 주면 이어서 돌고 jsonl 뒤에 덧붙는다).
  기록: <logdir>/scores.jsonl 에 에피소드마다 한 줄 {"step": ..., "episode/score": ...},
        <logdir>/metrics.jsonl 에 에피소드마다 {"step", "episode/score", "episode/length"} 한 줄 + 학습 지표 줄.
        둘 다 run.log_every (기본 120초)마다, 그리고 끝날 때 쓴다.

GPU 메모리: 저장소 기본값 jax.prealloc=True 는 시작할 때 GPU 메모리의 75%를 잡는다
  (embodied/jax/internal.py 가 XLA_PYTHON_CLIENT_PREALLOCATE 를 설정값으로 덮어쓰므로 환경변수만으로는 못 끈다).
  GPU를 나눠 쓸 때는 --jax.prealloc False (알고리즘과 무관한 할당 방식) 를 주고, 상한이 필요하면
  XLA_PYTHON_CLIENT_MEM_FRACTION 을 함께 준다.

XLA 플래그 (저장소와 다른 점): 이 기계 (RTX 5090, jax/jaxlib 0.4.33)에서는 저장소 기본 플래그로 학습 함수를 컴파일하면
  "Unsupported conversion from bf16 to f16 / LLVM ERROR: Unsupported rounding mode for conversion" 로 프로세스가 죽는다
  (XLA의 Triton gemm 경로 + bfloat16). --xla_gpu_enable_triton_gemm=false 를 주면 돈다. 이 플래그는 저장소의
  embodied/jax/internal.py 에도 들어 있지만 platform == 'gpu' 일 때만 붙고 기본값 platform: cuda 에서는 붙지 않는다.
  internal.setup() 이 XLA_FLAGS 를 통째로 덮어쓰므로 환경변수로는 줄 수 없어서, 실행기가 setup() 직후에 이 플래그 하나를
  XLA_FLAGS 뒤에 덧붙인다 (클론 파일은 그대로). 덧붙일 플래그는 환경변수 DREAMERV3_EXTRA_XLA_FLAGS 로 바꾼다
  (빈 문자열이면 저장소 플래그 그대로). 실제로 쓴 XLA_FLAGS 는 시작할 때 한 줄로 찍는다.

설치 (/workspace/venvs/dreamerv3, Python 3.11; 설치된 버전 전체는 dreamerv3_venv_freeze.txt):
  uv venv --python 3.11 /workspace/venvs/dreamerv3
  uv pip install --python /workspace/venvs/dreamerv3/bin/python -r <저장소 requirements.txt 에서 ale_py, autorom 두 줄을 뺀 것>
  uv pip install --python /workspace/venvs/dreamerv3/bin/python nvidia-cuda-nvcc-cu12==12.9.86 gymnasium==1.4.0
  requirements.txt 와 다른 점: (1) nvidia-cuda-nvcc-cu12<=12.2 대신 12.9.86 — 12.1의 ptxas는 RTX 5090 (CC 12.0)을 몰라
  첫 GPU 연산에서 "ptxas too old" 로 죽는다. (2) Atari 전용인 ale_py, autorom[accept-rom-license] 는 넣지 않았다.
  (3) gymnasium 은 공식 T-Maze 파일의 `import gym` 을 받아 주는 shim 용이다 (matplotlib 도 그 파일이 import한다).

검증: check_dreamerv3_tmaze.py (어댑터, CPU), check_dreamerv3_gpu.py (JAX GPU 연산, 메모리 상한 아래).
"""
import contextlib
import importlib.util
import io
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INFOGAIN_DIR = os.path.dirname(HERE)
DREAMERV3_DIR = os.environ.get("DREAMERV3_DIR", os.path.join(os.path.dirname(INFOGAIN_DIR), "third_party", "dreamerv3"))
LOADER_PATH = os.path.join(INFOGAIN_DIR, "memdreamer", "tmaze.py")
if DREAMERV3_DIR not in sys.path:
    sys.path.insert(0, DREAMERV3_DIR)                            # embodied, dreamerv3 패키지 (클론 그대로)

import elements  # noqa: E402
import embodied  # noqa: E402

# 저장소의 XLA_FLAGS 뒤에 덧붙일 플래그 (맨 위 설명 참고)
EXTRA_XLA_FLAGS = os.environ.get("DREAMERV3_EXTRA_XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false")
_loader = None


def loader():
    """memdreamer/tmaze.py 를 파일 경로로 불러오고 공식 파일까지 불러 둔다 (load_official, VARIANTS, OFFICIAL_COMMIT 을
    그대로 쓴다). 불러오는 동안 .pyc 를 쓰지 않게 해서 memdreamer/ 와 Memory-RL 클론에 파일을 남기지 않는다."""
    global _loader
    if _loader is None:
        spec = importlib.util.spec_from_file_location("infogain_tmaze_loader", LOADER_PATH)
        module = importlib.util.module_from_spec(spec)
        saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:
            spec.loader.exec_module(module)
            module.load_official()
        finally:
            sys.dont_write_bytecode = saved
        _loader = module
    return _loader


def parse_task(task):
    """'passive_250' → (공식 클래스 이름, L, 에피소드 길이)."""
    variant, length = task.rsplit("_", 1)
    name, extra = loader().VARIANTS[f"tmaze_{variant}"]
    return name, int(length), int(length) + extra


class TMaze(embodied.Env):

    def __init__(self, task, seed=0):
        name, L, episode_length = parse_task(task)
        cls = getattr(loader().load_official(), name)
        with contextlib.redirect_stdout(io.StringIO()):         # 공식 생성자가 지도 배열을 print한다
            self._env = cls(corridor_length=L, penalty=-1.0 / L, distract_reward=0.0)
        assert self._env.episode_length == episode_length        # 공식 설정의 max_episode_steps
        assert self._env.action_space.n == 4 and self._env.observation_space.shape == (2,)
        self._rng_state = np.random.RandomState(seed).get_state()    # np.random.seed(seed) 직후의 전역 상태와 같다
        self._done = True

    @property
    def env(self):
        return self._env

    @property
    def obs_space(self):
        box = self._env.observation_space
        return {
            "vector": elements.Space(np.float32, box.shape, box.low, box.high),
            "reward": elements.Space(np.float32),
            "is_first": elements.Space(bool),
            "is_last": elements.Space(bool),
            "is_terminal": elements.Space(bool),
        }

    @property
    def act_space(self):
        return {
            "action": elements.Space(np.int32, (), 0, self._env.action_space.n),
            "reset": elements.Space(bool),
        }

    def step(self, action):
        if action["reset"] or self._done:
            self._done = False
            return self._obs(self._reset(), 0.0, is_first=True)
        obs, reward, done, info = self._env.step(int(action["action"]))
        self._done = bool(done)
        # 공식 terminal_fn = finite_horizon_terminal: terminal = done
        return self._obs(obs, reward, is_last=self._done, is_terminal=self._done)

    def _reset(self):
        outer = np.random.get_state()
        np.random.set_state(self._rng_state)                     # 공식 reset()의 np.random.choice가 이 env의 열에서 뽑게 한다
        try:
            return self._env.reset()
        finally:
            self._rng_state = np.random.get_state()
            np.random.set_state(outer)

    def _obs(self, obs, reward, is_first=False, is_last=False, is_terminal=False):
        return dict(
            vector=np.asarray(obs, np.float32),
            reward=np.float32(reward),
            is_first=is_first,
            is_last=is_last,
            is_terminal=is_terminal,
        )


def env_seed(seed, index):
    return hash((seed, index)) % (2 ** 32 - 1)                   # dreamerv3/main.py make_env 의 use_seed 와 같은 식


def install():
    """dreamerv3/main.py 를 모듈로 불러와 make_env 에 suite `tmaze` 를 더하고, 저장소의 JAX 설정 뒤에 EXTRA_XLA_FLAGS 를
    덧붙이게 한다. 그 모듈을 돌려준다 (여러 번 불러도 같다)."""
    import dreamerv3.main as dv3main
    from embodied.jax import internal
    if getattr(dv3main.make_env, "tmaze_installed", False):
        return dv3main
    original = dv3main.make_env
    original_setup = internal.setup

    def setup(*args, **kwargs):
        original_setup(*args, **kwargs)                          # 저장소 설정 그대로 (XLA_FLAGS 를 통째로 쓴다)
        if EXTRA_XLA_FLAGS:
            os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {EXTRA_XLA_FLAGS}".strip()
        print("XLA_FLAGS:", os.environ.get("XLA_FLAGS", ""), flush=True)

    internal.setup = setup

    def make_env(config, index, **overrides):
        suite, task = config.task.split("_", 1)
        if suite != "tmaze":
            return original(config, index, **overrides)
        assert not overrides, overrides
        env = TMaze(task, seed=env_seed(config.seed, index))
        return dv3main.wrap_env(env, config)                     # 저장소의 다른 환경과 같은 wrapper를 거친다

    make_env.tmaze_installed = True
    dv3main.make_env = make_env
    return dv3main


def main(argv=None):
    install().main(argv)


if __name__ == "__main__":
    main()
