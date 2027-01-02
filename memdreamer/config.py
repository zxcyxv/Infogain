"""실험 설정. train.py에서 `--key value` 형태로 덮어쓸 수 있다."""
from dataclasses import dataclass, fields


@dataclass
class Config:
    # --- env / loop ---
    env: str = "CartPole-v1"
    num_envs: int = 4
    async_envs: bool = False
    action_repeat: int = 1
    seed: int = 0
    steps: int = 1_000_000          # 총 env step (num_envs 합산)
    prefill: int = 5_000            # 랜덤 정책으로 채울 step
    train_ratio: float = 512.0      # env step 당 replay되는 step 수 (DreamerV3 정의)
    batch_size: int = 16
    seq_len: int = 64
    replay_capacity: int = 1_000_000
    log_every: int = 2_000
    ckpt_every: int = 50_000
    logdir: str = "runs/default"
    device: str = "cuda"
    amp: bool = True                # MLP/CNN은 bf16, 메모리 W 연산은 항상 fp32
    compile: bool = False           # torch.compile로 스텝 함수 컴파일

    # --- maze (env="maze"): 부분 관측 미로, memdreamer/maze.py ---
    maze_size: int = 11             # 격자 한 변 (홀수)
    maze_colors: int = 4
    maze_loops: float = 0.1         # 완전 미로에서 벽을 추가로 뚫을 확률
    maze_steps: int = 100           # 에피소드 최대 길이
    maze_fixed: bool = False        # True: 모든 에피소드가 같은 미로·목표, False: 에피소드마다 새로 생성
    maze_seed: int = 0              # 고정 미로의 생성 시드 (학습 시드와 무관)
    maze_step_cost: float = 0.0     # c>0이면 보상을 로그선호도로: 목표 0, 그 외 스텝 -c nat (0이면 목표 +1, 그 외 0)
    # env="cuechain": pymdp의 CueChainingEnv (단서 연쇄). 전이·관측은 원본 그대로, 아래는 강화학습용으로 덧붙인 것
    chain_steps: int = 20           # 에피소드 최대 길이 (단서를 따라가는 최단 경로는 8~12스텝)
    chain_shock: float = 2.0        # 틀린 보상 칸의 벌점. 맞는 칸은 +1 (데모의 선호 +3 / -6과 같은 비율)
    chain_terminal: bool = True     # 보상 칸에 처음 들어가면 종료
    # env="tmaze_passive" / "tmaze_active": Memory-RL 공식 T-Maze (memdreamer/tmaze.py)
    tmaze_length: int = 50          # 공식 설정의 config_env.env_name (= corridor_length). 에피소드는 Passive L+1, Active L+3 스텝
    # env="MiniGrid-…": memdreamer/minigrid_env.py (64x64 부분 관측 이미지). 과제별 설정은 없다

    # --- world model ---
    stoch: int = 32
    classes: int = 32
    unimix: float = 0.01
    hidden: int = 512
    mlp_layers: int = 2             # reward/cont/actor/critic/vector enc-dec 헤드 깊이
    cnn_depth: int = 32
    key_layers: int = 2             # MLP_key 깊이
    out_layers: int = 1             # MLP_out 깊이
    ctx_len: int = 0                # MLP_out이 추가로 보는 짧은 문맥: 직전 n스텝에 쓴 (키, 값) 쌍.
                                    # 에피소드마다 다른 사실은 메모리가, 어디서나 통하는 규칙(되돌아가면 원래 자리 등)은
                                    # 이 문맥을 본 가중치가 배운다. 관측·행동만으로 만들어져 병렬 계산과 양립한다
    core: str = "mem"               # "mem": W=[M;A] 메모리, "gru": DreamerV3식 GRU (베이스라인)
    post: str = "hist"              # posterior: "hist" = q(z|h_t,o_t) (DreamerV3), "obs" = q(z|o_t) (관측만)
    post_det: bool = False          # posterior 잠재변수를 샘플 대신 최빈값으로 (같은 관측 → 같은 키)
    det_loss: str = "ce"            # post_det일 때의 동역학 손실
                                    # "kl": 표준 KL (소프트 확률끼리). prior가 실제 코드를 맞힐 필요가 없다
                                    # "ce": -log p(code | h) + 동역학 입력의 z를 stop-gradient (인코더는 복원 손실로만 학습)
                                    # "ce_rep": "ce" + 표준 rep 항(KL(q ‖ sg p))으로 코드 압축
    mem_parallel: bool = True       # core=mem, post=obs, mem_rho=0일 때 시퀀스를 시간축 루프 없이 한 번에 계산
    d_key: int = 256                # k_t 총 차원 (헤드당 d_key / mem_heads)
    d_val: int = 512                # h_t 차원 (mem: 헤드당 값 차원 d_val / mem_heads, gru: deter 크기)
    mem_heads: int = 8              # 헤드 수 G. 상태 크기 = (d_val + d_key) * d_key / G (층마다)
    mem_layers: int = 1             # 메모리 층 수. 1이면 지금까지와 같은 한 층이다. 2 이상이면 그 아래에 같은 메모리를 더 쌓는다:
                                    # 아래층이 읽은 것이 위층의 키로 들어가, 키가 이번 판의 이력을 담는다.
                                    # h, 정보이득, 행동별 조회의 새로움은 모두 맨 위층에서 나온다 (rssm.LowerLayer)

    # --- W = [M; A] 메모리 ---
    mem_alpha: float = 0.1          # α (관측 노이즈 분산 / ridge 계수). 키는 단위 노름.
    mem_rho: float = 0.0            # 망각률 ρ: 매 스텝 A ← (1-ρ)A
    mem_rope: bool = False          # 키에 RoPE(회전 위치 인코딩)를 넣는다: k̃_t = R^t k_t. 같은 내용의 키도 시간이 멀수록 덜 닮는다
    mem_rope_base: float = 10000.0  # 각속도 θ_i = base^(-i/(dk/2)), i = 0..dk/2-1 (RoPE 표준값 10000)
    ig_dim: int = 0                 # IG = Σ_헤드 (d/2)log(1+s)의 d. 0이면 헤드당 값 차원
    ig_mode: str = "gauss"          # "gauss": 위 닫힌 식 (임베딩 공간이라 실제 nat과 스케일이 맞지 않음)
                                    # "kl": KL(p_쓰기후 ‖ p_쓰기전) — 관측을 메모리에 쓰면 z 예측이 바뀌는 양 (z의 nat)
    lookahead: bool = False         # 정책·가치함수 입력에 행동별 메모리 조회를 추가 (mem 코어 + 이산 행동 전용).
                                    # 현재 상태에서 행동 a마다 키를 만들어 읽은 다음 상태 h(a)와 새로움 s(a)
    head_look: bool = False         # 보상·종료 헤드도 정책과 같은 입력을 본다: [h, z] + 행동별 메모리 조회 (lookahead 전용).
                                    # 보상이 '이 판에서 해 본 행동'에 달린 과제용. 헤드는 방금 한 전이의 키로 읽은 h만 보면
                                    # 다른 행동을 해 봤는지 알 수 없다. 조회 값은 정책 입력과 같이 그래디언트 없이 쓴다
    img_update_M: bool = True       # Mode B에서 prior 샘플 ẑ_t로 M_img도 갱신 (수정사항)
    img_write: bool = True          # False면 '적기 끔': 상상하는 동안 코어 상태 [M; A]를 출발할 때 그대로 둔다 (mem 코어 전용).
                                    # 정보이득은 '쓴다면 얻을 양'으로 그대로 계산하고, 상태만 갱신하지 않는다
                                    # mem_layers > 1이면 맨 위층만 안 적는다. 아래층은 지금까지의 이력을 나르므로 계속 적는다

    # --- world model loss ---
    kl_free: float = 1.0
    kl_dyn: float = 0.5
    kl_rep: float = 0.1

    # --- behavior ---
    horizon: int = 15
    gamma: float = 0.997
    lam: float = 0.95
    ent_coef: float = 3e-4
    ig_beta: float = 1e-3           # r_total = r̂ + β·IG
    reward_free: bool = False       # True면 보상 없는 탐험: 보상 예측기를 학습하지 않고 정책의 보상은 r = IG뿐이다
                                    # (ig_beta는 쓰지 않는다. p2e_beta 항은 그대로 더해진다)
    ret_norm_decay: float = 0.99
    slow_critic_decay: float = 0.98
    slow_reg: float = 1.0
    imag_start_stride: int = 1      # 상상 시작 상태를 시간축으로 몇 스텝마다 뽑을지
    imag_full_ctx: bool = False     # 에피소드 시작이 청크 안에 있는 위치에서만 상상 시작 (문맥이 잘리지 않은 곳)
    bonus_norm: bool = False        # 탐색 보너스(IG, disag)를 각자의 이동평균으로 나눠 β의 단위를 통일

    # --- Plan2Explore 베이스라인 (앙상블 불일치 보너스). 기본값은 dreamerv2 configs.yaml ---
    p2e_beta: float = 0.0           # r_total += p2e_beta·disag. 0이면 앙상블을 만들지 않는다
    p2e_models: int = 10            # 앙상블 크기 K
    p2e_layers: int = 4             # 멤버 MLP 은닉층 수
    p2e_units: int = 400            # 멤버 MLP 은닉 유닛 수
    p2e_target: str = "stoch"       # 예측 타깃: stoch (z_{t+1}) / embed / deter (h_{t+1})
    p2e_dtype: str = "fp16"         # amp일 때 불일치 순전파 정밀도: fp16 (dreamerv2와 동일) / bf16 / fp32
    p2e_lr: float = 3e-4
    p2e_eps: float = 1e-5
    p2e_clip: float = 100.0
    p2e_wd: float = 1e-6            # 매 스텝 가중치에 (1 - wd)를 곱한다 (lr과 무관)

    # --- optim ---
    wm_lr: float = 1e-4
    ac_lr: float = 3e-5
    wm_eps: float = 1e-8
    ac_eps: float = 1e-5
    grad_clip: float = 1000.0

    @classmethod
    def from_args(cls, argv):
        cfg = cls()
        types = {f.name: f.type for f in fields(cls)}
        if len(argv) % 2:
            raise SystemExit("인자는 `--key value` 쌍이어야 합니다")
        for key, val in zip(argv[::2], argv[1::2]):
            name = key.lstrip("-").replace("-", "_")
            if name not in types:
                raise SystemExit(f"알 수 없는 설정: {key}")
            t = types[name]
            setattr(cfg, name, val.lower() in ("1", "true", "yes") if t is bool else t(val))
        return cfg
