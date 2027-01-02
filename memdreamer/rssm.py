"""RSSM. 순환 코어만 교체 가능: MemRSSM (W = [M; A] 메모리) / GRURSSM (DreamerV3식 베이스라인).

MemRSSM 한 스텝:
    k_t  = normalize(MLP_key([z_{t-1}, a_{t-1}]))                        (헤드별 단위 노름)
    v̂_t, k̂_t = M k_t, A k_t ;  r_t = k_t - k̂_t ;  s_t = k_tᵀ r_t / α ;  IG_t = Σ_헤드 (d/2) log(1 + s_t)
    h_t  = LN(v̂_t + MLP_out([v̂_t, k_t]))
    Mode A: z_t ~ q(z | h_t, o_t),  e_t = v(z_t) - v̂_t
    Mode B: ẑ_t ~ p(z | h_t),       e_t = v(ẑ_t) - v̂_t      (img_update_M=False면 e_t = 0)
    [M; A] ← [M; A] + [e_t; r_t] r_tᵀ / (α(1 + s_t))

post="hist"에서는 시간축 루프가 불가피하므로 루프 안에는 상태 의존 연산만 두고,
행동/관측 투영과 prior 헤드는 루프 밖에서 (B·T) 배치로 한 번에 계산한다.
post="obs"(z_t ~ q(z|o_t))에서는 키·값이 h와 무관해져, MemRSSM은 시퀀스 전체를 시간축 루프 없이
닫힌 해(MemoryCell.parallel)로 계산한다. 상상(Mode B)은 정책이 매 스텝 행동을 뽑으므로 항상 순차다.

mem_layers > 1이면 위 스텝이 맨 위층이고, 그 아래에 같은 메모리를 더 쌓는다 (LowerLayer). 첫 층의 입력이
in_z(z_{t-1}) + in_a(a_{t-1})이고, 층마다 읽은 것을 더해 위로 넘긴 끝의 값이 맨 위층의 MLP_key로 들어간다.
키·값이 여전히 h와 무관하므로, 병렬 계산은 아래층부터 한 층씩 닫힌 해를 푸는 것으로 바뀔 뿐이다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import MemoryCell
from .nets import mlp


class RSSMBase(nn.Module):
    """공통부: 입력 투영, prior/posterior 헤드, 시퀀스 처리. 코어 상태 S는 서브클래스가 정의."""
    can_parallel = False                              # 시간축 병렬 observe 지원 여부

    def __init__(self, cfg, act_dim: int, embed_dim: int, h_dim: int):
        super().__init__()
        self.stoch, self.classes, self.unimix = cfg.stoch, cfg.classes, cfg.unimix
        self.z_dim, self.h_dim = cfg.stoch * cfg.classes, h_dim
        self.feat_dim = h_dim + self.z_dim
        self.img_update_M = cfg.img_update_M
        self.img_write = cfg.img_write
        self.post_obs = cfg.post == "obs"            # True면 z_t ~ q(z | o_t): 키·값이 h와 무관해져 병렬 계산 가능
        self.post_det = cfg.post_det
        # 코드 예측 손실이 메모리를 거쳐 인코더로 흐르면 "코드를 상수로 만들기"가 전역 최적이 된다 → 동역학 입력에서 끊는다
        self.dyn_sg = cfg.post_det and cfg.det_loss != "kl"
        H = cfg.hidden
        # 입력 첫 층을 z / a 로 분리해 a 쪽은 루프 밖에서 미리 계산 (posterior의 h / embed도 동일)
        self.in_z = nn.Linear(self.z_dim, H, bias=False)
        self.in_a = nn.Linear(act_dim, H)
        self.prior = mlp(h_dim, H, 1, out=self.z_dim)
        if not self.post_obs:
            self.post_h = nn.Linear(h_dim, H, bias=False)
        self.post_e = nn.Linear(embed_dim, H)
        self.post_mlp = nn.Sequential(nn.LayerNorm(H, eps=1e-3), nn.SiLU(), nn.Linear(H, self.z_dim))

    # 서브클래스 구현: init_core(B, device) → S ; reset(S, keep) → S
    #                  core(S, z_prev, a_proj) → (h, aux) ; write(S, h, z, aux, use_target) → (S, ig)

    def initial(self, batch: int, device):
        return self.init_core(batch, device), torch.zeros(batch, self.z_dim, device=device)

    def probs(self, logits):
        p = logits.float().unflatten(-1, (self.stoch, self.classes)).softmax(-1)
        return p * (1.0 - self.unimix) + self.unimix / self.classes

    def sample(self, probs):
        """Gumbel-max 샘플 + straight-through. 반환: (..., stoch*classes)"""
        g = -torch.log(-torch.log(torch.rand_like(probs).clamp_(1e-10, 1.0)))
        onehot = F.one_hot((probs.log() + g).argmax(-1), self.classes).to(probs.dtype)
        return (onehot + probs - probs.detach()).flatten(-2)

    def sample_post(self, probs):
        """posterior 잠재변수. post_det이면 최빈값(+straight-through): 같은 관측이 항상 같은 키를 만든다."""
        if not self.post_det:
            return self.sample(probs)
        hard = F.one_hot(probs.argmax(-1), self.classes).to(probs.dtype)
        return (hard + probs - probs.detach()).flatten(-2)

    def posterior(self, h, e_proj):
        return self.probs(self.post_mlp(e_proj if self.post_obs else self.post_h(h) + e_proj))

    # ------------------------------------------------------------------ Mode A
    def obs_step(self, S, z_prev, a_proj, e_proj, is_first, z=None):
        """실제 관측이 있는 한 스텝. a_proj = in_a(a_{t-1}), e_proj = post_e(embed_t).
        z가 주어지면(post=obs에서 미리 뽑은 샘플) posterior 계산을 건너뛴다."""
        keep = 1.0 - is_first.float()
        S = self.reset(S, keep)
        h, aux = self.core(S, (z_prev.detach() if self.dyn_sg else z_prev) * keep.unsqueeze(-1), a_proj)
        post = None
        if z is None:
            post = self.posterior(h, e_proj)
            z = self.sample_post(post)
        S, ig = self.write(S, h, z.detach() if self.dyn_sg else z, aux, True)
        return S, z, h, post, ig

    def observe(self, embed, prev_action, is_first, state=None, keep_state=True):
        """embed (B,T,E), prev_action (B,T,A) (o_t로 이끈 행동, 에피소드 첫 스텝은 0), is_first (B,T)."""
        B, T = embed.shape[:2]
        a_proj, e_proj = self.in_a(prev_action), self.post_e(embed)      # (B,T,H) 일괄 계산
        post_all = z_all = None
        if self.post_obs:                                                # posterior가 h와 무관 → 전 스텝 한 번에
            post_all = self.posterior(None, e_proj)
            z_all = self.sample_post(post_all)
            if state is None and self.can_parallel:
                out, last = self.observe_parallel(z_all.detach() if self.dyn_sg else z_all, post_all, a_proj,
                                                  is_first, keep_state)
                out["z"] = z_all                                         # 디코더 쪽으로는 straight-through 유지
                return out, last
        S, z = state if state is not None else self.initial(B, embed.device)
        hs, zs, posts, igs, Ss = [], [], [], [], []
        for t in range(T):
            S, z, h, post, ig = self.obs_step(S, z, a_proj[:, t], e_proj[:, t], is_first[:, t],
                                              None if z_all is None else z_all[:, t])
            hs.append(h); zs.append(z); posts.append(post); igs.append(ig)
            if keep_state:
                Ss.append(S.detach())
        h = torch.stack(hs, 1)
        out = dict(h=h, z=torch.stack(zs, 1), post=post_all if self.post_obs else torch.stack(posts, 1),
                   prior=self.probs(self.prior(h)), ig=torch.stack(igs, 1))
        if keep_state:
            out["W"] = torch.stack(Ss, 1)       # (B,T,...) 스텝별 코어 상태, 상상 시작용 (detached)
        return out, (S, z)

    # ------------------------------------------------------------------ Mode B
    def img_step(self, S, z_prev, action, pre=None):
        """관측 없는 상상 한 스텝. S는 실제 상태의 복사본에서 시작 (mem: [M_img; A_img]).
        pre = lookahead(S, z_prev)의 결과를 주면 선택된 행동의 것만 골라 쓰고 코어를 다시 계산하지 않는다."""
        S = self.reset(S, None)
        if pre is None:
            h, aux = self.core(S, z_prev, self.in_a(action))
        else:
            rows, idx = torch.arange(action.shape[0], device=action.device), action.argmax(-1)
            h, aux = pre[0][rows, idx], tuple(x[rows, idx] for x in pre[1])
        prior = self.probs(self.prior(h))
        z = self.sample(prior)                                           # ẑ_t ~ p(z | h_t)
        S_new, ig = self.write(S, h, z, aux, self.img_update_M, prior)
        return (S_new if self.img_write else self.unwritten(S, S_new)), z, h, ig      # 적기 끔: 상태는 그대로, IG만 쓴다

    def unwritten(self, S, S_new):
        """적기 끔의 다음 상태."""
        return S


class LowerLayer(nn.Module):
    """맨 위층 아래에 쌓는 메모리 층. 읽은 것을 입력에 더해 위층으로 넘긴다: x ← x + MLP_out([v̂, k]).

    메모리 연산은 맨 위층과 같은 MemoryCell이고 가중치만 층마다 따로다. 값에는 이번에 본 장면 z와 이 층의 입력 x
    (직전 장면·행동 + 그 아래층들이 읽은 것)를 함께 적는다. 맨 위층은 본 장면만 적는다.
    """

    def __init__(self, cfg, z_dim: int):
        super().__init__()
        H = cfg.hidden
        self.norm = nn.LayerNorm(H, eps=1e-3)
        self.key_mlp = nn.Sequential(nn.SiLU(), mlp(H, H, cfg.key_layers - 1, out=cfg.d_key))
        self.val_net = nn.Sequential(nn.Linear(z_dim + H, cfg.d_val), nn.LayerNorm(cfg.d_val, eps=1e-3))
        self.out_mlp = mlp(cfg.d_val + cfg.d_key, H, cfg.out_layers, out=H)

    def key(self, x):
        return self.key_mlp(self.norm(x))

    def value(self, z, x):
        return self.val_net(torch.cat([z, self.norm(x)], -1)).float()

    def up(self, x, v_hat, k):
        return x + self.out_mlp(torch.cat([v_hat, k], -1)).float()


class MemRSSM(RSSMBase):
    def __init__(self, cfg, act_dim: int, embed_dim: int):
        super().__init__(cfg, act_dim, embed_dim, cfg.d_val)
        H = cfg.hidden
        self.key_mlp = nn.Sequential(nn.LayerNorm(H, eps=1e-3), nn.SiLU(),
                                     mlp(H, H, cfg.key_layers - 1, out=cfg.d_key))       # MLP_key
        self.val_net = nn.Sequential(nn.Linear(self.z_dim, cfg.d_val), nn.LayerNorm(cfg.d_val, eps=1e-3))
        self.ctx_len = cfg.ctx_len
        self.out_mlp = mlp((1 + cfg.ctx_len) * (cfg.d_val + cfg.d_key), H, cfg.out_layers,
                           out=cfg.d_val)                                                # Residual + MLP_out
        self.h_norm = nn.LayerNorm(cfg.d_val, eps=1e-3)
        self.mem = MemoryCell(cfg.d_val, cfg.d_key, cfg.mem_heads, cfg.mem_alpha, cfg.mem_rho, cfg.ig_dim,
                              cfg.mem_rope, cfg.mem_rope_base)
        # 층을 쌓으면 코어 상태는 층별 W를 헤드 축으로 이은 (…,L·G,R,dk): 아래층부터, 맨 위층이 마지막 (한 층이면 W 그대로)
        assert cfg.mem_layers >= 1 and (cfg.mem_layers == 1 or not cfg.ctx_len), "mem_layers > 1은 ctx_len과 함께 쓸 수 없다"
        self.lower = nn.ModuleList(LowerLayer(cfg, self.z_dim) for _ in range(cfg.mem_layers - 1))
        # ctx_len = n > 0이면 코어 상태는 [W | C] (…,G,R,dk+n): 뒤 n열 C가 최근 n스텝에 쓴 [v; k] 쌍 (오래된 것부터)
        self.state_size = self.mem.state_size * cfg.mem_layers + cfg.ctx_len * (cfg.d_val + cfg.d_key)
        self.can_parallel = cfg.mem_parallel and self.post_obs and cfg.mem_rho == 0.0
        self.ig_kl = cfg.ig_mode == "kl"

    @torch.no_grad()
    def update_gain(self, v_hat, k, s, v, p_before, ctx=None):
        """IG [nat] = KL(p_after ‖ p_before): 이번 관측을 메모리에 쓴 뒤 같은 키로 다시 읽으면 z 예측이 얼마나 바뀌는가.

        쓰기 후 읽기값은 닫힌 형태다:  M' k = v̂ + e·(rᵀk)/(α(1+s)) = v̂ + s/(1+s)·(v - v̂)   (헤드별, rᵀk = α s).
        처음 보는 키(s 큼)는 예측이 관측 쪽으로 거의 다 옮겨가 KL ≈ -log p(z) 이고, 이미 본 키(s→0)나
        여러 번 본 잡음(평균만 남음)은 KL → 0. 월드모델의 KL 항과 같은 단위(잠재변수 z의 nat)다.
        층을 쌓아도 맨 위층에만 적는다고 보고 잰다: 아래층이 준 맥락을 그대로 두어야 쓰기 전후가 같은 질문이다.
        """
        gain = (s / (1.0 + s)).repeat_interleave(self.mem.dv, -1)
        v2 = v_hat + gain * (v - v_hat)
        p = self.probs(self.prior(self.readout(v2, k, ctx)))
        return (p * (p.log() - p_before.log())).sum((-2, -1))

    def readout(self, v_hat, k, ctx=None):
        """h = LN(v̂ + MLP_out([v̂, k, 문맥])). 문맥은 ctx_len > 0일 때만."""
        x = [v_hat, k] if ctx is None else [v_hat, k, ctx.to(v_hat.dtype)]
        return self.h_norm(v_hat + self.out_mlp(torch.cat(x, -1)).float())

    def pair(self, v, k):
        """한 스텝에 쓴 (값, 키)를 메모리 행 배치 [v; k] (…,G,R)로. 문맥 한 칸의 내용."""
        G = self.mem.G
        return torch.cat([v.unflatten(-1, (G, self.mem.dv)), k.unflatten(-1, (G, self.mem.dk))], -1)

    def recent(self, x, is_first):
        """(B,T,G,R) → (B,T,G,R,n): 각 t에 직전 n스텝의 x를 오래된 것부터. 같은 에피소드 안에서만, 그 전은 0."""
        n, (B, T) = self.ctx_len, x.shape[:2]
        seg = is_first.long().cumsum(1)
        pad = lambda y, fill: torch.cat([y.new_full((B, n, *y.shape[2:]), fill), y], 1)
        win = pad(x, 0.0).unfold(1, n, 1)[:, :T]                          # (B,T,G,R,n): 원래 인덱스 t-n … t-1
        same = pad(seg, -1).unfold(1, n, 1)[:, :T] == seg.unsqueeze(-1)   # (B,T,n)
        return win * same.view(B, T, 1, 1, n)

    def split(self, S):
        """코어 상태 → (W, 문맥 벡터 (…, n·G·R) 또는 None)."""
        if not self.ctx_len:
            return S, None
        return S[..., : self.mem.dk], S[..., self.mem.dk:].movedim(-1, -3).flatten(-3)

    def layer(self, S, i):
        """쌓은 상태에서 i번째 층의 W (…,G,R,dk)."""
        return S[..., i * self.mem.G: (i + 1) * self.mem.G, :, :]

    def observe_parallel(self, z, post, a_proj, is_first, keep_state):
        """post=obs 전용: 키·값을 전 스텝에 대해 먼저 만들고 메모리 재귀를 닫힌 해로 한 번에 계산 (층마다 한 번)."""
        keep = 1.0 - is_first.float().unsqueeze(-1)
        z_prev = torch.cat([torch.zeros_like(z[:, :1]), z[:, :-1]], 1) * keep
        x, low = self.in_z(z_prev) + a_proj, []
        for layer in self.lower:
            k, v_hat, _, _, *W = self.mem.parallel(layer.key(x), layer.value(z, x), is_first, keep_state)
            x = layer.up(x, v_hat, k)
            low.append(W)
        v = self.val_net(z)
        k, v_hat, ig, s, W_all, W_last = self.mem.parallel(self.key_mlp(x), v, is_first, keep_state)
        if low:
            W_all = torch.cat([w for w, _ in low] + [W_all], 2) if keep_state else None
            W_last = torch.cat([w for _, w in low] + [W_last], 1)
        ctx = None
        if self.ctx_len:
            pairs = self.pair(v.float(), k)
            C = self.recent(pairs, is_first)                              # (B,T,G,R,n): t 직전까지의 쌍
            ctx = C.movedim(-1, -3).flatten(-3)
        h = self.readout(v_hat, k, ctx)
        prior = self.probs(self.prior(h))
        if self.ig_kl:
            ig = self.update_gain(v_hat, k, s, v.float(), prior, ctx)
        out = dict(h=h, z=z, post=post, prior=prior, ig=ig)
        if self.ctx_len:                                                  # 스텝 t를 쓴 뒤의 문맥: 한 칸 밀고 이번 쌍 추가
            C = torch.cat([C[..., 1:], pairs.unsqueeze(-1)], -1).detach()
            W_last = torch.cat([W_last, C[:, -1]], -1)
            W_all = None if W_all is None else torch.cat([W_all, C], -1)
        if keep_state:
            out["W"] = W_all
        return out, (W_last, z[:, -1])

    def lookahead(self, S, z):
        """상태 (S, z)에서 이산 행동 A개 각각을 키로 메모리를 읽는다: 정책이 "여기서 a를 하면"을 조회하는 창구.

        반환은 core와 같은 꼴에 행동 축이 붙는다: h (N,A,d_val), aux = (v̂, r, s, IG, k, …).
        s (N,A,G)가 0에 가까우면 그 전이를 이미 해 봤다는 뜻이고, 그때 h(a)는 그때 본 것을 담는다.
        """
        a_proj = self.in_a.weight.T + self.in_a.bias                     # (A,H) = in_a(one-hot a), 행동 전체를 한 번에
        return self.core(self.reset(S, None).unsqueeze(1), z.unsqueeze(1), a_proj)

    def init_core(self, batch, device):
        W = self.mem.init(batch, device).repeat(1, 1 + len(self.lower), 1, 1)
        return W if not self.ctx_len else torch.cat([W, W.new_zeros(*W.shape[:-1], self.ctx_len)], -1)

    def reset(self, S, keep):
        if not self.ctx_len:
            return self.mem.decay(S, keep)
        if keep is None and self.mem.row_scale.min() == 1.0 and not self.mem.rope:   # 망각·RoPE 없음 + 경계 아님: 그대로
            return S
        dk = self.mem.dk                                                  # 망각은 W에만, 경계 리셋은 문맥에도
        C = S[..., dk:] if keep is None else S[..., dk:] * keep.view(-1, 1, 1, 1)
        return torch.cat([self.mem.decay(S[..., :dk], keep), C], -1)

    def core(self, S, z_prev, a_proj):
        """반환: h, aux = (v̂, r, s, IG, k) + 아래층마다 (v̂, r, s, x) 또는 문맥. aux의 앞 다섯은 맨 위층의 것이다."""
        x, low = self.in_z(z_prev) + a_proj, ()
        for i, layer in enumerate(self.lower):
            k, v_hat, r, s, _ = self.mem.read(self.layer(S, i), layer.key(x))
            low += (v_hat, r, s, x)
            x = layer.up(x, v_hat, k)
        W, ctx = self.split(self.layer(S, len(self.lower)))
        k, v_hat, r, s, ig = self.mem.read(W, self.key_mlp(x))
        if ctx is None:
            return self.readout(v_hat, k), (v_hat, r, s, ig, k, *low)
        ctx = ctx.expand(*k.shape[:-1], -1)                               # 행동별 조회에서는 문맥이 행동 축으로 공유된다
        return self.readout(v_hat, k, ctx), (v_hat, r, s, ig, k, ctx)

    def unwritten(self, S, S_new):
        """적기 끔: 맨 위층은 그대로 두고, 이력을 나르는 아래층은 적은 대로 넘긴다."""
        n = len(self.lower) * self.mem.G
        return torch.cat([S_new[..., :n, :, :], S[..., n:, :, :]], -3) if n else S

    def write(self, S, h, z, aux, use_target, prior=None):
        v_hat, r, s, ig, k, *rest = aux
        ctx = rest if self.ctx_len else []
        v = self.val_net(z).float()
        if self.ig_kl:
            ig = self.update_gain(v_hat, k, s, v, self.probs(self.prior(h)) if prior is None else prior, *ctx)
        # Mode A: e = v(z_t) - v̂_t,  Mode B: e = v(ẑ_t) - M_img k_t.  use_target=False면 A만 갱신
        e = v - v_hat if use_target else torch.zeros_like(v_hat)
        if self.lower:
            Ws = []
            for i, layer in enumerate(self.lower):
                v_low, r_low, s_low, x = rest[4 * i: 4 * i + 4]
                Ws.append(self.mem.write(self.layer(S, i), layer.value(z, x) - v_low, r_low, s_low))
            return torch.cat(Ws + [self.mem.write(self.layer(S, len(self.lower)), e, r, s)], -3), ig
        if not self.ctx_len:
            return self.mem.write(S, e, r, s), ig
        dk = self.mem.dk                                                  # 문맥: 한 칸 밀고 이번에 쓴 (값, 키)를 넣는다
        return torch.cat([self.mem.write(S[..., :dk], e, r, s), S[..., dk + 1:], self.pair(v, k).unsqueeze(-1)], -1), ig


class GRURSSM(RSSMBase):
    """베이스라인: DreamerV3의 LayerNorm GRU. 코어 상태 S = h_t (B, d_val)."""

    def __init__(self, cfg, act_dim: int, embed_dim: int):
        super().__init__(cfg, act_dim, embed_dim, cfg.d_val)
        H, D = cfg.hidden, cfg.d_val
        self.in_norm = nn.Sequential(nn.LayerNorm(H, eps=1e-3), nn.SiLU())
        self.gru_lin = nn.Linear(H + D, 3 * D, bias=False)
        self.gru_norm = nn.LayerNorm(3 * D, eps=1e-3)
        self.state_size = D

    def init_core(self, batch, device):
        return torch.zeros(batch, self.h_dim, device=device)

    def reset(self, h, keep):
        return h if keep is None else h * keep.unsqueeze(-1)

    def core(self, h, z_prev, a_proj):
        x = self.in_norm(self.in_z(z_prev) + a_proj)
        reset, cand, update = self.gru_norm(self.gru_lin(torch.cat([x, h], -1))).float().chunk(3, -1)
        cand = torch.tanh(torch.sigmoid(reset) * cand)
        update = torch.sigmoid(update - 1.0)
        return update * cand + (1.0 - update) * h, None

    def write(self, h_prev, h, z, aux, use_target, prior=None):
        return h, h.new_zeros(h.shape[0])


def make_rssm(cfg, act_dim, embed_dim):
    return {"mem": MemRSSM, "gru": GRURSSM}[cfg.core](cfg, act_dim, embed_dim)
