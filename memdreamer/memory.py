"""W = [M; A] 통합 메모리 레이어 (GRU 대체), 멀티헤드.

상태 W ∈ R^{B × G × (d_v + d_k) × d_k} (d_v, d_k는 헤드당 차원). 헤드마다 위쪽 d_v 행이 M(키→값 연상),
아래쪽 d_k 행이 A(키 재구성)이고, 헤드끼리는 독립이다 (A가 블록 대각).
P = I - A 로 두면 갱신식은 Sherman-Morrison 형태의 RLS와 동일하다:
    P ← P - P k kᵀ P / (α + kᵀ P k),   M ← M + e (P k)ᵀ / (α + kᵀ P k)
따라서 ρ=0 일 때 헤드별로 A = I - (I + Σ k kᵀ / α)^{-1},  Σ_t log(1+s_t) = log det(I + Σ k kᵀ / α).

모든 연산은 (B, G) 배치 텐서 연산(matmul / addcmul) 한 번씩으로 처리된다.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryCell(nn.Module):
    def __init__(self, d_val: int, d_key: int, heads: int, alpha: float, rho: float, ig_dim: int = 0,
                 rope: bool = False, rope_base: float = 10000.0):
        super().__init__()
        assert d_val % heads == 0 and d_key % heads == 0, "d_val, d_key는 mem_heads의 배수여야 합니다"
        self.G, self.dv, self.dk, self.alpha = heads, d_val // heads, d_key // heads, alpha
        # RoPE: 시각 t의 키를 k̃_t = R^t k_t로 돌려 쓴다 (헤드별, 차원 (2i, 2i+1)을 각 t·θ_i만큼 회전).
        # 닮은 정도가 k_τᵀ R^(t-τ) k_t 로 시간 차이에만 달리므로, 키는 그대로 두고 메모리를 한 스텝마다 돌려도 같다:
        #   W ← blockdiag(I, Rᵀ) · W · R        (age, 매 스텝 읽기 전에 decay에서 한 번)
        # 그래서 상태에 시각을 따로 싣지 않는다. 읽은 키 k(회전 전)만 밖으로 나가므로 h는 시간 차이에만 의존한다.
        self.rope = rope
        if rope:
            assert self.dk % 2 == 0, "RoPE는 헤드당 키 차원이 짝수여야 합니다"
            half = self.dk // 2
            self.register_buffer("theta", rope_base ** (-torch.arange(half, dtype=torch.float32) / half), persistent=False)
        self.ig_coef = 0.5 * (ig_dim or self.dv)
        # 망각은 A 블록(행 dv: 이후)에만 적용: A ← (1-ρ)A  (P가 사전분포 I 쪽으로 복귀)
        scale = torch.ones(self.dv + self.dk, 1)
        scale[self.dv:] = 1.0 - rho
        self.register_buffer("row_scale", scale, persistent=False)

    @property
    def state_size(self) -> int:
        return self.G * (self.dv + self.dk) * self.dk

    def init(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.G, self.dv + self.dk, self.dk, device=device)

    def rot(self, x: torch.Tensor, n, dim: int = -1) -> torch.Tensor:
        """x의 dim 축(길이 dk)을 R^n 으로 돌린다: 쌍 (x1, x2) → (x1 c - x2 s, x1 s + x2 c), 각 n·θ_i.
        n은 스칼라이거나, dim 축을 뺀 x의 모양과 브로드캐스트되는 텐서."""
        x = x.movedim(dim, -1)
        ang = torch.as_tensor(n, dtype=x.dtype, device=x.device).unsqueeze(-1) * self.theta.to(x.dtype)
        c, s = ang.cos(), ang.sin()
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)
        return out.movedim(-1, dim)

    def age(self, W: torch.Tensor, n) -> torch.Tensor:
        """n 스텝만큼 나이 들이기: W ← blockdiag(I, R^-n) · W · R^n.  W (…,dv+dk,dk).
        n은 스칼라이거나 W.shape[:-1]과 브로드캐스트되는 텐서 (예: 스텝별이면 (1,T,1,1))."""
        W = self.rot(W, -n, -1)                                          # 오른쪽에 R^n: 행 벡터마다 R^-n
        return torch.cat([W[..., : self.dv, :], self.rot(W[..., self.dv:, :], -n, -2)], -2)   # A 블록 왼쪽에 R^-n

    def decay(self, W: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
        """망각(+ 에피소드 경계 리셋)을 곱셈 한 번으로 적용. keep: (B,) 0이면 리셋. RoPE면 한 스텝 나이 들인다."""
        scale = self.row_scale if keep is None else self.row_scale * keep.view(-1, 1, 1, 1)
        if self.rope:
            W = self.age(W, 1.0)
        return W * scale

    def read(self, W: torch.Tensor, k_raw: torch.Tensor):
        """k_raw (B, d_key) → 헤드별 단위 노름 키 k.  [v̂; k̂] = W k,  r = k - k̂,  s = kᵀr/α.
        반환: k (B, d_key), v̂ (B, d_val), r (B,G,dk), s (B,G), IG (B,) = Σ_헤드 (d/2)log(1+s)."""
        with torch.autocast(W.device.type, enabled=False):
            k = F.normalize(k_raw.to(W.dtype).unflatten(-1, (self.G, self.dk)), dim=-1)
            out = torch.matmul(W, k.unsqueeze(-1)).squeeze(-1)
            v_hat, r = out[..., : self.dv], k - out[..., self.dv:]
            s = (k * r).sum(-1).clamp_min(0.0) / self.alpha
            ig = self.ig_coef * torch.log1p(s.detach()).sum(-1)      # IG 경로는 stop-gradient
        return k.flatten(-2), v_hat.flatten(-2), r, s, ig

    def write(self, W: torch.Tensor, e: torch.Tensor, r: torch.Tensor, s: torch.Tensor):
        """[M; A] ← [M; A] + [e; r] rᵀ / (α(1+s)).  e (B, d_val), r (B,G,dk), s (B,G)."""
        with torch.autocast(W.device.type, enabled=False):
            u = torch.cat([e.unflatten(-1, (self.G, self.dv)), r], -1) / (self.alpha * (1.0 + s)).unsqueeze(-1)
            return torch.addcmul(W, u.unsqueeze(-1), r.unsqueeze(-2))

    def parallel(self, k_raw: torch.Tensor, v: torch.Tensor, is_first: torch.Tensor, keep_state: bool):
        """시퀀스 전체를 시간축 루프 없이 계산 (ρ=0, 초기 상태 0). read→write 재귀와 같은 값을 낸다.

        키·값이 전부 주어지면 순차 RLS는 Gram 행렬 G = K Kᵀ + αI (T×T)의 Cholesky G = L Lᵀ 로 풀린다:
            [e_t; r_t] = L_tt · (L⁻¹ [V K])_t        (한 스텝 앞 예측의 혁신)
            1 + s_t    = L_tt² / α
            W_t        = Σ_{τ≤t} [e_τ; r_τ] r_τᵀ / L_ττ²
        에피소드 경계(is_first)는 Gram을 구간별 블록 대각으로 마스킹해 처리한다.
        k_raw (B,T,d_key), v (B,T,d_val), is_first (B,T).
        반환: k (B,T,d_key), v̂ (B,T,d_val), IG (B,T), s (B,T,G),
              W_all (B,T,G,dv+dk,dk) 또는 None, W_last (B,G,dv+dk,dk)
        """
        T = k_raw.shape[1]
        with torch.autocast(k_raw.device.type, enabled=False):
            K = F.normalize(k_raw.float().unflatten(-1, (self.G, self.dk)), dim=-1).transpose(1, 2)   # (B,G,T,dk)
            K_out, pos = K, torch.arange(T, device=K.device, dtype=torch.float32)
            if self.rope:                                            # 절대 틀: 시퀀스 위치 t만큼 돌린 키로 푼다
                K = self.rot(K, pos)                                 # (구간 안의 시간 차이만 남으므로 기준점은 무관)
            V = v.float().unflatten(-1, (self.G, self.dv)).transpose(1, 2)                            # (B,G,T,dv)
            seg = is_first.long().cumsum(1)
            same = (seg.unsqueeze(2) == seg.unsqueeze(1)).unsqueeze(1)                                # (B,1,T,T)
            gram = (K @ K.transpose(-1, -2)) * same + self.alpha * torch.eye(T, device=K.device)
            L = torch.linalg.cholesky(gram)
            d = L.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)                                            # (B,G,T,1)
            innov = d * torch.linalg.solve_triangular(L, torch.cat([V, K], -1), upper=False)          # [e_t; r_t]
            v_hat = (V - innov[..., : self.dv]).transpose(1, 2).flatten(-2)
            log1ps = torch.log(d.detach().squeeze(-1).square() / self.alpha).clamp_min(0.0)           # log(1+s_t)
            ig, s = self.ig_coef * log1ps.sum(1), torch.expm1(log1ps).transpose(1, 2)
            with torch.no_grad():                                    # 상태는 상상 시작용이라 그래디언트 불필요
                u, r = innov / d.square(), innov[..., self.dv:]
                last = (seg == seg[:, -1:]).view(-1, 1, T, 1).to(u.dtype)
                W_last = (u * last).transpose(-1, -2) @ r            # 마지막 구간의 Σ u_τ r_τᵀ
                W_all = None
                if keep_state:
                    W_all = (u.unsqueeze(-1) * r.unsqueeze(-2)).cumsum(2).transpose(1, 2)             # (B,T,G,R,dk)
                    start = (is_first * torch.arange(T, device=K.device)).cummax(1).values           # 구간 시작 t
                    if bool(start.any()):                            # 시퀀스 중간에 경계가 있으면 이전 구간 누적분 제거
                        idx = (start - 1).clamp_min(0).view(-1, T, 1, 1, 1).expand_as(W_all)
                        W_all = W_all - W_all.gather(1, idx) * (start > 0).view(-1, T, 1, 1, 1)
                if self.rope:                                        # 절대 틀 → 스텝 t의 틀 (순차 경로의 상태와 같은 꼴)
                    W_last = self.age(W_last, float(T - 1))
                    if W_all is not None:
                        W_all = self.age(W_all, pos.view(1, T, 1, 1))
        return K_out.transpose(1, 2).flatten(-2), v_hat, ig, s, W_all, W_last

