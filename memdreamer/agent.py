import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .nets import ConvDecoder, ConvEncoder, TwoHot, VecDecoder, VecEncoder, mlp, zero_last
from .p2e import Ensemble
from .rssm import make_rssm


def lambda_return(rew, disc, val, lam):
    """λ-return을 시간축 루프 없이 계산.

    rew, disc: (H, N) — 전이 t (s_t → s_{t+1})의 보상과 γ·cont.  val: (H+1, N).
    R_t = b_t + d_t R_{t+1},  b_t = rew_t + disc_t (1-λ) val_{t+1},  d_t = λ disc_t,  R_H = val_H
        = Σ_{j≥t} (Π_{i=t}^{j-1} d_i) b_j + (Π_{i=t}^{H-1} d_i) val_H
    """
    H = rew.shape[0]
    b = rew + disc * (1.0 - lam) * val[1:]
    d = lam * disc
    upper = torch.ones(H, H, device=rew.device).triu().bool().unsqueeze(-1)       # [t, j] : j >= t
    cp = torch.where(upper, d.unsqueeze(0), torch.ones_like(d).unsqueeze(0)).cumprod(1)  # Π_{i=t}^{j} d_i
    P = torch.cat([torch.ones_like(cp[:, :1]), cp], 1)                            # P[t, j] = Π_{i=t}^{j-1} d_i
    return (P[:, :H] * upper * b.unsqueeze(0)).sum(1) + P[:, H] * val[-1]


class Actor(nn.Module):
    def __init__(self, feat_dim, act_dim, discrete, cfg):
        super().__init__()
        self.discrete, self.act_dim, self.unimix = discrete, act_dim, cfg.unimix
        self.net = mlp(feat_dim, cfg.hidden, cfg.mlp_layers, out=act_dim if discrete else 2 * act_dim)
        self.min_std, self.max_std = 0.1, 1.0

    def _params(self, feat):
        out = self.net(feat).float()
        if self.discrete:
            return out.softmax(-1) * (1.0 - self.unimix) + self.unimix / self.act_dim
        mean, std = out.chunk(2, -1)
        return torch.tanh(mean), (self.max_std - self.min_std) * torch.sigmoid(std + 2.0) + self.min_std

    def sample(self, feat, greedy=False):
        p = self._params(feat)
        if self.discrete:
            if greedy:
                idx = p.argmax(-1)
            else:
                g = -torch.log(-torch.log(torch.rand_like(p).clamp_(1e-10, 1.0)))
                idx = (p.log() + g).argmax(-1)
            return F.one_hot(idx, self.act_dim).float()
        mean, std = p
        return mean if greedy else mean + std * torch.randn_like(mean)

    def logp_entropy(self, feat, action):
        p = self._params(feat)
        if self.discrete:
            logp = p.log()
            return (logp * action).sum(-1), -(p * logp).sum(-1)
        dist = torch.distributions.Normal(*p)
        return dist.log_prob(action).sum(-1), dist.entropy().sum(-1)


class Agent(nn.Module):
    def __init__(self, cfg, obs_shape, act_dim, discrete):
        super().__init__()
        self.cfg = cfg
        self.is_image = len(obs_shape) == 3
        if self.is_image:
            self.encoder = ConvEncoder(obs_shape, cfg.cnn_depth)
        else:
            self.encoder = VecEncoder(obs_shape[0], cfg.hidden, cfg.mlp_layers)
        self.rssm = make_rssm(cfg, act_dim, self.encoder.out_dim)
        F_ = self.rssm.feat_dim
        if self.is_image:
            self.decoder = ConvDecoder(F_, obs_shape, cfg.cnn_depth)
        else:
            self.decoder = VecDecoder(F_, obs_shape[0], cfg.hidden, cfg.mlp_layers)
        self.twohot = TwoHot()
        nb = self.twohot.bins.numel()
        assert cfg.img_write or cfg.core == "mem", "img_write=False(적기 끔)는 mem 코어 전용"
        P_ = F_                                                # 정책·가치함수 입력 크기
        if cfg.lookahead:
            assert cfg.core == "mem" and discrete, "lookahead는 mem 코어 + 이산 행동 전용"
            P_ += act_dim * (self.rssm.h_dim + self.rssm.mem.G)
        assert cfg.lookahead or not cfg.head_look, "head_look은 lookahead가 켜져 있어야 한다"
        H_ = P_ if cfg.head_look else F_                       # 보상·종료 헤드 입력 크기
        self.reward = zero_last(mlp(H_, cfg.hidden, cfg.mlp_layers, out=nb))
        self.cont = mlp(H_, cfg.hidden, cfg.mlp_layers, out=1)
        self.actor = Actor(P_, act_dim, discrete, cfg)
        self.critic = zero_last(mlp(P_, cfg.hidden, cfg.mlp_layers, out=nb))
        self.slow_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.register_buffer("ret_range", torch.zeros(2))      # 5% / 95% 분위수 EMA
        self.register_buffer("bonus_scale", torch.zeros(2))    # bonus_norm용 이동평균: [IG, disag]

        self.wm_modules = nn.ModuleList([self.encoder, self.rssm, self.decoder, self.reward, self.cont])
        self.wm_opt = torch.optim.Adam(self.wm_modules.parameters(), cfg.wm_lr, eps=cfg.wm_eps)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), cfg.ac_lr, eps=cfg.ac_eps)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), cfg.ac_lr, eps=cfg.ac_eps)

        self.p2e = None                                        # P2E 베이스라인: p2e_beta=0이면 만들지 않는다
        if cfg.p2e_beta:
            self.p2e_key, tdim = {"stoch": ("z", self.rssm.z_dim), "embed": ("embed", self.encoder.out_dim),
                                  "deter": ("h", self.rssm.h_dim)}[cfg.p2e_target]
            self.p2e_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[cfg.p2e_dtype]
            self.p2e = Ensemble(F_ + act_dim, tdim, cfg.p2e_models, cfg.p2e_layers, cfg.p2e_units)
            # AdamW의 감쇠는 (1 - lr·weight_decay) 곱이므로 wd/lr로 주면 매 스텝 (1 - wd) 곱 (dreamerv2 Optimizer)
            self.p2e_opt = torch.optim.AdamW(self.p2e.parameters(), cfg.p2e_lr, eps=cfg.p2e_eps,
                                             weight_decay=cfg.p2e_wd / cfg.p2e_lr)

        self._obs_step, self._img_step = self.rssm.obs_step, self.rssm.img_step
        if cfg.compile:
            self.rssm.obs_step = torch.compile(self.rssm.obs_step)
            self.rssm.img_step = torch.compile(self.rssm.img_step)

    def autocast(self):
        dev = self.ret_range.device.type
        return torch.autocast(dev, dtype=torch.bfloat16, enabled=self.cfg.amp and dev == "cuda")

    # ------------------------------------------------------------ acting (온라인 Mode A)
    @torch.no_grad()
    def act(self, obs, prev_action, is_first, state, greedy=False):
        with self.autocast():
            if state is None:
                state = self.rssm.initial(obs.shape[0], obs.device)
            W, z, h, _, ig = self.rssm.obs_step(*state, self.rssm.in_a(prev_action),
                                               self.rssm.post_e(self.encoder(obs)), is_first)
            action = self.actor.sample(self.policy_feat(W, z, torch.cat([h, z], -1))[0], greedy)
        return action, (W, z), ig

    # ------------------------------------------------------------ world model (Mode A)
    def train_wm(self, batch, keep_state=True):
        cfg = self.cfg
        with self.autocast():
            embed = self.encoder(batch["obs"])
            out, _ = self.rssm.observe(embed, batch["prev_action"], batch["is_first"], keep_state=keep_state)
            out["embed"] = embed
            feat = torch.cat([out["h"], out["z"]], -1)
            recon = self.decoder.loss(feat, batch["obs"])
            hfeat = feat
            if cfg.head_look:                                  # 스텝 t를 쓴 뒤의 상태에서 행동별 조회 (그래디언트 없음)
                with torch.no_grad():
                    look = self.policy_feat(out["W"].flatten(0, 1), out["z"].flatten(0, 1).detach(),
                                            feat.flatten(0, 1))[0][:, feat.shape[-1]:]
                hfeat = torch.cat([feat, look.unflatten(0, feat.shape[:2])], -1)
            rew = (torch.zeros_like(recon) if cfg.reward_free                   # 보상 없는 탐험: 보상 예측기를 학습하지 않는다
                   else self.twohot.nll(self.reward(hfeat), batch["reward"]))
            cont = F.binary_cross_entropy_with_logits(self.cont(hfeat).float().squeeze(-1), batch["cont"],
                                                      reduction="none")
            post, prior = out["post"], out["prior"]
            lpost, lprior = post.log(), prior.log()
            rep = (post * (lpost - lprior.detach())).sum((-2, -1)).clamp_min(cfg.kl_free)
            if cfg.post_det and cfg.det_loss != "kl":
                # 결정론적 코드(최빈값): dyn = -log p(code | h), 코드에 대한 교차엔트로피 (nat).
                # 이 손실은 rssm.dyn_sg 때문에 인코더로 흐르지 않는다 (흐르면 코드가 상수로 굳는다).
                code = F.one_hot(post.argmax(-1), post.shape[-1]).to(post.dtype)
                dyn = -(code * lprior).sum((-2, -1))
                if cfg.det_loss == "ce":
                    rep = torch.zeros_like(dyn)
            else:
                dyn = (post.detach() * (lpost.detach() - lprior)).sum((-2, -1)).clamp_min(cfg.kl_free)
            loss = (recon + rew + cont + cfg.kl_dyn * dyn + cfg.kl_rep * rep).mean()
        self.wm_opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.wm_modules.parameters(), cfg.grad_clip)
        self.wm_opt.step()
        metrics = {"wm/loss": loss, "wm/recon": recon.mean(), "wm/reward": rew.mean(), "wm/cont": cont.mean(),
                   "wm/kl": dyn.mean(), "wm/grad_norm": gn, "wm/ig_real": out["ig"].mean(),
                   "wm/post_ent": -(post * lpost).sum((-2, -1)).mean()}
        return out, {k: v.detach() for k, v in metrics.items()}

    # ------------------------------------------------------------ P2E 앙상블 (베이스라인)
    def train_p2e(self, out, batch):
        """f_k([feat_t, a_{t-1}]) → 타깃_{t+1} 회귀. 입력·타깃을 detach해 월드모델로는 그래디언트가 가지 않는다."""
        inp = torch.cat([out["h"], out["z"], batch["prev_action"]], -1)[:, :-1].detach()
        target = out[self.p2e_key][:, 1:].detach().float()
        valid = 1.0 - batch["is_first"][:, 1:].float()         # 에피소드 경계를 넘는 (t, t+1) 쌍은 제외
        with self.autocast():
            pred = self.p2e(inp)                               # (K, B, T-1, D) fp32
        nll = 0.5 * (pred - target).square().sum(-1)           # -log N(타깃; f_k, 1) + 상수
        loss = ((nll * valid).sum((1, 2)) / valid.sum().clamp_min(1.0)).sum()      # 멤버별 평균의 합
        self.p2e_opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.p2e.parameters(), self.cfg.p2e_clip)
        self.p2e_opt.step()
        return {"p2e/loss": loss.detach(), "p2e/grad_norm": gn,               # disag_real은 학습 순전파(bf16) 기준 진단값
                "p2e/disag_real": pred.detach().std(0, correction=0).mean()}

    # ------------------------------------------------------------ imagination (Mode B)
    @torch.no_grad()
    def policy_feat(self, W, z, feat):
        """정책·가치함수 입력. lookahead면 feat 뒤에 행동별 메모리 조회 [h(a), log(1+s(a))]를 붙인다.
        반환: (입력, 조회 결과). 조회 결과는 img_step에 넘겨 선택된 행동의 코어 계산을 재사용한다."""
        if not self.cfg.lookahead:
            return feat, None
        pre = self.rssm.lookahead(W, z)
        look = torch.cat([pre[0], torch.log1p(pre[1][2]).to(pre[0].dtype)], -1).flatten(-2)   # (N, A·(d_val+G))
        return torch.cat([feat, look.to(feat.dtype)], -1), pre

    def imagine(self, W, h, z):
        """실제 코어 상태의 복사본 W에서 H 스텝 롤아웃 (mem: [M_img; A_img]). 종료 후 버려진다.
        반환: 월드모델 feat (H+1,N,F), 정책 입력 (H+1,N,P), 행동 (H,N,A), IG (H,N)."""
        feats = [torch.cat([h, z], -1)]
        pfeat, pre = self.policy_feat(W, z, feats[0])
        pfeats, acts, igs = [pfeat], [], []
        for _ in range(self.cfg.horizon):
            a = self.actor.sample(pfeat)
            W, z, h, ig = self.rssm.img_step(W, z, a, pre)
            feats.append(torch.cat([h, z], -1))
            pfeat, pre = self.policy_feat(W, z, feats[-1])
            pfeats.append(pfeat); acts.append(a); igs.append(ig)
        feats = torch.stack(feats)
        return feats, torch.stack(pfeats) if self.cfg.lookahead else feats, torch.stack(acts), torch.stack(igs)

    def _bonus(self, x, i):
        """bonus_norm이면 보너스를 자신의 이동평균으로 나눈다 (평균 1 → β가 스텝당 평균 보너스)."""
        if not self.cfg.bonus_norm:
            return x
        s, m = self.bonus_scale[i], x.mean()
        s.copy_(torch.where(s == 0, m, s.lerp(m, 0.01)))
        return x / s.clamp_min(1e-8)

    def train_ac(self, out, batch=None):
        cfg = self.cfg
        st = cfg.imag_start_stride
        with self.autocast():
            with torch.no_grad():
                W, h, z = (out[k][:, ::st].flatten(0, 1).detach() for k in ("W", "h", "z"))
                if cfg.imag_full_ctx:                                  # 문맥이 잘린 위치는 상상 시작에서 제외
                    ok = batch["ctx"][:, ::st].flatten()
                    if not bool(ok.any()):
                        return {}
                    W, h, z = W[ok], h[ok], z[ok]
                feats, pfeats, acts, ig = self.imagine(W, h, z)
                hfeats = pfeats if cfg.head_look else feats            # 보상·종료 헤드 입력
                if cfg.reward_free:                                    # r_total = IG (과제 보상을 쓰지 않는다)
                    rew_ext = torch.zeros_like(ig)
                    rew = self._bonus(ig, 0)
                else:
                    rew_ext = self.twohot.mean(self.reward(hfeats[1:]))
                    rew = rew_ext + cfg.ig_beta * self._bonus(ig, 0)   # r_total = r̂ + β·IG
                if self.p2e is not None:                               #          + p2e_beta·disag
                    # 전이 t의 보너스 = 도착 상태 feat_{t+1}과 그리로 이끈 행동 a_t에서의 불일치. (H, N) 일괄 계산
                    disag = self.p2e.disagreement(torch.cat([feats[1:], acts], -1), self.p2e_dtype)
                    rew = rew + cfg.p2e_beta * self._bonus(disag, 1)
                disc = cfg.gamma * torch.sigmoid(self.cont(hfeats[1:]).float().squeeze(-1))
                val = self.twohot.mean(self.critic(pfeats))
                ret = lambda_return(rew, disc, val, cfg.lam)           # (H, N)
                weight = torch.cat([torch.ones_like(disc[:1]), disc[:-1]]).cumprod(0)
                q = torch.quantile(ret.flatten(), torch.tensor([0.05, 0.95], device=ret.device))
                self.ret_range.lerp_(q, 1.0 - cfg.ret_norm_decay)
                scale = (self.ret_range[1] - self.ret_range[0]).clamp_min(1.0)
                adv = (ret - val[:-1]) / scale
                slow_target = self.twohot.mean(self.slow_critic(pfeats[:-1]))

            logp, ent = self.actor.logp_entropy(pfeats[:-1], acts)
            actor_loss = -(weight * (logp * adv + cfg.ent_coef * ent)).mean()
            logits = self.critic(pfeats[:-1])
            critic_loss = (weight * (self.twohot.nll(logits, ret)
                                     + cfg.slow_reg * self.twohot.nll(logits, slow_target))).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        (actor_loss + critic_loss).backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_clip)
        nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip)
        self.actor_opt.step()
        self.critic_opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.slow_critic.parameters()), list(self.critic.parameters()),
                                 1.0 - cfg.slow_critic_decay)
        metrics = {"ac/actor_loss": actor_loss.detach(), "ac/critic_loss": critic_loss.detach(),
                   "ac/entropy": ent.mean().detach(), "ac/return": ret.mean(), "ac/ret_scale": scale,
                   "ac/rew_ext": rew_ext.mean(), "ac/ig_img": ig.mean(), "ac/ig_img_last": ig[-1].mean()}
        if self.p2e is not None:
            metrics["ac/disag_img"] = disag.mean()
        return metrics

    def train_step(self, batch):
        out, m = self.train_wm(batch)
        if self.p2e is not None:
            m.update(self.train_p2e(out, batch))               # 앙상블 갱신 후 그 불일치로 행동 학습
        m.update(self.train_ac(out, batch))
        return m
