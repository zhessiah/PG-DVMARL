"""Core PG-DVMARL Algorithm:
  1. Lower-Bound Truncated Distributional HJI Bellman Backup & Exact Step-Integral CVaR_alpha
  2. Scale-Free C^1 Smooth E-Step 2D Action Projection & M-Step Weighted Amortized Regression
  3. Built-in Ablation Switches (Section 4):
     - `use_lower_truncation`: toggle -delta_cap truncation
     - `use_em_projection`:    two-step E-M projection vs. single-step direct chain-rule backprop
     - `use_impedance_bias`:   impedance-biased GAT vs. standard GAT
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.impedance_gat import TwinDistributionalSafetyCritic, TwinEconomicCritic
from ..models.local_actor import LocalGraphActor


def smoothstep_c1(x: torch.Tensor) -> torch.Tensor:
    """C^1 Smoothstep S(x) = 3x^2 - 2x^3 clamped to [0, 1]."""
    xc = torch.clamp(x, 0.0, 1.0)
    return xc * xc * (3.0 - 2.0 * xc)


def build_cvar_step_weights(num_quantiles: int, alpha: float, device: torch.device) -> torch.Tensor:
    """Exact step-CDF tail integration weights w_m for uniform quantile intervals [(m-1)/M, m/M]."""
    m_idx = torch.arange(1, num_quantiles + 1, dtype=torch.float32, device=device)
    hi = m_idx / float(num_quantiles)
    lo = (m_idx - 1.0) / float(num_quantiles)
    overlap = torch.clamp(hi - torch.clamp(lo, min=float(alpha)), min=0.0)
    weights = overlap / max(1e-8, 1.0 - float(alpha))
    return weights / weights.sum().clamp(min=1e-8)


def compute_cvar_from_quantiles(
    z_quantiles: torch.Tensor,
    alpha: float = 0.95,
    cvar_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact CVaR_alpha along the last dimension of quantile predictions `[..., M]`."""
    z_sorted, _ = torch.sort(z_quantiles, dim=-1)
    if cvar_weights is None:
        m = z_sorted.shape[-1]
        cvar_weights = build_cvar_step_weights(m, alpha=alpha, device=z_sorted.device)
    return (z_sorted * cvar_weights).sum(dim=-1)


def compute_smooth_estep_direction(
    u_r: torch.Tensor,
    u_b: torch.Tensor,
    b_cvar: torch.Tensor,
    coup_mask: torch.Tensor,
    act_mask: torch.Tensor,
    delta_band: float = 0.10,
    eps_norm: float = 1e-8,
    eps_gate: float = 1e-9,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute scale-free C^1 smooth 2D E-step action update direction d_i^*(s).

    Guarantees (Theorem 2 & `test_estep_descent_direction`):
      - ||d_i^*(s)||_2 <= 1 everywhere
      - For all agents with local risk sigma_i >= 0.5 and ||u_{b,i}||_2 > 1e-5:
            <d_i^*, u_hat_{b,i}> >= lambda_i
      - Whenever any monitored node enters the inner/violated zone (max_j B_j >= -delta/2),
        every agent with non-zero safety gradient projects out conflicting economic ascent
        (eta_i -> g_i), ensuring strict global Lyapunov descent of L_safe(s, a + alpha_a d^*).

    Args:
        u_r:       [B, N_act, 2] economic action gradient grad_{a_i} Q_{r,1}(s, a)
        u_b:       [B, N_act, 2] negative safety potential gradient -grad_{a_i} L_safe(s, a)
        b_cvar:    [B, N_mon] CVaR_alpha safety values per monitored entity
        coup_mask: [B, N_act, N_mon] binary electrical coupling mask N_coup(i)
        act_mask:  [B, N_act] binary online DER mask
        delta_band: Active safety transition band width delta (default 0.10)

    Returns:
        d_star:    [B, N_act, 2] bounded C^1 smooth update direction
        sigma_loc: [B, N_act] local effective risk level in [0, 1]
        lambda_i:  [B, N_act] active restoration weight in [0, 1]
        eta_i:     [B, N_act] conflict projection weight in [0, 1]
    """
    norm_r = torch.linalg.vector_norm(u_r, ord=2, dim=-1, keepdim=True)
    norm_b = torch.linalg.vector_norm(u_b, ord=2, dim=-1, keepdim=True)
    u_hat_r = torch.where(norm_r > 1e-12, u_r / norm_r.clamp(min=1e-12), torch.zeros_like(u_r))
    u_hat_b = torch.where(norm_b > 1e-12, u_b / norm_b.clamp(min=1e-12), torch.zeros_like(u_b))

    # Effective coupled risk B_{eff,i} = max_{j in N_coup(i)} B_{alpha,j}
    neg_large = torch.full_like(b_cvar, -1e4)
    b_masked = torch.where(coup_mask > 0.5, b_cvar.unsqueeze(1), neg_large.unsqueeze(1))
    b_eff_loc = b_masked.max(dim=-1).values  # [B, N_act]
    sigma_loc = torch.clamp((b_eff_loc + delta_band) / max(1e-8, delta_band), 0.0, 1.0)

    # Global max risk across V_mon ensures uncoupled agents also orthogonally remove uphill leakage
    b_glob = b_cvar.max(dim=-1, keepdim=True).values  # [B, 1]
    sigma_glob = torch.clamp((b_glob + delta_band) / max(1e-8, delta_band), 0.0, 1.0)
    sigma_proj = torch.maximum(sigma_loc, sigma_glob)

    nb_sq = norm_b.squeeze(-1).pow(2)
    g_i = nb_sq / (nb_sq + eps_gate * eps_gate)  # [B, N_act], C^1 smooth gate in [0, 1)

    eta_i = g_i * smoothstep_c1(2.0 * sigma_proj)       # [B, N_act]
    lambda_i = g_i * smoothstep_c1(2.0 * sigma_loc - 1.0)  # [B, N_act]

    dot_rb = (u_hat_r * u_hat_b).sum(dim=-1, keepdim=True)  # [B, N_act, 1]
    conflict_term = torch.clamp(dot_rb, max=0.0) * u_hat_b
    proj_econ = u_hat_r - eta_i.unsqueeze(-1) * conflict_term

    lam_3d = lambda_i.unsqueeze(-1)
    d_star = ((1.0 - lam_3d) * proj_econ + lam_3d * u_hat_b) * act_mask.unsqueeze(-1)
    return d_star, sigma_loc, lambda_i, eta_i


class PGDVMARLAgent:
    """Complete PG-DVMARL Centralized Learner & Decentralized Policy Executor."""

    def __init__(
        self,
        n_act: int,
        n_u: int,
        act_idx: Sequence[int],
        mon_idx: Sequence[int],
        cfg: Dict[str, Any],
        device: torch.device | str = "cuda",
    ) -> None:
        self.n_act = int(n_act)
        self.n_u = int(n_u)
        self.n_mon = len(mon_idx)
        self.act_idx = list(act_idx)
        self.mon_idx = list(mon_idx)
        self.cfg = cfg
        self.device = torch.device(device)

        # Hyperparameters (Section 5.2 defaults + locked Theorem 1/2 closure delta_band=0.10)
        self.gamma: float = float(cfg.get("gamma", 0.99))
        self.alpha_cvar: float = float(cfg.get("alpha_cvar", 0.95))
        self.delta_cap: float = float(cfg.get("delta_cap", 0.08))
        self.delta_band: float = float(cfg.get("delta_band", 0.10))
        self.num_quantiles: int = int(cfg.get("num_quantiles", 64))
        self.kappa_huber: float = float(cfg.get("kappa_huber", 0.05))

        self.alpha_a: float = float(cfg.get("alpha_a", 0.08))
        self.k_m: int = int(cfg.get("k_m", 3))
        self.w_act: float = float(cfg.get("w_act", 3.0))

        self.sigma_tgt: float = float(cfg.get("sigma_tgt", 0.10))
        self.c_noise: float = float(cfg.get("c_noise", 0.20))
        self.tau_polyak: float = float(cfg.get("tau_polyak", 5e-3))
        self.policy_delay: int = int(cfg.get("policy_delay", 2))
        self.grad_clip: float = float(cfg.get("grad_clip", 1.0))
        self.direct_lag_weight: float = float(cfg.get("direct_lag_weight", 10.0))

        # Ablation flags (Section 4)
        self.use_distributional_critic: bool = bool(cfg.get("use_distributional_critic", True))
        if not self.use_distributional_critic:
            # Collapse CVaR distributional safety critic to scalar expected-value Huber HJI critic
            self.num_quantiles = 1
            self.alpha_cvar = 0.0
        self.use_lower_truncation: bool = bool(cfg.get("use_lower_truncation", True))
        self.use_em_projection: bool = bool(cfg.get("use_em_projection", True))
        self.use_impedance_bias: bool = bool(cfg.get("use_impedance_bias", True))

        hidden_dim = int(cfg.get("hidden_dim", 128))
        num_heads = int(cfg.get("num_heads", 4))
        obs_dim = int(cfg.get("obs_dim", 23))
        state_dim = int(cfg.get("state_dim", 20))
        edge_dim = int(cfg.get("edge_dim", 18))

        # Strictly float32 networks (Section 6.3 Redline 2)
        self.actor = LocalGraphActor(
            obs_dim=obs_dim,
            msg_dim=6,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            act_dim=2,
        ).to(self.device, dtype=torch.float32)

        self.critic_r = TwinEconomicCritic(
            n_u=self.n_u,
            act_idx=self.act_idx,
            state_dim=state_dim,
            act_dim=2,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            use_impedance_bias=self.use_impedance_bias,
        ).to(self.device, dtype=torch.float32)

        self.critic_h = TwinDistributionalSafetyCritic(
            n_u=self.n_u,
            act_idx=self.act_idx,
            mon_idx=self.mon_idx,
            num_quantiles=self.num_quantiles,
            state_dim=state_dim,
            act_dim=2,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            use_impedance_bias=self.use_impedance_bias,
        ).to(self.device, dtype=torch.float32)

        # Target networks
        self.actor_tgt = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_r_tgt = copy.deepcopy(self.critic_r).requires_grad_(False)
        self.critic_h_tgt = copy.deepcopy(self.critic_h).requires_grad_(False)

        lr_critic = float(cfg.get("lr_critic", 3e-4))
        lr_actor = float(cfg.get("lr_actor", 2e-4))
        wd = float(cfg.get("weight_decay", 1e-4))

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.opt_actor = torch.optim.AdamW(
            self.actor.parameters(), lr=lr_actor, weight_decay=wd, fused=use_cuda
        )
        self.opt_critic_r = torch.optim.AdamW(
            self.critic_r.parameters(), lr=lr_critic, weight_decay=wd, fused=use_cuda
        )
        self.opt_critic_h = torch.optim.AdamW(
            self.critic_h.parameters(), lr=lr_critic, weight_decay=wd, fused=use_cuda
        )

        # Flat parameter lists for single-kernel fused Polyak target updates
        self._polyak_src = (
            list(self.actor.parameters())
            + list(self.critic_r.parameters())
            + list(self.critic_h.parameters())
        )
        self._polyak_tgt = (
            list(self.actor_tgt.parameters())
            + list(self.critic_r_tgt.parameters())
            + list(self.critic_h_tgt.parameters())
        )

        # Optional torch.compile wrappers (raw modules stay untouched for clean state_dict;
        # require compute capability >= 7.0 so older GPUs like Tesla P100 sm_60 stay eager)
        can_compile = use_cuda and (torch.cuda.get_device_capability(self.device)[0] >= 7)
        self.use_compile: bool = bool(cfg.get("use_compile", False)) and can_compile
        if self.use_compile:
            self._c_actor = torch.compile(self.actor)
            self._c_actor_tgt = torch.compile(self.actor_tgt)
            self._c_critic_r = torch.compile(self.critic_r)
            self._c_critic_r_q1 = torch.compile(self.critic_r.q1_net)
            self._c_critic_r_tgt = torch.compile(self.critic_r_tgt)
            self._c_critic_h = torch.compile(self.critic_h)
            self._c_critic_h_tgt = torch.compile(self.critic_h_tgt)
            self._c_qhl = torch.compile(self._quantile_huber_loss)
        else:
            self._c_actor = self.actor
            self._c_actor_tgt = self.actor_tgt
            self._c_critic_r = self.critic_r
            self._c_critic_r_q1 = self.critic_r.q1_net
            self._c_critic_r_tgt = self.critic_r_tgt
            self._c_critic_h = self.critic_h
            self._c_critic_h_tgt = self.critic_h_tgt
            self._c_qhl = self._quantile_huber_loss

        # Uniform quantile midpoints \hat{\tau}_m = (2m - 1) / (2M) -> [1, 1, M, 1]
        m_arange = torch.arange(1, self.num_quantiles + 1, dtype=torch.float32, device=self.device)
        self.tau_midpoints = ((2.0 * m_arange - 1.0) / (2.0 * float(self.num_quantiles))).view(
            1, 1, self.num_quantiles, 1
        )
        self.cvar_weights = build_cvar_step_weights(self.num_quantiles, self.alpha_cvar, self.device)
        self.mon_idx_tensor = torch.tensor(self.mon_idx, dtype=torch.long, device=self.device)
        self.total_updates: int = 0
        self._actor_updates: int = 0
        # Fast CPU actor shadow for < 0.4 ms single-step decentralized online execution (zero PCIe roundtrip)
        self._cpu_actor = copy.deepcopy(self.actor).to("cpu").eval()
        self._cpu_actor_synced_step: int = -1

    @torch.no_grad()
    def select_action(
        self,
        obs_dict: Dict[str, np.ndarray],
        explore_noise: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Decentralized online Actor execution (ZERO Critic usage, < 0.4 ms latency)."""
        if self._cpu_actor_synced_step != self._actor_updates:
            for p_cpu, p_dev in zip(self._cpu_actor.parameters(), self.actor.parameters()):
                p_cpu.data.copy_(p_dev.data)
            self._cpu_actor_synced_step = self._actor_updates

        local_adj = torch.from_numpy(obs_dict["local_adj"]).to(torch.float32)
        actor_edge = torch.from_numpy(obs_dict["actor_edge"]).to(torch.float32)
        obs = torch.from_numpy(obs_dict["obs_actor"]).to(torch.float32)
        act_mask = torch.from_numpy(obs_dict["node_mask"][: self.n_act]).to(torch.float32)

        act = self._cpu_actor(obs, local_adj, actor_edge, act_mask).numpy()
        if explore_noise > 0.0:
            if rng is not None:
                eps = rng.normal(0.0, explore_noise, size=act.shape).astype(np.float32)
            else:
                eps = np.random.normal(0.0, explore_noise, size=act.shape).astype(np.float32)
            act = np.clip(act + eps, -1.0, 1.0)

        act *= obs_dict["node_mask"][: self.n_act, None]
        return act

    def _quantile_huber_loss(
        self,
        z_pred: torch.Tensor,
        y_target: torch.Tensor,
        mon_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Section 2.3 Eq. 4 Quantile Huber Loss across [B, N_mon, M_pred, M_tgt]."""
        # Pairwise TD error: u_{b, j, m, l} = y_{b, j, l} - z_{b, j, m}
        td_err = y_target.unsqueeze(2) - z_pred.unsqueeze(3)  # [B, N_mon, M, M]
        abs_err = td_err.abs()
        kappa = self.kappa_huber
        huber = torch.where(
            abs_err <= kappa,
            0.5 * td_err.pow(2),
            kappa * (abs_err - 0.5 * kappa),
        ) / kappa
        asym_weight = (self.tau_midpoints - (td_err.detach() < 0.0).to(torch.float32)).abs()
        loss_per_node = (asym_weight * huber).mean(dim=(-1, -2))  # [B, N_mon]
        denom = mon_mask.sum().clamp(min=1.0)
        return (loss_per_node * mon_mask).sum() / denom

    def compute_safety_potential_and_cvar(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        z_edge: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute active global safety potential L_safe(s, a) and node-wise B_{alpha,j}(s, a)."""
        z_h1, z_h2 = self._c_critic_h(state, actions, z_edge, node_mask)  # [B, N_mon, M]
        z_pess = torch.maximum(z_h1, z_h2)
        b_cvar = compute_cvar_from_quantiles(z_pess, alpha=self.alpha_cvar, cvar_weights=self.cvar_weights)  # [B, N_mon]
        mon_mask = node_mask.index_select(dim=1, index=self.mon_idx_tensor)
        active_viol = F.relu(b_cvar + self.delta_band) * mon_mask
        l_safe = 0.5 * active_viol.pow(2).sum()
        return l_safe, b_cvar

    def compute_estep_targets(
        self,
        obs: torch.Tensor,
        local_adj: torch.Tensor,
        actor_edge: torch.Tensor,
        state: torch.Tensor,
        z_edge: torch.Tensor,
        coup_mask: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Section 2.4 & Section 6.3 Item 6: E-step leaf-tensor action projection."""
        act_mask = node_mask[:, : self.n_act]
        with torch.no_grad():
            a_raw = self._c_actor(obs, local_adj, actor_edge, act_mask)  # [B, N_act, 2]

        a_leaf = a_raw.detach().requires_grad_(True)

        # Economic action gradient u_r = grad_{a_leaf} Q_{r,1}(s, a_leaf)
        q_r1_sum = self._c_critic_r_q1(state, a_leaf, z_edge, node_mask).sum()
        u_r = torch.autograd.grad(q_r1_sum, a_leaf, retain_graph=False)[0]

        # Safety potential negative action gradient u_b = -grad_{a_leaf} L_safe(s, a_leaf)
        l_safe, b_cvar = self.compute_safety_potential_and_cvar(state, a_leaf, z_edge, node_mask)
        u_b = -torch.autograd.grad(l_safe, a_leaf, retain_graph=False)[0]

        with torch.no_grad():
            d_star, sigma_loc, lam_i, eta_i = compute_smooth_estep_direction(
                u_r=u_r.detach(),
                u_b=u_b.detach(),
                b_cvar=b_cvar.detach(),
                coup_mask=coup_mask,
                act_mask=act_mask,
                delta_band=self.delta_band,
            )
            a_tgt = torch.clamp(a_raw + self.alpha_a * d_star, -1.0, 1.0) * act_mask.unsqueeze(-1)
            weights = (1.0 + self.w_act * sigma_loc) * act_mask  # [B, N_act]

            stats = {
                "b_cvar_max": float(b_cvar.max().item()),
                "b_cvar_mean": float(b_cvar.mean().item()),
                "l_safe_batch": float(l_safe.item() / max(1, state.shape[0])),
                "sigma_mean": float(sigma_loc.mean().item()),
                "lambda_max": float(lam_i.max().item()),
            }
        return a_tgt.detach(), weights.detach(), stats

    @torch.no_grad()
    def _soft_update_targets(self) -> None:
        torch._foreach_lerp_(self._polyak_tgt, self._polyak_src, self.tau_polyak)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Run one off-policy Critic + delayed E-M Actor update on a mini-batch."""
        self.total_updates += 1

        obs = batch["obs"]
        next_obs = batch["next_obs"]
        state = batch["state"]
        next_state = batch["next_state"]
        actions_pi = batch["actions_pi"]
        rewards = batch["rewards"]
        hazards = batch["hazards"]
        d_term = batch["d_term"]  # [B, 1], 1.0 ONLY on divergence termination
        node_mask = batch["node_mask"]
        next_node_mask = batch["next_node_mask"]
        z_edge = batch["z_edge"]
        next_z_edge = batch["next_z_edge"]
        local_adj = batch["local_adj"]
        next_local_adj = batch["next_local_adj"]
        actor_edge = batch["actor_edge"]
        next_actor_edge = batch["next_actor_edge"]
        coup_mask = batch["coup_mask"]

        next_act_mask = next_node_mask[:, : self.n_act]
        mon_mask = node_mask.index_select(dim=1, index=self.mon_idx_tensor)

        # ------------------------------------------------------------------
        # 1. Target policy smoothing & Critic targets
        # ------------------------------------------------------------------
        with torch.no_grad():
            next_a_clean = self._c_actor_tgt(next_obs, next_local_adj, next_actor_edge, next_act_mask)
            noise = torch.clamp(
                torch.randn_like(next_a_clean) * self.sigma_tgt,
                -self.c_noise,
                self.c_noise,
            )
            next_a = torch.clamp(next_a_clean + noise, -1.0, 1.0) * next_act_mask.unsqueeze(-1)

            # TD3 Economic target (bootstraps on 24h truncation because d_term == 0!)
            q1_tgt, q2_tgt = self._c_critic_r_tgt(next_state, next_a, next_z_edge, next_node_mask)
            q_min_tgt = torch.minimum(q1_tgt, q2_tgt)
            y_r = rewards + self.gamma * (1.0 - d_term) * q_min_tgt

            # Lower-bound truncated HJI distributional target (Section 2.3 Eq. 3)
            if self.use_lower_truncation:
                h_bar = torch.clamp(hazards, min=-self.delta_cap)  # [B, N_mon]
            else:
                h_bar = hazards

            z1_next, z2_next = self._c_critic_h_tgt(next_state, next_a, next_z_edge, next_node_mask)
            z_pess_next = torch.maximum(z1_next, z2_next)  # [B, N_mon, M]
            # Broadcast h_bar -> [B, N_mon, 1], d_term -> [B, 1, 1]
            h_bar_3d = h_bar.unsqueeze(-1)
            d_term_3d = d_term.unsqueeze(-1)
            cont_z = (1.0 - d_term_3d) * z_pess_next + d_term_3d * h_bar_3d
            y_z = (1.0 - self.gamma) * h_bar_3d + self.gamma * torch.maximum(h_bar_3d, cont_z)

        # ------------------------------------------------------------------
        # 2. Update Twin Economic Critic (Q_r1, Q_r2)
        # ------------------------------------------------------------------
        q1_pred, q2_pred = self._c_critic_r(state, actions_pi, z_edge, node_mask)
        loss_qr = F.huber_loss(q1_pred, y_r, delta=1.0) + F.huber_loss(q2_pred, y_r, delta=1.0)
        self.opt_critic_r.zero_grad(set_to_none=True)
        loss_qr.backward()
        nn.utils.clip_grad_norm_(self.critic_r.parameters(), self.grad_clip)
        self.opt_critic_r.step()

        # ------------------------------------------------------------------
        # 3. Update Twin Distributional Viability Critic (Z_h1, Z_h2)
        # ------------------------------------------------------------------
        z1_pred, z2_pred = self._c_critic_h(state, actions_pi, z_edge, node_mask)
        loss_zh = self._c_qhl(z1_pred, y_z, mon_mask) + self._c_qhl(
            z2_pred, y_z, mon_mask
        )
        self.opt_critic_h.zero_grad(set_to_none=True)
        loss_zh.backward()
        nn.utils.clip_grad_norm_(self.critic_h.parameters(), self.grad_clip)
        self.opt_critic_h.step()

        metrics: Dict[str, float] = {
            "loss_qr": float(loss_qr.item()),
            "loss_zh": float(loss_zh.item()),
            "q1_mean": float(q1_pred.mean().item()),
        }

        # ------------------------------------------------------------------
        # 4. Delayed Policy Update: Two-Step E-M Projection (or chain-rule ablation)
        # ------------------------------------------------------------------
        if self.total_updates % self.policy_delay == 0:
            act_mask = node_mask[:, : self.n_act]
            if self.use_em_projection:
                # E-step uses autograd.grad(..., a_leaf) and M-step never calls Critics,
                # so avoid toggling requires_grad_ on Critic parameters (prevents AOTAutograd guard churn).
                a_tgt, weights, estep_stats = self.compute_estep_targets(
                    obs=obs,
                    local_adj=local_adj,
                    actor_edge=actor_edge,
                    state=state,
                    z_edge=z_edge,
                    coup_mask=coup_mask,
                    node_mask=node_mask,
                )
                # M-step: K_m lightweight weighted MSE updates WITHOUT calling Critics!
                actor_loss_val = 0.0
                denom = act_mask.sum().clamp(min=1.0)
                for _ in range(self.k_m):
                    mu_pred = self._c_actor(obs, local_adj, actor_edge, act_mask)
                    sq_err = (mu_pred - a_tgt).pow(2).sum(dim=-1)  # [B, N_act]
                    loss_actor = (weights * sq_err).sum() / denom
                    self.opt_actor.zero_grad(set_to_none=True)
                    loss_actor.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
                    self.opt_actor.step()
                    actor_loss_val = float(loss_actor.item())
                metrics["loss_actor"] = actor_loss_val
                metrics.update(estep_stats)
            else:
                # Ablation #2: Single-step direct chain-rule backprop through Critics
                for p in self.critic_r.parameters():
                    p.requires_grad_(False)
                for p in self.critic_h.parameters():
                    p.requires_grad_(False)
                try:
                    mu_pred = self._c_actor(obs, local_adj, actor_edge, act_mask)
                    q_val = self._c_critic_r_q1(state, mu_pred, z_edge, node_mask).mean()
                    l_safe, b_cvar = self.compute_safety_potential_and_cvar(
                        state, mu_pred, z_edge, node_mask
                    )
                    loss_actor = -q_val + self.direct_lag_weight * (l_safe / float(state.shape[0]))
                    self.opt_actor.zero_grad(set_to_none=True)
                    loss_actor.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
                    self.opt_actor.step()
                    metrics["loss_actor"] = float(loss_actor.item())
                    metrics["b_cvar_max"] = float(b_cvar.max().item())
                finally:
                    for p in self.critic_r.parameters():
                        p.requires_grad_(True)
                    for p in self.critic_h.parameters():
                        p.requires_grad_(True)
            self._actor_updates += 1

            self._soft_update_targets()

        return metrics

    def state_dict(self) -> Dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic_r": self.critic_r.state_dict(),
            "critic_h": self.critic_h.state_dict(),
            "actor_tgt": self.actor_tgt.state_dict(),
            "critic_r_tgt": self.critic_r_tgt.state_dict(),
            "critic_h_tgt": self.critic_h_tgt.state_dict(),
            "opt_actor": self.opt_actor.state_dict(),
            "opt_critic_r": self.opt_critic_r.state_dict(),
            "opt_critic_h": self.opt_critic_h.state_dict(),
            "total_updates": self.total_updates,
        }

    def load_state_dict(self, ckpt: Dict[str, Any]) -> None:
        self.actor.load_state_dict(ckpt["actor"])
        self.critic_r.load_state_dict(ckpt["critic_r"])
        self.critic_h.load_state_dict(ckpt["critic_h"])
        self.actor_tgt.load_state_dict(ckpt["actor_tgt"])
        self.critic_r_tgt.load_state_dict(ckpt["critic_r_tgt"])
        self.critic_h_tgt.load_state_dict(ckpt["critic_h_tgt"])
        self.opt_actor.load_state_dict(ckpt["opt_actor"])
        self.opt_critic_r.load_state_dict(ckpt["opt_critic_r"])
        self.opt_critic_h.load_state_dict(ckpt["opt_critic_h"])
        self.total_updates = int(ckpt.get("total_updates", 0))
        self._cpu_actor_synced_step = -1
