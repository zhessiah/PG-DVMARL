"""Single-Step Physical Safety Layer MARL Baseline (TD3 + Exact Global Z_red Single-Step SOCP).

Implements Section 4 baseline: '单步物理投影 Safety Layer（配精确 Z_red）'.
Trains decentralized LocalGraphActor + TwinEconomicCritic to maximize discounted economic
return, relying purely on a single-step exact Z_red physical projection layer without a
long-horizon distributional HJI viability Critic (exposing inter-temporal SoC/thermal myopia).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Sequence, Tuple
import cvxpy as cp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ac_opf_oracle import compute_full_cross_sensitivities, physical_pq_to_normalized_action
from ..envs.adn_marl_env import ActiveDistributionNetworkEnv
from ..models.impedance_gat import TwinEconomicCritic
from ..models.local_actor import LocalGraphActor


class SingleStepGlobalZRedShield:
    """Single-step exact global Z_red multi-node voltage & transformer SOCP safety layer."""

    def __init__(self, env: ActiveDistributionNetworkEnv | None = None) -> None:
        self._cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]] = {}
        if env is not None:
            self._ensure_env_cached(env)

    def _ensure_env_cached(self, env: ActiveDistributionNetworkEnv) -> None:
        for tid, cache_obj in env.topo_caches.items():
            key = (id(cache_obj), tid)
            if key not in self._cache:
                sp_f, sq_f, pm = compute_full_cross_sensitivities(env, topo_id=tid)
                abp = [(j, ph) for j in range(pm.shape[0]) for ph in range(3) if pm[j, ph]]
                sp_m = np.array([sp_f[j, ph, :] for (j, ph) in abp], dtype=np.float64)
                sq_m = np.array([sq_f[j, ph, :] for (j, ph) in abp], dtype=np.float64)
                self._cache[key] = (sp_m, sq_m, abp)

    def project_single_step(
        self,
        env: ActiveDistributionNetworkEnv,
        a_raw: np.ndarray,
    ) -> np.ndarray:
        """Project single-step action onto global Z_red 1-step voltage & apparent power constraints."""
        tid = env.current_topo_id
        key = (id(env.topo_caches[tid]), tid)
        if key not in self._cache:
            self._ensure_env_cached(env)
        sp_mat, sq_mat, active_bus_ph = self._cache[key]
        n_act = env.n_act
        act_mask = env.node_mask_u[:n_act] > 0.5
        t_idx = min(env.t_step, env.horizon - 1)
        p_pv_av = env._get_current_pv_avail(t_idx)
        p_min, p_max, _, _ = env.der_bank.compute_power_bounds(p_pv_av, active_mask=act_mask)
        p_pi, q_pi = env.der_bank.map_normalized_action(a_raw, p_min, p_max, active_mask=act_mask)
        s_max = env.der_bank.s_max

        vm = env.last_meas["v_mag_u"]
        v_prev_vec = np.array([vm[j, ph] for (j, ph) in active_bus_ph], dtype=np.float64)
        p_prev = env.p_net_prev_act + env.p_load_u[:n_act]
        q_prev = env.q_net_prev_act + env.q_load_u[:n_act]
        v0_vec = v_prev_vec - sp_mat @ p_prev - sq_mat @ q_prev

        v_check = v0_vec + sp_mat @ p_pi + sq_mat @ q_pi
        v_hi = env.v_max - env.eps_sh
        v_lo = env.v_min + env.eps_sh
        if np.all((v_check >= v_lo) & (v_check <= v_hi)):
            return a_raw

        p_var = cp.Variable(n_act)
        q_var = cp.Variable(n_act)
        xi = cp.Variable(len(v0_vec), nonneg=True)
        cons = [
            p_var >= p_min,
            p_var <= p_max,
            cp.SOC(s_max, cp.vstack([p_var, q_var]), axis=0),
            v0_vec + sp_mat @ p_var + sq_mat @ q_var <= v_hi + xi,
            v0_vec + sp_mat @ p_var + sq_mat @ q_var >= v_lo - xi,
        ]
        obj = 0.5 * (cp.sum_squares(p_var - p_pi) + cp.sum_squares(q_var - q_pi)) + 1e6 * cp.sum(xi)
        prob = cp.Problem(cp.Minimize(obj), cons)
        try:
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-6, tol_gap_rel=1e-6)
        except Exception:
            try:
                prob.solve(solver=cp.SCS, eps=1e-4, max_iters=2500)
            except Exception:
                return a_raw

        if p_var.value is None or q_var.value is None:
            return a_raw
        return physical_pq_to_normalized_action(
            env,
            np.asarray(p_var.value, dtype=np.float64),
            np.asarray(q_var.value, dtype=np.float64),
            p_min,
            p_max,
        )


class SingleStepSafetyLayerAgent:
    """Myopic Economic TD3 MARL Agent paired with SingleStepGlobalZRedShield."""

    def __init__(
        self,
        n_act: int,
        n_u: int,
        act_idx: Sequence[int],
        cfg: Dict[str, Any],
        device: torch.device | str = "cuda",
    ) -> None:
        self.n_act = int(n_act)
        self.n_u = int(n_u)
        self.device = torch.device(device)
        self.gamma = float(cfg.get("gamma", 0.99))
        self.tau_polyak = float(cfg.get("tau_polyak", 5e-3))
        self.policy_delay = int(cfg.get("policy_delay", 2))
        self.grad_clip = float(cfg.get("grad_clip", 1.0))
        self.sigma_tgt = float(cfg.get("sigma_tgt", 0.10))
        self.c_noise = float(cfg.get("c_noise", 0.20))

        hidden_dim = int(cfg.get("hidden_dim", 128))
        num_heads = int(cfg.get("num_heads", 4))

        self.actor = LocalGraphActor(hidden_dim=hidden_dim, num_heads=num_heads).to(
            self.device, dtype=torch.float32
        )
        self.critic_r = TwinEconomicCritic(
            n_u=self.n_u,
            act_idx=act_idx,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            use_impedance_bias=True,
        ).to(self.device, dtype=torch.float32)

        self.actor_tgt = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_r_tgt = copy.deepcopy(self.critic_r).requires_grad_(False)

        use_cuda = self.device.type == "cuda"
        if use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.opt_actor = torch.optim.AdamW(
            self.actor.parameters(),
            lr=float(cfg.get("lr_actor", 2e-4)),
            weight_decay=1e-4,
            fused=use_cuda,
        )
        self.opt_critic_r = torch.optim.AdamW(
            self.critic_r.parameters(),
            lr=float(cfg.get("lr_critic", 3e-4)),
            weight_decay=1e-4,
            fused=use_cuda,
        )
        self.total_updates = 0

    @torch.no_grad()
    def select_raw_action(
        self,
        obs_dict: Dict[str, np.ndarray],
        explore_noise: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        obs = torch.as_tensor(obs_dict["obs_actor"], dtype=torch.float32, device=self.device)
        ladj = torch.as_tensor(obs_dict["local_adj"], dtype=torch.float32, device=self.device)
        aedge = torch.as_tensor(obs_dict["actor_edge"], dtype=torch.float32, device=self.device)
        amask = torch.as_tensor(obs_dict["node_mask"][: self.n_act], dtype=torch.float32, device=self.device)
        act = self.actor(obs, ladj, aedge, amask).cpu().numpy()
        if explore_noise > 0.0:
            eps = (
                rng.normal(0.0, explore_noise, size=act.shape)
                if rng is not None
                else np.random.normal(0.0, explore_noise, size=act.shape)
            )
            act = np.clip(act + eps.astype(np.float32), -1.0, 1.0)
        return act * obs_dict["node_mask"][: self.n_act, None]

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.total_updates += 1
        obs, next_obs = batch["obs"], batch["next_obs"]
        state, next_state = batch["state"], batch["next_state"]
        actions_pi = batch["actions_pi"]
        rewards, d_term = batch["rewards"], batch["d_term"]
        node_mask, next_node_mask = batch["node_mask"], batch["next_node_mask"]
        z_edge, next_z_edge = batch["z_edge"], batch["next_z_edge"]
        local_adj, next_local_adj = batch["local_adj"], batch["next_local_adj"]
        actor_edge, next_actor_edge = batch["actor_edge"], batch["next_actor_edge"]

        next_act_mask = next_node_mask[:, : self.n_act]
        with torch.no_grad():
            na = self.actor_tgt(next_obs, next_local_adj, next_actor_edge, next_act_mask)
            noise = torch.clamp(torch.randn_like(na) * self.sigma_tgt, -self.c_noise, self.c_noise)
            na = torch.clamp(na + noise, -1.0, 1.0) * next_act_mask.unsqueeze(-1)
            q1_t, q2_t = self.critic_r_tgt(next_state, na, next_z_edge, next_node_mask)
            y_r = rewards + self.gamma * (1.0 - d_term) * torch.minimum(q1_t, q2_t)

        q1_p, q2_p = self.critic_r(state, actions_pi, z_edge, node_mask)
        loss_qr = F.huber_loss(q1_p, y_r) + F.huber_loss(q2_p, y_r)
        self.opt_critic_r.zero_grad(set_to_none=True)
        loss_qr.backward()
        nn.utils.clip_grad_norm_(self.critic_r.parameters(), self.grad_clip)
        self.opt_critic_r.step()

        metrics = {"loss_qr": float(loss_qr.item())}
        if self.total_updates % self.policy_delay == 0:
            act_mask = node_mask[:, : self.n_act]
            mu = self.actor(obs, local_adj, actor_edge, act_mask)
            loss_actor = -self.critic_r.q1(state, mu, z_edge, node_mask).mean()
            self.opt_actor.zero_grad(set_to_none=True)
            loss_actor.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
            self.opt_actor.step()
            metrics["loss_actor"] = float(loss_actor.item())

            with torch.no_grad():
                for src, tgt in ((self.actor, self.actor_tgt), (self.critic_r, self.critic_r_tgt)):
                    for p, pt in zip(src.parameters(), tgt.parameters()):
                        pt.data.mul_(1.0 - self.tau_polyak).add_(p.data, alpha=self.tau_polyak)
        return metrics

    def state_dict(self) -> Dict[str, Any]:
        return {"actor": self.actor.state_dict(), "critic_r": self.critic_r.state_dict()}

    def load_state_dict(self, ckpt: Dict[str, Any]) -> None:
        self.actor.load_state_dict(ckpt["actor"])
        self.critic_r.load_state_dict(ckpt["critic_r"])
