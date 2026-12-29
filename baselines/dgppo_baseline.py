"""Authentic PyTorch port of DGPPO (ICLR 2025) adapted from `dgppo-main/dgppo/algo/dgppo.py`.

Faithfully reproduces original DGPPO's core mechanisms on the ADN-MARL benchmark:
  1. On-policy PPO with GNN policy (no Z_red physical impedance attention bias).
  2. Centralized plain-GNN economic state value critic V_l(s) + local 1-layer plain-GNN
     point-estimate HJI constraint value net V_h(o_loc) (`use_global_info=False`, L2 loss,
     un-truncated Dec-EFOCP HJI GAE without distributional quantiles or -delta_cap).
  3. Discrete-time CBF derivative advantage with discontinuous hard switching:
       cbf_deriv = (V_h(t+1) - V_h(t)) / dt + alpha_cbf * V_h(t)
       A_cbf     = relu(cbf_deriv + cbf_eps)
       A_merged  = where(cbf_deriv <= 0, A_r_norm, 0) - w_cbf(step) * A_cbf
     with DGPPO's piecewise constant 2x schedule at 50% and 75% of total training steps.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.impedance_gat import ImpedanceBiasedGATLayer
from ..models.local_actor import LocalGraphActor


class _PlainCentralValueNet(nn.Module):
    """Plain 2-layer GAT reward value critic V_l(s) -> [B, 1] (no impedance bias)."""

    def __init__(self, state_dim: int = 20, edge_dim: int = 18, hidden_dim: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gnn1 = ImpedanceBiasedGATLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=4)
        self.gnn2 = ImpedanceBiasedGATLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=4)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, z_edge: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        h = self.enc(state) * node_mask.unsqueeze(-1)
        h = self.gnn1(h, z_edge, node_mask, use_impedance_bias=False)
        h = self.gnn2(h, z_edge, node_mask, use_impedance_bias=False)
        denom = node_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return self.head((h * node_mask.unsqueeze(-1)).sum(dim=1) / denom)


class _LocalPointHJIValueNet(nn.Module):
    """DGPPO 1-layer local GNN point-estimate constraint value net V_h(o_loc) -> [B, N_act]."""

    def __init__(self, obs_dim: int = 23, hidden_dim: int = 64) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        obs: torch.Tensor,
        local_adj: torch.Tensor,
        act_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_act, d = obs.shape[0], obs.shape[1], self.enc[0].out_features
        h = self.enc(obs) * act_mask.unsqueeze(-1)
        logits = torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) / (d ** 0.5)
        valid = (local_adj > 0.5) & (act_mask.unsqueeze(1) > 0.5)
        eye = torch.eye(n_act, device=obs.device, dtype=torch.bool).unsqueeze(0)
        logits = logits.masked_fill(~(valid | eye), -1e9)
        attn = torch.softmax(logits, dim=-1)
        agg = torch.bmm(attn, self.v_proj(h))
        out = self.head(torch.cat([h, agg], dim=-1)).squeeze(-1)
        return out * act_mask


def compute_dec_efocp_hji_gae(
    h_seq: np.ndarray,
    vh_seq: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> np.ndarray:
    """Exact port of `compute_dec_ocp_gae` in `dgppo-main/dgppo/algo/utils.py`.

    Args:
        h_seq:  [T, N_act] instantaneous per-agent hazard values (un-truncated)
        vh_seq: [T + 1, N_act] predicted V_h values
        dones:  [T] terminal flags
    Returns:
        qh_targ: [T, N_act] Dec-EFOCP HJI GAE target values
    """
    T, n_a = h_seq.shape
    qh = np.zeros((T, n_a), dtype=np.float32)
    next_gae_val = vh_seq[T].copy()
    for t in reversed(range(T)):
        nonterm = 1.0 - float(dones[t])
        # Bootstrap mix: (1 - lambda) * V_h(t+1) + lambda * Q_h(t+1)
        boot = nonterm * ((1.0 - gae_lambda) * vh_seq[t + 1] + gae_lambda * next_gae_val) + (
            1.0 - nonterm
        ) * h_seq[t]
        q_t = (1.0 - gamma) * h_seq[t] + gamma * np.maximum(h_seq[t], boot)
        qh[t] = q_t
        next_gae_val = q_t
    return qh


class DGPPOAgent:
    """Original DGPPO (ICLR 2025) baseline controller & learner."""

    def __init__(
        self,
        n_act: int,
        cfg: Dict[str, Any],
        total_train_episodes: int = 300,
        device: torch.device | str = "cuda",
    ) -> None:
        self.n_act = int(n_act)
        self.device = torch.device(device)
        self.gamma = float(cfg.get("gamma", 0.99))
        self.gae_lambda = float(cfg.get("gae_lambda", 0.95))
        self.clip_eps = float(cfg.get("clip_eps", 0.25))
        self.epoch_ppo = int(cfg.get("epoch_ppo", 2))
        self.coef_ent = float(cfg.get("coef_ent", 1e-2))
        self.max_grad_norm = float(cfg.get("max_grad_norm", 2.0))

        # Original DGPPO CBF hyperparameters (`dgppo.py` lines 48-70)
        self.dt_cbf = float(cfg.get("dt_cbf", 0.25))  # 15 min = 0.25 h
        self.alpha_cbf = float(cfg.get("alpha_cbf", 2.0))
        self.cbf_eps = float(cfg.get("cbf_eps", 1e-2))
        self.cbf_weight_init = float(cfg.get("cbf_weight", 1.0))
        self.cbf_schedule = bool(cfg.get("cbf_schedule", True))
        self.total_train_episodes = max(1, int(total_train_episodes))
        self.episodes_seen = 0

        hidden_dim = int(cfg.get("hidden_dim", 128))
        # Plain local actor (zero physical impedance edge bias: pass zeroed actor_edge)
        self.actor_mean = LocalGraphActor(hidden_dim=hidden_dim).to(self.device)
        self.log_std = nn.Parameter(torch.full((1, 1, 2), -0.7, device=self.device))
        self.vl_net = _PlainCentralValueNet(hidden_dim=hidden_dim).to(self.device)
        self.vh_net = _LocalPointHJIValueNet(hidden_dim=64).to(self.device)

        self.opt_actor = torch.optim.Adam(
            list(self.actor_mean.parameters()) + [self.log_std],
            lr=float(cfg.get("lr_actor", 3e-4)),
        )
        self.opt_vl = torch.optim.Adam(self.vl_net.parameters(), lr=float(cfg.get("lr_Vl", 1e-3)))
        self.opt_vh = torch.optim.Adam(self.vh_net.parameters(), lr=float(cfg.get("lr_Vh", 1e-3)))

    def _current_cbf_weight(self) -> float:
        if not self.cbf_schedule:
            return self.cbf_weight_init
        prog = float(self.episodes_seen) / float(self.total_train_episodes)
        if prog >= 0.75:
            return self.cbf_weight_init * 4.0
        if prog >= 0.50:
            return self.cbf_weight_init * 2.0
        return self.cbf_weight_init

    @torch.no_grad()
    def select_action(
        self,
        obs_dict: Dict[str, np.ndarray],
        deterministic: bool = True,
    ) -> np.ndarray:
        obs = torch.as_tensor(obs_dict["obs_actor"], dtype=torch.float32, device=self.device)
        ladj = torch.as_tensor(obs_dict["local_adj"], dtype=torch.float32, device=self.device)
        # Original DGPPO has no Z_red electrical impedance edge prior
        zero_edge = torch.zeros_like(
            torch.as_tensor(obs_dict["actor_edge"], dtype=torch.float32, device=self.device)
        )
        amask = torch.as_tensor(obs_dict["node_mask"][: self.n_act], dtype=torch.float32, device=self.device)
        mean = self.actor_mean(obs, ladj, zero_edge, amask)
        if deterministic:
            act = mean
        else:
            std = self.log_std.squeeze(0).exp().clamp(0.05, 0.6)
            act = torch.clamp(mean + std * torch.randn_like(mean), -1.0, 1.0)
        return act.cpu().numpy() * obs_dict["node_mask"][: self.n_act, None]

    def sample_rollout_step(
        self,
        obs_dict: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        with torch.no_grad():
            obs = torch.as_tensor(obs_dict["obs_actor"], dtype=torch.float32, device=self.device).unsqueeze(0)
            ladj = torch.as_tensor(obs_dict["local_adj"], dtype=torch.float32, device=self.device).unsqueeze(0)
            zero_edge = torch.zeros(
                (1, self.n_act, self.n_act, 18), dtype=torch.float32, device=self.device
            )
            nmask = torch.as_tensor(obs_dict["node_mask"], dtype=torch.float32, device=self.device).unsqueeze(0)
            amask = nmask[:, : self.n_act]
            state = torch.as_tensor(obs_dict["state_critic"], dtype=torch.float32, device=self.device).unsqueeze(0)
            zedge = torch.zeros_like(
                torch.as_tensor(obs_dict["z_edge"], dtype=torch.float32, device=self.device).unsqueeze(0)
            )

            mean = self.actor_mean(obs, ladj, zero_edge, amask)
            std = self.log_std.exp().clamp(0.05, 0.6)
            dist = torch.distributions.Normal(mean, std)
            act = torch.clamp(dist.sample(), -1.0, 1.0)
            # Per-agent log_prob: [N_act]
            logp_a = dist.log_prob(act).sum(dim=-1).squeeze(0).cpu().numpy()

            vl = float(self.vl_net(state, zedge, nmask).item())
            vh = self.vh_net(obs, ladj, amask).squeeze(0).cpu().numpy()  # [N_act]

        return act.squeeze(0).cpu().numpy(), logp_a, vl, vh

    def update_from_episode(
        self,
        traj: List[Dict[str, Any]],
        last_obs_dict: Dict[str, np.ndarray],
    ) -> Dict[str, float]:
        self.episodes_seen += 1
        T = len(traj)

        with torch.no_grad():
            obs_f = torch.as_tensor(last_obs_dict["obs_actor"], dtype=torch.float32, device=self.device).unsqueeze(0)
            ladj_f = torch.as_tensor(last_obs_dict["local_adj"], dtype=torch.float32, device=self.device).unsqueeze(0)
            nmask_f = torch.as_tensor(last_obs_dict["node_mask"], dtype=torch.float32, device=self.device).unsqueeze(0)
            state_f = torch.as_tensor(last_obs_dict["state_critic"], dtype=torch.float32, device=self.device).unsqueeze(0)
            zedge_f = torch.zeros_like(
                torch.as_tensor(last_obs_dict["z_edge"], dtype=torch.float32, device=self.device).unsqueeze(0)
            )
            vl_last = float(self.vl_net(state_f, zedge_f, nmask_f).item())
            vh_last = self.vh_net(obs_f, ladj_f, nmask_f[:, : self.n_act]).squeeze(0).cpu().numpy()

        rewards = np.array([x["reward"] for x in traj], dtype=np.float32)
        dones = np.array([x["d_term"] for x in traj], dtype=np.float32)
        vls = np.array([x["vl"] for x in traj] + [vl_last], dtype=np.float32)

        # Agent-coupled instantaneous hazard: assign max(local h_i, global transformer h_{0_tr})
        h_seq = np.stack([x["h_agent"] for x in traj], axis=0).astype(np.float32)  # [T, N_act]
        vhs = np.vstack([np.stack([x["vh"] for x in traj], axis=0), vh_last[None, :]]).astype(np.float32)

        # 1. Economic GAE (reward maximization)
        adv_r = np.zeros(T, dtype=np.float32)
        gae_l = 0.0
        for t in reversed(range(T)):
            nonterm = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * nonterm * vls[t + 1] - vls[t]
            gae_l = delta + self.gamma * self.gae_lambda * nonterm * gae_l
            adv_r[t] = gae_l
        ret_r = adv_r + vls[:-1]
        adv_r_norm = (adv_r - adv_r.mean()) / (adv_r.std() + 1e-8)
        adv_r_ta = np.repeat(adv_r_norm[:, None], self.n_act, axis=1)  # [T, N_act]

        # 2. Dec-EFOCP HJI GAE target for V_h (`dgppo.py` lines 236-241)
        qh_targ = compute_dec_efocp_hji_gae(h_seq, vhs, dones, self.gamma, self.gae_lambda)

        # 3. Discrete-time CBF derivative & hard switching advantage (`dgppo.py` lines 248-260)
        cbf_deriv = (vhs[1:] - vhs[:-1]) / self.dt_cbf + self.alpha_cbf * vhs[:-1]  # [T, N_act]
        a_cbf = np.maximum(cbf_deriv + self.cbf_eps, 0.0)
        is_safe = cbf_deriv <= 0.0
        w_cbf = self._current_cbf_weight()
        # Positive advantage maximizes reward when safe and penalizes A_cbf when unsafe
        adv_merged = np.where(is_safe, adv_r_ta, 0.0) - w_cbf * a_cbf  # [T, N_act]

        obs_t = torch.as_tensor(np.stack([x["obs_actor"] for x in traj]), device=self.device)
        ladj_t = torch.as_tensor(np.stack([x["local_adj"] for x in traj]), device=self.device)
        zero_ae = torch.zeros((T, self.n_act, self.n_act, 18), dtype=torch.float32, device=self.device)
        state_t = torch.as_tensor(np.stack([x["state_critic"] for x in traj]), device=self.device)
        zero_ze = torch.zeros_like(
            torch.as_tensor(np.stack([x["z_edge"] for x in traj]), device=self.device)
        )
        nmask_t = torch.as_tensor(np.stack([x["node_mask"] for x in traj]), device=self.device)
        amask_t = nmask_t[:, : self.n_act]
        acts_t = torch.as_tensor(np.stack([x["action"] for x in traj]), device=self.device)
        old_logp_t = torch.as_tensor(np.stack([x["logp_a"] for x in traj]), device=self.device)  # [T, N_act]
        adv_t = torch.as_tensor(adv_merged, dtype=torch.float32, device=self.device)
        ret_r_t = torch.as_tensor(ret_r, dtype=torch.float32, device=self.device).unsqueeze(-1)
        qh_t = torch.as_tensor(qh_targ, dtype=torch.float32, device=self.device)

        loss_pi_val, loss_vl_val, loss_vh_val = 0.0, 0.0, 0.0
        for _ in range(self.epoch_ppo):
            mean = self.actor_mean(obs_t, ladj_t, zero_ae, amask_t)
            std = self.log_std.exp().clamp(0.05, 0.6)
            dist = torch.distributions.Normal(mean, std)
            logp_a = dist.log_prob(acts_t).sum(dim=-1)  # [T, N_act]
            ratio = torch.exp(torch.clamp(logp_a - old_logp_t, -10.0, 10.0))
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
            denom = amask_t.sum().clamp(min=1.0)
            loss_pi = -(torch.minimum(surr1, surr2) * amask_t).sum() / denom - self.coef_ent * dist.entropy().mean()

            self.opt_actor.zero_grad(set_to_none=True)
            loss_pi.backward()
            nn.utils.clip_grad_norm_(self.actor_mean.parameters(), self.max_grad_norm)
            self.opt_actor.step()

            vl_pred = self.vl_net(state_t, zero_ze, nmask_t)
            loss_vl = F.mse_loss(vl_pred, ret_r_t)
            self.opt_vl.zero_grad(set_to_none=True)
            loss_vl.backward()
            nn.utils.clip_grad_norm_(self.vl_net.parameters(), self.max_grad_norm)
            self.opt_vl.step()

            vh_pred = self.vh_net(obs_t, ladj_t, amask_t)
            loss_vh = ((vh_pred - qh_t).pow(2) * amask_t).sum() / denom
            self.opt_vh.zero_grad(set_to_none=True)
            loss_vh.backward()
            nn.utils.clip_grad_norm_(self.vh_net.parameters(), self.max_grad_norm)
            self.opt_vh.step()

            loss_pi_val = float(loss_pi.item())
            loss_vl_val = float(loss_vl.item())
            loss_vh_val = float(loss_vh.item())

        return {
            "loss_actor": loss_pi_val,
            "loss_vl": loss_vl_val,
            "loss_vh": loss_vh_val,
            "safe_frac": float(np.mean(is_safe)),
            "cbf_weight": w_cbf,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "actor_mean": self.actor_mean.state_dict(),
            "log_std": self.log_std.detach().cpu(),
            "vl_net": self.vl_net.state_dict(),
            "vh_net": self.vh_net.state_dict(),
            "episodes_seen": self.episodes_seen,
        }

    def load_state_dict(self, ckpt: Dict[str, Any]) -> None:
        self.actor_mean.load_state_dict(ckpt["actor_mean"])
        with torch.no_grad():
            self.log_std.copy_(ckpt["log_std"].to(self.device))
        self.vl_net.load_state_dict(ckpt["vl_net"])
        self.vh_net.load_state_dict(ckpt["vh_net"])
        self.episodes_seen = int(ckpt.get("episodes_seen", 0))
