"""MAPPO-Lagrangian Baseline (CTDE On-Policy PPO with Dual Cost Multiplier Update).

Implements Section 4 baseline: 'MAPPO-Lagrangian'.
  - Decentralized Gaussian policy over [-1, 1]^2 using LocalGraphActor mean + learnable log_std
  - Centralized GAT Value Critic V_r(s) and Cost Value Critic V_c(s)
  - GAE(gamma, gae_lambda) for reward & instantaneous max violation cost c_t = max_j relu(h_j)
  - Dual ascent on Lagrange multiplier lambda_lag >= 0 enforcing E[sum c_t] <= cost_limit.
"""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.impedance_gat import ImpedanceBiasedGATLayer
from ..models.local_actor import LocalGraphActor


class _CentralizedStateValueNet(nn.Module):
    """Centralized GAT state value network V(s) -> [B, 1]."""

    def __init__(self, state_dim: int = 20, edge_dim: int = 18, hidden_dim: int = 128) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gat1 = ImpedanceBiasedGATLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=4)
        self.gat2 = ImpedanceBiasedGATLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=4)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, z_edge: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        h = self.enc(state) * node_mask.unsqueeze(-1)
        h = self.gat1(h, z_edge, node_mask, use_impedance_bias=False)
        h = self.gat2(h, z_edge, node_mask, use_impedance_bias=False)
        denom = node_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h * node_mask.unsqueeze(-1)).sum(dim=1) / denom
        return self.head(pooled)


class MAPPOLagrangianAgent:
    """CTDE Multi-Agent PPO-Lagrangian baseline."""

    def __init__(
        self,
        n_act: int,
        cfg: Dict[str, Any],
        device: torch.device | str = "cuda",
    ) -> None:
        self.n_act = int(n_act)
        self.device = torch.device(device)
        self.gamma = float(cfg.get("gamma", 0.99))
        self.gae_lambda = float(cfg.get("gae_lambda", 0.95))
        self.clip_eps = float(cfg.get("clip_eps", 0.20))
        self.ppo_epochs = int(cfg.get("ppo_epochs", 5))
        self.entropy_coef = float(cfg.get("entropy_coef", 0.005))
        self.cost_limit = float(cfg.get("cost_limit", 0.02))
        self.lr_lag = float(cfg.get("lr_lag", 0.05))
        self.lambda_lag = float(cfg.get("lambda_lag_init", 0.5))
        self.lambda_max = float(cfg.get("lambda_max", 50.0))

        hidden_dim = int(cfg.get("hidden_dim", 128))
        self.actor_mean = LocalGraphActor(hidden_dim=hidden_dim).to(self.device)
        self.log_std = nn.Parameter(torch.full((1, 1, 2), -0.8, device=self.device))
        self.v_r = _CentralizedStateValueNet(hidden_dim=hidden_dim).to(self.device)
        self.v_c = _CentralizedStateValueNet(hidden_dim=hidden_dim).to(self.device)

        self.opt_actor = torch.optim.Adam(
            list(self.actor_mean.parameters()) + [self.log_std],
            lr=float(cfg.get("lr_actor", 3e-4)),
        )
        self.opt_critic = torch.optim.Adam(
            list(self.v_r.parameters()) + list(self.v_c.parameters()),
            lr=float(cfg.get("lr_critic", 5e-4)),
        )

    @torch.no_grad()
    def select_action(
        self,
        obs_dict: Dict[str, np.ndarray],
        deterministic: bool = True,
    ) -> np.ndarray:
        obs = torch.as_tensor(obs_dict["obs_actor"], dtype=torch.float32, device=self.device)
        ladj = torch.as_tensor(obs_dict["local_adj"], dtype=torch.float32, device=self.device)
        aedge = torch.as_tensor(obs_dict["actor_edge"], dtype=torch.float32, device=self.device)
        amask = torch.as_tensor(obs_dict["node_mask"][: self.n_act], dtype=torch.float32, device=self.device)
        mean = self.actor_mean(obs, ladj, aedge, amask)
        if deterministic:
            act = mean
        else:
            std = self.log_std.squeeze(0).exp().clamp(0.05, 0.6)
            act = torch.clamp(mean + std * torch.randn_like(mean), -1.0, 1.0)
        return (act.cpu().numpy()) * obs_dict["node_mask"][: self.n_act, None]

    def sample_rollout_step(
        self, obs_dict: Dict[str, np.ndarray]
    ) -> tuple[np.ndarray, float, float, float]:
        with torch.no_grad():
            obs = torch.as_tensor(obs_dict["obs_actor"], dtype=torch.float32, device=self.device).unsqueeze(0)
            ladj = torch.as_tensor(obs_dict["local_adj"], dtype=torch.float32, device=self.device).unsqueeze(0)
            aedge = torch.as_tensor(obs_dict["actor_edge"], dtype=torch.float32, device=self.device).unsqueeze(0)
            nmask = torch.as_tensor(obs_dict["node_mask"], dtype=torch.float32, device=self.device).unsqueeze(0)
            amask = nmask[:, : self.n_act]
            state = torch.as_tensor(obs_dict["state_critic"], dtype=torch.float32, device=self.device).unsqueeze(0)
            zedge = torch.as_tensor(obs_dict["z_edge"], dtype=torch.float32, device=self.device).unsqueeze(0)

            mean = self.actor_mean(obs, ladj, aedge, amask)
            std = self.log_std.exp().clamp(0.05, 0.6)
            dist = torch.distributions.Normal(mean, std)
            raw_a = dist.sample()
            act = torch.clamp(raw_a, -1.0, 1.0)
            logp = (dist.log_prob(act).sum(dim=-1) * amask).sum(dim=-1) / amask.sum(dim=-1).clamp(min=1.0)

            vr = self.v_r(state, zedge, nmask).item()
            vc = self.v_c(state, zedge, nmask).item()

        return act.squeeze(0).cpu().numpy(), float(logp.item()), float(vr), float(vc)

    def update_from_episode(
        self,
        traj: List[Dict[str, Any]],
        last_obs_dict: Dict[str, np.ndarray] | None = None,
    ) -> Dict[str, float]:
        T = len(traj)
        vr_last = 0.0
        vc_last = 0.0
        if last_obs_dict is not None:
            with torch.no_grad():
                nmask_f = torch.as_tensor(last_obs_dict["node_mask"], dtype=torch.float32, device=self.device).unsqueeze(0)
                state_f = torch.as_tensor(last_obs_dict["state_critic"], dtype=torch.float32, device=self.device).unsqueeze(0)
                zedge_f = torch.as_tensor(last_obs_dict["z_edge"], dtype=torch.float32, device=self.device).unsqueeze(0)
                vr_last = float(self.v_r(state_f, zedge_f, nmask_f).item())
                vc_last = float(self.v_c(state_f, zedge_f, nmask_f).item())

        rewards = np.array([x["reward"] for x in traj], dtype=np.float32)
        costs = np.array([x["cost"] for x in traj], dtype=np.float32)
        vrs = np.array([x["vr"] for x in traj] + [vr_last], dtype=np.float32)
        vcs = np.array([x["vc"] for x in traj] + [vc_last], dtype=np.float32)
        dones = np.array([x["d_term"] for x in traj], dtype=np.float32)

        adv_r = np.zeros(T, dtype=np.float32)
        adv_c = np.zeros(T, dtype=np.float32)
        gae_r, gae_c = 0.0, 0.0
        for t in reversed(range(T)):
            nonterm = 1.0 - dones[t]
            dr = rewards[t] + self.gamma * nonterm * vrs[t + 1] - vrs[t]
            dc = costs[t] + self.gamma * nonterm * vcs[t + 1] - vcs[t]
            gae_r = dr + self.gamma * self.gae_lambda * nonterm * gae_r
            gae_c = dc + self.gamma * self.gae_lambda * nonterm * gae_c
            adv_r[t] = gae_r
            adv_c[t] = gae_c

        ret_r = adv_r + vrs[:-1]
        ret_c = adv_c + vcs[:-1]

        obs = torch.as_tensor(np.stack([x["obs_actor"] for x in traj]), device=self.device)
        ladj = torch.as_tensor(np.stack([x["local_adj"] for x in traj]), device=self.device)
        aedge = torch.as_tensor(np.stack([x["actor_edge"] for x in traj]), device=self.device)
        state = torch.as_tensor(np.stack([x["state_critic"] for x in traj]), device=self.device)
        zedge = torch.as_tensor(np.stack([x["z_edge"] for x in traj]), device=self.device)
        nmask = torch.as_tensor(np.stack([x["node_mask"] for x in traj]), device=self.device)
        amask = nmask[:, : self.n_act]
        acts = torch.as_tensor(np.stack([x["action"] for x in traj]), device=self.device)
        old_logp = torch.as_tensor(np.array([x["logp"] for x in traj], dtype=np.float32), device=self.device)

        adv_r_t = torch.as_tensor((adv_r - adv_r.mean()) / (adv_r.std() + 1e-8), device=self.device)
        adv_c_t = torch.as_tensor(adv_c - adv_c.mean(), device=self.device)
        comb_adv = (adv_r_t - self.lambda_lag * adv_c_t) / (1.0 + self.lambda_lag)

        ret_r_t = torch.as_tensor(ret_r, device=self.device).unsqueeze(-1)
        ret_c_t = torch.as_tensor(ret_c, device=self.device).unsqueeze(-1)

        loss_pi_val, loss_v_val = 0.0, 0.0
        for _ in range(self.ppo_epochs):
            mean = self.actor_mean(obs, ladj, aedge, amask)
            std = self.log_std.exp().clamp(0.05, 0.6)
            dist = torch.distributions.Normal(mean, std)
            logp = (dist.log_prob(acts).sum(dim=-1) * amask).sum(dim=-1) / amask.sum(dim=-1).clamp(min=1.0)
            ent = dist.entropy().mean()

            ratio = torch.exp(torch.clamp(logp - old_logp, -10.0, 10.0))
            surr1 = ratio * comb_adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * comb_adv
            loss_pi = -torch.minimum(surr1, surr2).mean() - self.entropy_coef * ent

            self.opt_actor.zero_grad(set_to_none=True)
            loss_pi.backward()
            nn.utils.clip_grad_norm_(self.actor_mean.parameters(), 1.0)
            self.opt_actor.step()

            vr_p = self.v_r(state, zedge, nmask)
            vc_p = self.v_c(state, zedge, nmask)
            loss_v = F.mse_loss(vr_p, ret_r_t) + F.mse_loss(vc_p, ret_c_t)
            self.opt_critic.zero_grad(set_to_none=True)
            loss_v.backward()
            nn.utils.clip_grad_norm_(list(self.v_r.parameters()) + list(self.v_c.parameters()), 1.0)
            self.opt_critic.step()

            loss_pi_val = float(loss_pi.item())
            loss_v_val = float(loss_v.item())

        mean_cost = float(np.mean(costs))
        self.lambda_lag = float(
            np.clip(self.lambda_lag + self.lr_lag * (mean_cost - self.cost_limit), 0.0, self.lambda_max)
        )
        return {
            "loss_actor": loss_pi_val,
            "loss_v": loss_v_val,
            "mean_step_cost_viol": mean_cost,
            "lambda_lag": self.lambda_lag,
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "actor_mean": self.actor_mean.state_dict(),
            "log_std": self.log_std.detach().cpu(),
            "v_r": self.v_r.state_dict(),
            "v_c": self.v_c.state_dict(),
            "lambda_lag": self.lambda_lag,
        }

    def load_state_dict(self, ckpt: Dict[str, Any]) -> None:
        self.actor_mean.load_state_dict(ckpt["actor_mean"])
        with torch.no_grad():
            self.log_std.copy_(ckpt["log_std"].to(self.device))
        self.v_r.load_state_dict(ckpt["v_r"])
        self.v_c.load_state_dict(ckpt["v_c"])
        self.lambda_lag = float(ckpt.get("lambda_lag", 0.5))
