"""Off-Policy Safe MARL Baseline: MATD3-Lagrangian with Impedance-Biased Graph Critics.

Provides a strictly fair off-policy comparison matching PG-DVMARL's exact replay buffer,
LocalGraphActor, TwinEconomicCritic backbone, learning rates, batch size, and 24-hour
truncation bootstrapping, replacing the truncated distributional CVaR HJI critic and
E-M projection with a standard discounted cumulative cost critic Q_c and dual multiplier.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.impedance_gat import TwinEconomicCritic
from ..models.local_actor import LocalGraphActor


class MATD3LagrangianAgent:
    """Off-Policy CTDE MATD3-Lagrangian Agent."""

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
        self.gamma = float(cfg.get("gamma", 0.98))
        self.tau_polyak = float(cfg.get("tau_polyak", 8e-3))
        self.policy_delay = int(cfg.get("policy_delay", 2))
        self.grad_clip = float(cfg.get("grad_clip", 1.0))
        self.sigma_tgt = float(cfg.get("sigma_tgt", 0.10))
        self.c_noise = float(cfg.get("c_noise", 0.20))

        self.lambda_lag: float = float(cfg.get("lambda_init", 1.0))
        self.lr_lambda: float = float(cfg.get("lr_lambda", 5e-2))
        self.lambda_max: float = float(cfg.get("lambda_max", 50.0))
        self.cost_limit: float = float(cfg.get("cost_limit", 0.0))

        hidden_dim = int(cfg.get("hidden_dim", 128))
        num_heads = int(cfg.get("num_heads", 4))
        obs_dim = int(cfg.get("obs_dim", 23))
        state_dim = int(cfg.get("state_dim", 20))
        edge_dim = int(cfg.get("edge_dim", 18))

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
            act_idx=act_idx,
            state_dim=state_dim,
            act_dim=2,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            use_impedance_bias=True,
        ).to(self.device, dtype=torch.float32)

        self.critic_c = TwinEconomicCritic(
            n_u=self.n_u,
            act_idx=act_idx,
            state_dim=state_dim,
            act_dim=2,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            use_impedance_bias=True,
        ).to(self.device, dtype=torch.float32)

        self.actor_tgt = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_r_tgt = copy.deepcopy(self.critic_r).requires_grad_(False)
        self.critic_c_tgt = copy.deepcopy(self.critic_c).requires_grad_(False)

        lr_critic = float(cfg.get("lr_critic", 5e-4))
        lr_actor = float(cfg.get("lr_actor", 3e-4))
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
        self.opt_critic_c = torch.optim.AdamW(
            self.critic_c.parameters(), lr=lr_critic, weight_decay=wd, fused=use_cuda
        )

        self._polyak_src = (
            list(self.actor.parameters())
            + list(self.critic_r.parameters())
            + list(self.critic_c.parameters())
        )
        self._polyak_tgt = (
            list(self.actor_tgt.parameters())
            + list(self.critic_r_tgt.parameters())
            + list(self.critic_c_tgt.parameters())
        )

        self.total_updates: int = 0
        self._actor_updates: int = 0
        self._cpu_actor = copy.deepcopy(self.actor).to("cpu").eval()
        self._cpu_actor_synced_step: int = -1

    @torch.no_grad()
    def select_action(
        self,
        obs_dict: Dict[str, np.ndarray],
        explore_noise: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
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

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.total_updates += 1
        obs, next_obs = batch["obs"], batch["next_obs"]
        state, next_state = batch["state"], batch["next_state"]
        actions_pi = batch["actions_pi"]
        rewards, h_mon, d_term = batch["rewards"], batch["hazards"], batch["d_term"]
        node_mask, next_node_mask = batch["node_mask"], batch["next_node_mask"]
        z_edge, next_z_edge = batch["z_edge"], batch["next_z_edge"]
        local_adj, next_local_adj = batch["local_adj"], batch["next_local_adj"]
        actor_edge, next_actor_edge = batch["actor_edge"], batch["next_actor_edge"]

        # Non-negative scalar step violation cost c_t = max(0, max_j h_{t,j}) -> [B, 1]
        cost_t = torch.clamp(h_mon.max(dim=-1, keepdim=True).values, min=0.0)
        next_act_mask = next_node_mask[:, : self.n_act]

        with torch.no_grad():
            na = self.actor_tgt(next_obs, next_local_adj, next_actor_edge, next_act_mask)
            noise = torch.clamp(torch.randn_like(na) * self.sigma_tgt, -self.c_noise, self.c_noise)
            na = torch.clamp(na + noise, -1.0, 1.0) * next_act_mask.unsqueeze(-1)

            # Standard 24-hour truncation bootstrapping via (1.0 - d_term)
            qr1_t, qr2_t = self.critic_r_tgt(next_state, na, next_z_edge, next_node_mask)
            y_r = rewards + self.gamma * (1.0 - d_term) * torch.minimum(qr1_t, qr2_t)

            qc1_t, qc2_t = self.critic_c_tgt(next_state, na, next_z_edge, next_node_mask)
            y_c = cost_t + self.gamma * (1.0 - d_term) * torch.maximum(qc1_t, qc2_t)

        # Update Economic Critic Q_r
        qr1_p, qr2_p = self.critic_r(state, actions_pi, z_edge, node_mask)
        loss_qr = F.huber_loss(qr1_p, y_r) + F.huber_loss(qr2_p, y_r)
        self.opt_critic_r.zero_grad(set_to_none=True)
        loss_qr.backward()
        nn.utils.clip_grad_norm_(self.critic_r.parameters(), self.grad_clip)
        self.opt_critic_r.step()

        # Update Cumulative Violation Cost Critic Q_c
        qc1_p, qc2_p = self.critic_c(state, actions_pi, z_edge, node_mask)
        loss_qc = F.huber_loss(qc1_p, y_c) + F.huber_loss(qc2_p, y_c)
        self.opt_critic_c.zero_grad(set_to_none=True)
        loss_qc.backward()
        nn.utils.clip_grad_norm_(self.critic_c.parameters(), self.grad_clip)
        self.opt_critic_c.step()

        metrics: Dict[str, float] = {
            "loss_qr": float(loss_qr.item()),
            "loss_qc": float(loss_qc.item()),
            "q1_mean": float(qr1_p.mean().item()),
            "qc_mean": float(qc1_p.mean().item()),
            "lambda_lag": float(self.lambda_lag),
        }

        if self.total_updates % self.policy_delay == 0:
            self._actor_updates += 1
            act_mask = node_mask[:, : self.n_act]
            mu = self.actor(obs, local_adj, actor_edge, act_mask)
            qr1_pi = self.critic_r.q1(state, mu, z_edge, node_mask)
            qc1_pi = self.critic_c.q1(state, mu, z_edge, node_mask)
            loss_actor = (-qr1_pi + self.lambda_lag * qc1_pi).mean()

            self.opt_actor.zero_grad(set_to_none=True)
            loss_actor.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
            self.opt_actor.step()

            # Dual ascent update on Lagrange multiplier
            viol_gap = float(qc1_pi.detach().mean().item()) - self.cost_limit
            self.lambda_lag = float(
                np.clip(self.lambda_lag + self.lr_lambda * viol_gap, 0.0, self.lambda_max)
            )
            metrics["loss_actor"] = float(loss_actor.item())
            metrics["lambda_lag"] = float(self.lambda_lag)

            with torch.no_grad():
                torch._foreach_lerp_(self._polyak_tgt, self._polyak_src, self.tau_polyak)

        return metrics

    def state_dict(self) -> Dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "critic_r": self.critic_r.state_dict(),
            "critic_c": self.critic_c.state_dict(),
            "lambda_lag": self.lambda_lag,
            "total_updates": self.total_updates,
            "actor_updates": self._actor_updates,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic_r.load_state_dict(state["critic_r"])
        self.critic_c.load_state_dict(state["critic_c"])
        self.lambda_lag = float(state.get("lambda_lag", 1.0))
        self.total_updates = int(state.get("total_updates", 0))
        self._actor_updates = int(state.get("actor_updates", 0))
        self.actor_tgt.load_state_dict(self.actor.state_dict())
        self.critic_r_tgt.load_state_dict(self.critic_r.state_dict())
        self.critic_c_tgt.load_state_dict(self.critic_c.state_dict())
        self._cpu_actor.load_state_dict(self.actor.state_dict())
        self._cpu_actor_synced_step = self._actor_updates
