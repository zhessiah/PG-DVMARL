"""Impedance-Biased Multi-Head GAT Twin Economic Critic & Twin Distributional Viability Critic.

Enforces Section 2.2 and Section 6.3 redlines:
  1. Dense masked batch tensors [B, N_U, N_U], zero PyG scatter dependency.
  2. Strictly smooth SiLU activations + LayerNorm + float32 (zero ReLU -> C^1 smooth action gradients).
  3. Separate backbones for Economic Twin Critic (Q_r1, Q_r2) and Distributional Safety Twin Critic
     (Z_h1, Z_h2) to eliminate gradient interference.
  4. Out-of-place differentiable scattering of controllable actions [B, N_act, 2] -> [B, N_U, 2].
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ImpedanceBiasedGATLayer(nn.Module):
    """Multi-head GAT layer with learnable physical Kron-impedance attention bias."""

    def __init__(self, hidden_dim: int = 128, edge_dim: int = 18, num_heads: int = 4) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.w_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_e = nn.Linear(edge_dim, hidden_dim, bias=False)

        self.phi_phys = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.SiLU(),
            nn.Linear(32, num_heads),
        )
        nn.init.normal_(self.phi_phys[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.phi_phys[-1].bias)
        self.beta_phys = nn.Parameter(torch.ones(num_heads, dtype=torch.float32))

        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        z_edge: torch.Tensor,
        node_mask: torch.Tensor,
        use_impedance_bias: bool = True,
    ) -> torch.Tensor:
        """
        Args:
            x:         [B, N_U, D]
            z_edge:    [B, N_U, N_U, 18]
            node_mask: [B, N_U]
        """
        bsz, n_u, _ = x.shape
        nh, hd = self.num_heads, self.head_dim

        q = self.w_q(x).view(bsz, n_u, nh, hd).transpose(1, 2)  # [B, H, N_U, hd]
        k = self.w_k(x).view(bsz, n_u, nh, hd).transpose(1, 2)  # [B, H, N_U, hd]
        v = self.w_v(x).view(bsz, n_u, nh, hd).transpose(1, 2)  # [B, H, N_U, hd]

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, N_U, N_U]
        single_topo = z_edge.shape[0] == 1
        if use_impedance_bias:
            if single_topo:
                z0 = z_edge[0]
                phys_bias = (self.phi_phys(z0) * self.beta_phys.view(1, 1, nh)).permute(2, 0, 1).unsqueeze(0)
            else:
                phys_bias = (self.phi_phys(z_edge) * self.beta_phys.view(1, 1, 1, nh)).permute(0, 3, 1, 2)
            logits = logits + phys_bias

        valid_j = node_mask.unsqueeze(1) > 0.5  # [B, 1, N_U]
        eye = torch.eye(n_u, device=x.device, dtype=torch.bool).unsqueeze(0)
        valid_j = valid_j | eye
        logits = logits.masked_fill(~valid_j.unsqueeze(1), -1e9)

        attn = torch.softmax(logits, dim=-1)  # [B, H, N_U, N_U]
        v_agg = torch.matmul(attn, v)  # [B, H, N_U, hd]
        if use_impedance_bias:
            if single_topo:
                edge_v = self.w_e(z_edge[0]).view(n_u, n_u, nh, hd).permute(2, 0, 1, 3)  # [H, N_i, N_j, hd]
                e_agg = torch.matmul(attn.permute(1, 2, 0, 3), edge_v).permute(2, 0, 1, 3)  # [B, H, N_i, hd]
                agg = (v_agg + e_agg).transpose(1, 2).reshape(bsz, n_u, self.hidden_dim)
            else:
                edge_v = self.w_e(z_edge).view(bsz, n_u, n_u, nh, hd)
                agg = (v_agg.transpose(1, 2) + torch.einsum("bhij,bijhd->bihd", attn, edge_v)).reshape(
                    bsz, n_u, self.hidden_dim
                )
        else:
            agg = v_agg.transpose(1, 2).reshape(bsz, n_u, self.hidden_dim)

        h = self.norm1(x + F.silu(self.out_proj(agg)))
        h = self.norm2(h + self.ffn(h))
        return h * node_mask.unsqueeze(-1)


class _ImpedanceGATBackbone(nn.Module):
    """2-layer 4-head Impedance-Biased GAT backbone taking (state_critic, action, z_edge, node_mask)."""

    def __init__(
        self,
        n_u: int,
        act_idx: Sequence[int],
        state_dim: int = 20,
        act_dim: int = 2,
        edge_dim: int = 18,
        hidden_dim: int = 128,
        num_heads: int = 4,
        use_impedance_bias: bool = True,
    ) -> None:
        super().__init__()
        self.n_u = int(n_u)
        self.act_dim = int(act_dim)
        self.use_impedance_bias = bool(use_impedance_bias)
        self.register_buffer(
            "act_idx_buf",
            torch.tensor(list(act_idx), dtype=torch.long),
            persistent=True,
        )

        self.node_encoder = nn.Sequential(
            nn.Linear(state_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layer1 = ImpedanceBiasedGATLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=num_heads)
        self.layer2 = ImpedanceBiasedGATLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=num_heads)

    def _embed_actions_full(self, action: torch.Tensor, bsz: int) -> torch.Tensor:
        """Out-of-place scatter [B, N_act, 2] -> [B, N_U, 2] preserving autograd graph wrt `action`."""
        if action.shape[1] == self.n_u:
            return action
        zeros = torch.zeros((bsz, self.n_u, self.act_dim), dtype=action.dtype, device=action.device)
        idx = self.act_idx_buf.view(1, -1, 1).expand(bsz, -1, self.act_dim)
        return zeros.scatter(1, idx, action)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        z_edge: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz = state.shape[0]
        if z_edge.dim() == 3:
            z_edge = z_edge.unsqueeze(0)
        if node_mask.dim() == 1:
            node_mask = node_mask.unsqueeze(0).expand(bsz, -1)

        act_full = self._embed_actions_full(action, bsz) * node_mask.unsqueeze(-1)
        x_in = torch.cat([state, act_full], dim=-1)
        h = self.node_encoder(x_in) * node_mask.unsqueeze(-1)
        h = self.layer1(h, z_edge, node_mask, use_impedance_bias=self.use_impedance_bias)
        h = self.layer2(h, z_edge, node_mask, use_impedance_bias=self.use_impedance_bias)
        return h  # [B, N_U, hidden_dim]


class _SingleEconomicCritic(nn.Module):
    def __init__(
        self,
        n_u: int,
        act_idx: Sequence[int],
        state_dim: int = 20,
        act_dim: int = 2,
        edge_dim: int = 18,
        hidden_dim: int = 128,
        num_heads: int = 4,
        use_impedance_bias: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = _ImpedanceGATBackbone(
            n_u=n_u,
            act_idx=act_idx,
            state_dim=state_dim,
            act_dim=act_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            use_impedance_bias=use_impedance_bias,
        )
        # Sum + Mean global pooling -> 2 * hidden_dim -> 2-layer SiLU MLP -> [B, 1]
        self.readout = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        z_edge: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        if node_mask.dim() == 1:
            node_mask = node_mask.unsqueeze(0).expand(state.shape[0], -1)
        h = self.backbone(state, action, z_edge, node_mask)  # [B, N_U, D]
        m = node_mask.unsqueeze(-1)
        h_masked = h * m
        sum_pool = h_masked.sum(dim=1) / float(self.backbone.n_u)
        mean_pool = h_masked.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        pooled = torch.cat([sum_pool, mean_pool], dim=-1)
        return self.readout(pooled)  # [B, 1]


class TwinEconomicCritic(nn.Module):
    """Economic Twin Critic (Q_{r,1}, Q_{r,2}) -> [B, 1]."""

    def __init__(
        self,
        n_u: int,
        act_idx: Sequence[int],
        state_dim: int = 20,
        act_dim: int = 2,
        edge_dim: int = 18,
        hidden_dim: int = 128,
        num_heads: int = 4,
        use_impedance_bias: bool = True,
    ) -> None:
        super().__init__()
        kwargs = dict(
            n_u=n_u,
            act_idx=act_idx,
            state_dim=state_dim,
            act_dim=act_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            use_impedance_bias=use_impedance_bias,
        )
        self.q1_net = _SingleEconomicCritic(**kwargs)
        self.q2_net = _SingleEconomicCritic(**kwargs)

    def q1(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        z_edge: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.q1_net(state, action, z_edge, node_mask)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        z_edge: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.q1_net(state, action, z_edge, node_mask),
            self.q2_net(state, action, z_edge, node_mask),
        )


class _SingleDistributionalSafetyCritic(nn.Module):
    def __init__(
        self,
        n_u: int,
        act_idx: Sequence[int],
        mon_idx: Sequence[int],
        num_quantiles: int = 64,
        state_dim: int = 20,
        act_dim: int = 2,
        edge_dim: int = 18,
        hidden_dim: int = 128,
        num_heads: int = 4,
        use_impedance_bias: bool = True,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "mon_idx_buf",
            torch.tensor(list(mon_idx), dtype=torch.long),
            persistent=True,
        )
        self.backbone = _ImpedanceGATBackbone(
            n_u=n_u,
            act_idx=act_idx,
            state_dim=state_dim,
            act_dim=act_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            use_impedance_bias=use_impedance_bias,
        )
        # Node-wise quantile distribution head -> [B, N_mon, M]
        self.node_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_quantiles),
        )

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        z_edge: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.backbone(state, action, z_edge, node_mask)  # [B, N_U, D]
        h_mon = h.index_select(dim=1, index=self.mon_idx_buf)  # [B, N_mon, D]
        return self.node_head(h_mon)  # [B, N_mon, M]


class TwinDistributionalSafetyCritic(nn.Module):
    """Distributional Viability Twin Critic (Z_{h,1}, Z_{h,2}) -> ([B, N_mon, M], [B, N_mon, M])."""

    def __init__(
        self,
        n_u: int,
        act_idx: Sequence[int],
        mon_idx: Sequence[int],
        num_quantiles: int = 64,
        state_dim: int = 20,
        act_dim: int = 2,
        edge_dim: int = 18,
        hidden_dim: int = 128,
        num_heads: int = 4,
        use_impedance_bias: bool = True,
    ) -> None:
        super().__init__()
        kwargs = dict(
            n_u=n_u,
            act_idx=act_idx,
            mon_idx=mon_idx,
            num_quantiles=num_quantiles,
            state_dim=state_dim,
            act_dim=act_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            use_impedance_bias=use_impedance_bias,
        )
        self.z1_net = _SingleDistributionalSafetyCritic(**kwargs)
        self.z2_net = _SingleDistributionalSafetyCritic(**kwargs)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        z_edge: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.z1_net(state, action, z_edge, node_mask),
            self.z2_net(state, action, z_edge, node_mask),
        )
