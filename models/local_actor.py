"""Decentralized K-hop Local Edge-Conditioned GAT Actor (O(Kd) online communication).

Strictly adheres to Section 2.2 and Algorithm 1 Phase 2:
  - Self node uses full 23-D local observation o_i.
  - K-hop neighbors j != i ONLY transmit a 6-D physical summary vector m_j in R^6
    (mean voltage, extreme voltage, SoC, upward headroom, downward headroom, local safety margin),
    plus static 18-D pairwise impedance feature e_{ij}^{phys}.
  - Uses LayerNorm + SiLU smooth activations and Tanh output in [-1, 1]^2.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalEdgeGATLayer(nn.Module):
    """Single-round K-hop Edge-Conditioned GAT layer reading self hidden h_i and neighbor 6-D packets m_j."""

    def __init__(self, hidden_dim: int = 128, edge_dim: int = 18, num_heads: int = 4) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        self.w_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_k_self = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_v_self = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_k_nb = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_v_nb = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_edge_v = nn.Linear(edge_dim, hidden_dim, bias=False)

        self.phi_phys = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.SiLU(),
            nn.Linear(32, num_heads),
        )
        # Small init on last layer of phi_phys (std=0.01) + gate beta_phys=1.0 (Section 2.2)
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
        h_self: torch.Tensor,
        p_pkt: torch.Tensor,
        edge_feat: torch.Tensor,
        local_adj: torch.Tensor,
        act_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h_self:    [B, N, D] private self representation
            p_pkt:     [B, N, D] embedded 6-D public neighbor packets
            edge_feat: [B, N, N, 18] pairwise physical impedance features
            local_adj: [B, N, N] binary K-hop mask (incl. self-loops)
            act_mask:  [B, N] binary online DER mask
        """
        bsz, n_nodes, _ = h_self.shape
        nh, hd = self.num_heads, self.head_dim

        q = self.w_q(h_self).view(bsz, n_nodes, nh, hd).transpose(1, 2)      # [B, H, N, hd]
        k_nb = self.w_k_nb(p_pkt).view(bsz, n_nodes, nh, hd).transpose(1, 2)  # [B, H, N, hd]
        v_nb = self.w_v_nb(p_pkt).view(bsz, n_nodes, nh, hd).transpose(1, 2)  # [B, H, N, hd]
        k_sf = self.w_k_self(h_self).view(bsz, n_nodes, nh, hd).transpose(1, 2)
        v_sf = self.w_v_self(h_self).view(bsz, n_nodes, nh, hd).transpose(1, 2)

        # Off-diagonal attention uses ONLY 6-D neighbor packet p_pkt; diagonal uses full self h_self
        logits = torch.matmul(q, k_nb.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        diag_logits = (q * k_sf).sum(dim=-1) * self.scale               # [B, H, N]
        eye_2d = torch.eye(n_nodes, device=h_self.device, dtype=torch.bool)
        eye_4d = eye_2d.view(1, 1, n_nodes, n_nodes)
        logits = torch.where(eye_4d, diag_logits.unsqueeze(-1).expand_as(logits), logits)

        # Add physical impedance bias (single-topology fast path avoids B-x redundant MLP compute)
        single_topo = edge_feat.shape[0] == 1
        if single_topo:
            phys_bias = (self.phi_phys(edge_feat[0]) * self.beta_phys.view(1, 1, nh)).permute(2, 0, 1).unsqueeze(0)
        else:
            phys_bias = (self.phi_phys(edge_feat) * self.beta_phys.view(1, 1, 1, nh)).permute(0, 3, 1, 2)
        logits = logits + phys_bias

        # Mask out non-neighbors and offline DERs; preserve self-loop on diagonal to prevent softmax NaN
        valid_j = (local_adj > 0.5) & (act_mask.unsqueeze(1) > 0.5)  # [B, N, N]
        valid_j = valid_j | eye_2d.unsqueeze(0)
        logits = logits.masked_fill(~valid_j.unsqueeze(1), -1e9)

        attn = torch.softmax(logits, dim=-1)  # [B, H, N, N]

        # Value aggregation without 5D val_mat allocation
        attn_diag = attn.diagonal(dim1=-2, dim2=-1)  # [B, H, N]
        attn_off = attn.masked_fill(eye_4d, 0.0)     # [B, H, N, N]
        v_nb_agg = torch.matmul(attn_off, v_nb)      # [B, H, N, hd]
        if single_topo:
            edge_v_h = self.w_edge_v(edge_feat[0]).view(n_nodes, n_nodes, nh, hd).permute(2, 0, 1, 3)
            e_agg = torch.matmul(attn_off.permute(1, 2, 0, 3), edge_v_h).permute(2, 0, 1, 3)
        else:
            edge_v = self.w_edge_v(edge_feat).view(bsz, n_nodes, n_nodes, nh, hd)
            e_agg = torch.einsum("bhij,bijhd->bhid", attn_off, edge_v)

        agg = (v_nb_agg + e_agg + attn_diag.unsqueeze(-1) * v_sf).transpose(1, 2).reshape(
            bsz, n_nodes, self.hidden_dim
        )
        h = self.norm1(h_self + F.silu(self.out_proj(agg)))
        h = self.norm2(h + self.ffn(h))
        return h * act_mask.unsqueeze(-1)


class LocalGraphActor(nn.Module):
    """Parameter-shared heterogeneous 2-layer Local Edge-Conditioned GAT Actor mu_theta."""

    def __init__(
        self,
        obs_dim: int = 23,
        msg_dim: int = 6,
        edge_dim: int = 18,
        hidden_dim: int = 128,
        num_heads: int = 4,
        act_dim: int = 2,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.msg_dim = msg_dim
        self.hidden_dim = hidden_dim

        self.self_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.pkt_encoder = nn.Sequential(
            nn.Linear(msg_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.gat1 = LocalEdgeGATLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=num_heads)
        self.gat2 = LocalEdgeGATLayer(hidden_dim=hidden_dim, edge_dim=edge_dim, num_heads=num_heads)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )
        # Mild final-layer init so initial policy outputs smooth near-neutral actions
        nn.init.uniform_(self.head[-2].weight, -3e-3, 3e-3)
        nn.init.zeros_(self.head[-2].bias)

    @staticmethod
    def extract_6d_neighbor_packet(obs: torch.Tensor) -> torch.Tensor:
        """Extract exact 6-D public neighbor exchange vector m_j in R^6 from local obs o_j in R^{23}.

        Components of m_j (Section 2.2):
          0: Active-phase mean voltage deviation
          1: Active-phase signed extreme voltage deviation
          2: Current BESS SoC (normalized)
          3: Remaining upward active power margin
          4: Remaining downward active power margin
          5: Previous-step local voltage safety margin h_j^V
        """
        v_dev = obs[..., 0:3]
        pm = obs[..., 3:6]
        n_ph = pm.sum(dim=-1, keepdim=True).clamp(min=1.0)
        v_mean = (v_dev * pm).sum(dim=-1, keepdim=True) / n_ph

        v_abs = torch.where(pm > 0.5, v_dev.abs(), torch.zeros_like(v_dev))
        max_abs, max_idx = v_abs.max(dim=-1, keepdim=True)
        v_signed_ext = torch.gather(v_dev, dim=-1, index=max_idx)
        h_v_margin = max_abs - 1.0  # Safety margin: -1 at 1.0 p.u., 0 at 0.95/1.05 p.u.

        soc = obs[..., 13:14]
        p_prev_der = obs[..., 9:10] + obs[..., 6:7]  # P_net_{t-1}/S_max + P_L_t/S_max
        p_min = obs[..., 14:15]
        p_max = obs[..., 15:16]
        up_head = (p_max - p_prev_der).clamp(-2.0, 2.0)
        dn_head = (p_prev_der - p_min).clamp(-2.0, 2.0)

        return torch.cat([v_mean, v_signed_ext, soc, up_head, dn_head, h_v_margin], dim=-1)

    def forward(
        self,
        obs_actor: torch.Tensor,
        local_adj: torch.Tensor,
        actor_edge: torch.Tensor,
        act_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            obs_actor:  [B, N_act, 23] float32
            local_adj:  [B, N_act, N_act] or [N_act, N_act] float32 K-hop mask
            actor_edge: [B, N_act, N_act, 18] or [N_act, N_act, 18] float32
            act_mask:   Optional [B, N_act] float32 (1=online, 0=plug-and-play offline)

        Returns:
            actions: [B, N_act, 2] in [-1, 1]^2
        """
        single = obs_actor.dim() == 2
        if single:
            obs_actor = obs_actor.unsqueeze(0)
        bsz, n_act, _ = obs_actor.shape

        if local_adj.dim() == 2:
            local_adj = local_adj.unsqueeze(0)
        if actor_edge.dim() == 3:
            actor_edge = actor_edge.unsqueeze(0)
        if act_mask is None:
            act_mask = torch.ones((bsz, n_act), dtype=obs_actor.dtype, device=obs_actor.device)
        elif act_mask.dim() == 1:
            act_mask = act_mask.unsqueeze(0).expand(bsz, -1)

        # Ensure act_mask matches N_act if full N_U node_mask was passed
        if act_mask.shape[-1] > n_act:
            act_mask = act_mask[:, :n_act]

        m_pkt = self.extract_6d_neighbor_packet(obs_actor) * act_mask.unsqueeze(-1)
        h = self.self_encoder(obs_actor) * act_mask.unsqueeze(-1)
        p_emb = self.pkt_encoder(m_pkt) * act_mask.unsqueeze(-1)

        h = self.gat1(h, p_emb, actor_edge, local_adj, act_mask)
        h = self.gat2(h, p_emb, actor_edge, local_adj, act_mask)
        act = self.head(h) * act_mask.unsqueeze(-1)

        return act.squeeze(0) if single else act
