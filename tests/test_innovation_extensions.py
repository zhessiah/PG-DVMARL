"""Unit tests for v6 innovation extensions:
  - configurable BESS energy duration (`bess_duration_h`)
  - cyber-physical packet drop (`comm_drop_prob`) & AMI sensor noise (`obs_noise_pu`)
  - dynamic `local_adj` storage & multi-topology batching in `GraphReplayBuffer`
"""

from __future__ import annotations

import numpy as np
import torch

from pg_dvmarl_grid.algos.pg_dvmarl import PGDVMARLAgent
from pg_dvmarl_grid.algos.replay_buffer import GraphReplayBuffer
from pg_dvmarl_grid.baselines.matd3_lagrangian import MATD3LagrangianAgent
from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv


def test_bess_duration_scaling_ieee33() -> None:
    env_2h = ActiveDistributionNetworkEnv({"grid_name": "ieee33_unbalanced", "bess_duration_h": 2.0})
    env_1h = ActiveDistributionNetworkEnv({"grid_name": "ieee33_unbalanced", "bess_duration_h": 1.0})
    has_bess = env_2h.der_bank.has_bess
    assert np.any(has_bess)
    np.testing.assert_allclose(env_1h.der_bank.e_cap[has_bess], 0.5 * env_2h.der_bank.e_cap[has_bess], rtol=1e-6)


def test_cyber_packet_drop_noise_and_dynamic_adj_buffer() -> None:
    cfg_clean = {"grid_name": "ieee33_unbalanced", "comm_drop_prob": 0.0, "obs_noise_pu": 0.0}
    cfg_cyber = {"grid_name": "ieee33_unbalanced", "comm_drop_prob": 0.5, "obs_noise_pu": 0.003}
    env_clean = ActiveDistributionNetworkEnv(cfg_clean)
    env_cyber = ActiveDistributionNetworkEnv(cfg_cyber)

    obs_c = env_clean.reset(seed=777, topo_id=0)
    obs_y = env_cyber.reset(seed=777, topo_id=0)

    # Diagonal self-loops must always remain 1.0 under packet loss
    np.testing.assert_allclose(np.diag(obs_y["local_adj"]), 1.0)
    # Off-diagonal edges should drop meaningfully (nominal K-hop graph has > 20 off-diag edges)
    off_mask = ~np.eye(env_clean.n_act, dtype=bool)
    n_clean_off = float(np.sum(obs_c["local_adj"][off_mask] > 0.5))
    n_cyber_off = float(np.sum(obs_y["local_adj"][off_mask] > 0.5))
    assert n_clean_off > 0.0
    assert n_cyber_off < n_clean_off

    # Actor voltage observations are perturbed, while centralized Critic state remains clean
    assert not np.allclose(obs_y["obs_actor"][:, 0:3], obs_c["obs_actor"][:, 0:3])
    np.testing.assert_allclose(obs_y["state_critic"], obs_c["state_critic"], atol=1e-6)

    # Dynamic adj replay buffer faithfully restores exact per-sample masked adjacency
    buf = GraphReplayBuffer(
        capacity=16,
        n_act=env_cyber.n_act,
        n_u=env_cyber.n_u,
        n_mon=env_cyber.n_mon,
        topo_caches=env_cyber.topo_caches,
        device="cpu",
        store_dynamic_adj=True,
    )
    a0 = np.zeros((env_cyber.n_act, 2), dtype=np.float32)
    next_y, r_t, h_t, term, _, _ = env_cyber.step(a0)
    buf.add(obs_y, a0, r_t, h_t, next_y, term)
    batch = buf.get_by_indices(np.array([0]))
    np.testing.assert_allclose(batch["local_adj"][0].numpy(), obs_y["local_adj"])
    np.testing.assert_allclose(batch["next_local_adj"][0].numpy(), next_y["local_adj"])


def test_multi_topology_mixed_batch_updates() -> None:
    cfg = {
        "grid_name": "ieee33_unbalanced",
        "hidden_dim": 64,
        "num_heads": 2,
        "num_quantiles": 16,
        "policy_delay": 1,
        "k_m": 2,
        "batch_size": 6,
    }
    env = ActiveDistributionNetworkEnv(cfg)
    buf = GraphReplayBuffer(
        capacity=32,
        n_act=env.n_act,
        n_u=env.n_u,
        n_mon=env.n_mon,
        topo_caches=env.topo_caches,
        device="cpu",
        store_dynamic_adj=False,
    )
    rng = np.random.default_rng(123)
    for tid in (0, 1, 2):
        obs = env.reset(seed=100 + tid, topo_id=tid)
        for _ in range(2):
            act = rng.uniform(-0.2, 0.2, size=(env.n_act, 2)).astype(np.float32)
            nxt, r_t, h_t, term, _, _ = env.step(act)
            buf.add(obs, act, r_t, h_t, nxt, term)
            obs = nxt

    batch = buf.get_by_indices(np.array([0, 1, 2, 3, 4, 5]))
    assert batch["z_edge"].shape == (6, env.n_u, env.n_u, 18)
    assert batch["actor_edge"].shape == (6, env.n_act, env.n_act, 18)
    assert batch["local_adj"].shape == (6, env.n_act, env.n_act)

    pg = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, cfg, device="cpu")
    m_pg = pg.update(batch)
    assert all(np.isfinite(v) for v in m_pg.values())

    mt = MATD3LagrangianAgent(env.n_act, env.n_u, env.act_idx, cfg, device="cpu")
    m_mt = mt.update(batch)
    assert all(np.isfinite(v) for v in m_mt.values())
