"""Unit tests for real-world OPSD 15-min dataset & official IEEE European LV (906-bus)."""

from __future__ import annotations

import os
import numpy as np
import pytest

from pg_dvmarl_grid.algos.pg_dvmarl import PGDVMARLAgent
from pg_dvmarl_grid.algos.replay_buffer import GraphReplayBuffer
from pg_dvmarl_grid.baselines.droop_1547 import IEEE1547DroopController
from pg_dvmarl_grid.baselines.matd3_lagrangian import MATD3LagrangianAgent
from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv
from pg_dvmarl_grid.envs.real_data_loader import _load_opsd_npz, _resolve_path

OPSD_PATH = "data/opsd_real_profiles_15min.npz"


def _has_opsd() -> bool:
    try:
        _resolve_path(OPSD_PATH)
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _has_opsd(), reason="OPSD preprocessed .npz not present")
def test_opsd_chronological_split_and_ieee123_rollout() -> None:
    ds = _load_opsd_npz(_resolve_path(OPSD_PATH))
    split_idx = int(ds["train_end_idx"])
    dates = ds["dates"]
    assert 0 < split_idx < len(dates)
    assert str(dates[split_idx - 1]) < str(dates[split_idx])

    env = ActiveDistributionNetworkEnv(
        {
            "grid_name": "ieee123",
            "real_data_path": OPSD_PATH,
            "real_data_split": "test",
            "pv_scale": 1.10,
            "ev_scale": 1.15,
        }
    )
    obs = env.reset(seed=42, topo_id=0)
    assert np.all(np.isfinite(obs["obs_actor"]))
    assert np.all(np.isfinite(obs["state_critic"]))
    droop = IEEE1547DroopController(env)
    for _ in range(env.horizon):
        act = droop.select_action(env, obs)
        obs, r_t, h_t, term, trunc, info = env.step(act)
        assert bool(info["converged"])
        assert np.isfinite(r_t) and np.all(np.isfinite(h_t))
        if term or trunc:
            break


def test_ieee_eu_lv_906bus_kron_reduction_and_rollout() -> None:
    cfg = {
        "grid_name": "ieee_eu_lv",
        "s_base_kva": 200.0,
        "s_tr_rated_kva": 800.0,
        "eu_lv_base_load_kw": 7.0,
        "eu_lv_vsource_pu": 1.005,
        "c_scale": 15.0,
        "pv_scale": 1.10,
        "ev_scale": 1.50,
        "hidden_dim": 64,
        "num_heads": 2,
        "num_quantiles": 16,
        "policy_delay": 1,
        "k_m": 2,
    }
    env = ActiveDistributionNetworkEnv(cfg)
    assert len(env.wrapper.all_buses) >= 900
    assert env.n_act == 36
    assert env.n_u == 56

    # Verify high R/X characteristic of European LV underground cables in Kron Z_red
    z_diag = np.diagonal(env.topo_caches[0].z_red_ohm, axis1=0, axis2=1)  # [3, 3, N_U]
    r_vals = np.real(z_diag[0, 0, : env.n_act])
    x_vals = np.imag(z_diag[0, 0, : env.n_act])
    valid = (r_vals > 1e-4) & (x_vals > 1e-4)
    if np.any(valid):
        rx_med = float(np.median(r_vals[valid] / x_vals[valid]))
        assert rx_med > 2.5, f"Expected high R/X > 2.5 for EU LV, got {rx_med:.2f}"

    obs = env.reset(seed=7, topo_id=0)
    assert np.all(np.isfinite(obs["obs_actor"]))
    buf = GraphReplayBuffer(
        capacity=16,
        n_act=env.n_act,
        n_u=env.n_u,
        n_mon=env.n_mon,
        topo_caches=env.topo_caches,
        device="cpu",
    )
    a0 = np.zeros((env.n_act, 2), dtype=np.float32)
    for _ in range(env.horizon):
        nxt, r_t, h_t, term, trunc, info = env.step(a0)
        assert bool(info["converged"])
        assert np.isfinite(r_t) and np.all(np.isfinite(h_t))
        if len(buf) < 8:
            buf.add(obs, a0, r_t, h_t, nxt, term)
        obs = nxt
        if term or trunc:
            break

    batch = buf.get_by_indices(np.arange(4))
    pg = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, cfg, device="cpu")
    m_pg = pg.update(batch)
    assert all(np.isfinite(v) for v in m_pg.values())

    mt = MATD3LagrangianAgent(env.n_act, env.n_u, env.act_idx, cfg, device="cpu")
    m_mt = mt.update(batch)
    assert all(np.isfinite(v) for v in m_mt.values())
