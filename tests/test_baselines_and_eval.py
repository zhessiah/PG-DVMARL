"""Integration test suite verifying all 5 baseline families, 4 ablation switches,
and the 4-scenario stress evaluation + Mann-Whitney U LaTeX export pipeline.
"""

from __future__ import annotations

import os
import tempfile
import numpy as np
import torch
import yaml

from pg_dvmarl_grid.algos.pg_dvmarl import PGDVMARLAgent
from pg_dvmarl_grid.algos.replay_buffer import GraphReplayBuffer
from pg_dvmarl_grid.baselines.ac_opf_oracle import (
    CentralizedMultiPeriodOPFOracle,
    DistributedADMMController,
)
from pg_dvmarl_grid.baselines.dgppo_baseline import DGPPOAgent
from pg_dvmarl_grid.baselines.droop_1547 import IEEE1547DroopController
from pg_dvmarl_grid.baselines.mappo_lagrangian import MAPPOLagrangianAgent
from pg_dvmarl_grid.baselines.matd3_lagrangian import MATD3LagrangianAgent
from pg_dvmarl_grid.baselines.safety_layer_marl import (
    SingleStepGlobalZRedShield,
    SingleStepSafetyLayerAgent,
)
from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv
from pg_dvmarl_grid.scripts.eval_and_latex import (
    export_tsg_latex_tables,
    rollout_controller_on_scenario,
)


def test_all_baselines_and_ablations_end_to_end() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {"grid_name": "ieee33_unbalanced", "horizon": 24, "enable_shield": False}
    env = ActiveDistributionNetworkEnv(cfg)

    # 1. IEEE 1547-2018 Droop & Distributed ADMM
    droop = IEEE1547DroopController()
    admm = DistributedADMMController(k_admm=6)
    obs = env.reset(seed=101)
    a_d = droop.select_action(env, obs)
    a_a = admm.select_action(env)
    assert a_d.shape == (env.n_act, 2) and np.all(np.isfinite(a_d))
    assert a_a.shape == (env.n_act, 2) and np.all(np.isfinite(a_a))

    # 2. Centralized Multi-Period AC-SCA-OPF Oracle
    oracle = CentralizedMultiPeriodOPFOracle(sca_iters=2)
    opf_res = oracle.solve_episode(cfg, seed=101, topo_id=0)
    assert np.isfinite(opf_res["daily_cost_usd"])
    assert opf_res["max_v_viol_pu"] < 0.02  # OPF satisfies AC voltage limits tightly

    # 3. DGPPO (ICLR 2025) rollout + update
    dgppo = DGPPOAgent(n_act=env.n_act, cfg=cfg, total_train_episodes=10, device=device)
    obs = env.reset(seed=102)
    traj_dg = []
    for _ in range(env.horizon):
        act, logp_a, vl, vh = dgppo.sample_rollout_step(obs)
        next_obs, r_t, h_t, term, trunc, _ = env.step(act)
        traj_dg.append(
            {
                "obs_actor": obs["obs_actor"],
                "local_adj": obs["local_adj"],
                "state_critic": obs["state_critic"],
                "z_edge": obs["z_edge"],
                "node_mask": obs["node_mask"],
                "action": act,
                "logp_a": logp_a,
                "reward": r_t,
                "h_agent": np.maximum(h_t[: env.n_act], h_t[env.tr_u_idx]),
                "vl": vl,
                "vh": vh,
                "d_term": 1.0 if term else 0.0,
            }
        )
        obs = next_obs
    dg_metrics = dgppo.update_from_episode(traj_dg, obs)
    assert np.isfinite(dg_metrics["loss_actor"]) and np.isfinite(dg_metrics["loss_vh"])

    # 4. MAPPO-Lagrangian rollout + update
    mappo = MAPPOLagrangianAgent(n_act=env.n_act, cfg=cfg, device=device)
    obs = env.reset(seed=103)
    traj_mp = []
    for _ in range(env.horizon):
        act, logp, vr, vc = mappo.sample_rollout_step(obs)
        next_obs, r_t, h_t, term, trunc, _ = env.step(act)
        traj_mp.append(
            {
                "obs_actor": obs["obs_actor"],
                "local_adj": obs["local_adj"],
                "actor_edge": obs["actor_edge"],
                "state_critic": obs["state_critic"],
                "z_edge": obs["z_edge"],
                "node_mask": obs["node_mask"],
                "action": act,
                "logp": logp,
                "reward": r_t,
                "cost": float(max(0.0, np.max(h_t))),
                "vr": vr,
                "vc": vc,
                "d_term": 1.0 if term else 0.0,
            }
        )
        obs = next_obs
    mp_metrics = mappo.update_from_episode(traj_mp)
    assert np.isfinite(mp_metrics["loss_actor"]) and mp_metrics["lambda_lag"] >= 0.0

    # 5. Single-Step Global Z_red Safety Layer MARL
    sl_agent = SingleStepSafetyLayerAgent(env.n_act, env.n_u, env.act_idx, cfg, device=device)
    sl_shield = SingleStepGlobalZRedShield(env)
    buf = GraphReplayBuffer(64, env.n_act, env.n_u, env.n_mon, topo_caches=env.topo_caches, device=device)
    obs = env.reset(seed=104)
    for _ in range(16):
        a_raw = sl_agent.select_raw_action(obs, explore_noise=0.1)
        a_proj = sl_shield.project_single_step(env, a_raw)
        next_obs, r_t, h_t, term, _, _ = env.step(a_proj)
        buf.add(obs, a_proj, r_t, h_t, next_obs, term)
        obs = next_obs
    sl_m = sl_agent.update(buf.sample(8))
    assert np.isfinite(sl_m["loss_qr"])

    # 6. Verify all 4 PG-DVMARL Ablation modes + 4 Stress Scenarios + LaTeX Table Export
    for ab_cfg in [
        {"use_lower_truncation": False},
        {"use_em_projection": False},
        {"use_impedance_bias": False},
        {"c_sh": 0.0, "c_inf": 0.0},
    ]:
        pg_ab = PGDVMARLAgent(
            env.n_act, env.n_u, env.act_idx, env.mon_idx, dict(cfg, **ab_cfg, policy_delay=1), device=device
        )
        m_ab = pg_ab.update(buf.sample(8))
        assert np.isfinite(m_ab["loss_actor"])

    # 7. Stress scenarios + Mann-Whitney U LaTeX export check
    pg_main = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, cfg, device=device)
    results = {"IEEE 1547 Droop": {}, "PG-DVMARL": {}}
    for sc in ["viability_trap", "n1_reconfig", "plug_and_play", "impedance_mismatch_20"]:
        results["IEEE 1547 Droop"][sc] = rollout_controller_on_scenario(
            cfg, lambda e, o: droop.select_action(e, o), False, sc, [201, 202]
        )
        results["PG-DVMARL"][sc] = rollout_controller_on_scenario(
            cfg, lambda e, o: pg_main.select_action(o, 0.0), True, sc, [201, 202]
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tex_paths = export_tsg_latex_tables(
            results=results,
            oracle_costs={"viability_trap": [opf_res["daily_cost_usd"], opf_res["daily_cost_usd"]]},
            cum_train_viols={},
            out_dir=tmpdir,
            grid_label="3-Phase Unbalanced IEEE 33-Bus",
        )
        assert os.path.exists(tex_paths["main_tex"])
        assert os.path.exists(tex_paths["stress_tex"])


def test_topology_switch_no_island_blackout() -> None:
    """Regression: switching topo_id 1 -> 0 must statelessly restore all non-tie lines (no blackout)."""
    import opendssdirect as dss

    env = ActiveDistributionNetworkEnv({"grid_name": "ieee33_unbalanced", "horizon": 24})
    # Simulate N-1 eval followed by return to nominal topology
    env.reset(seed=1, topo_id=1)
    env.reset(seed=2, topo_id=0)

    for ln in env.wrapper.all_non_tie_lines:
        dss.Circuit.SetActiveElement(f"Line.{ln}")
        assert bool(dss.CktElement.Enabled()), f"Non-tie line {ln} remained open after returning to topo_id=0!"
    for tln in env.wrapper.all_tie_lines:
        dss.Circuit.SetActiveElement(f"Line.{tln}")
        assert not bool(dss.CktElement.Enabled()), f"Tie line {tln} remained closed at topo_id=0!"

    vm = env.last_meas["v_mag_u"][:-1]
    pm = env.wrapper.phase_mask_u[:-1] > 0.5
    min_v = float(np.min(vm[pm]))
    assert min_v > 0.90, f"Island blackout detected after topo 1->0 reset: min_v={min_v:.4f} p.u."


def test_scenario4_noisy_edge_reaches_actor() -> None:
    """Regression: PGDVMARLAgent.select_action must not serve stale cached actor_edge for same topo_id."""
    cfg = {"grid_name": "ieee33_unbalanced", "horizon": 24}
    env = ActiveDistributionNetworkEnv(cfg)
    agent = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, cfg, device="cpu")
    with torch.no_grad():
        # Give physics bias non-trivial magnitude so edge perturbation visibly alters output
        agent.actor.gat1.phi_phys[-1].weight.normal_(0.0, 0.5)
        agent.actor.gat2.phi_phys[-1].weight.normal_(0.0, 0.5)
        agent.actor.head[-2].weight.normal_(0.0, 0.3)

    obs_clean = env.reset(seed=7, topo_id=0)
    a_clean = agent.select_action(obs_clean, explore_noise=0.0)

    obs_noisy = dict(obs_clean)
    obs_noisy["actor_edge"] = obs_clean["actor_edge"] * 1.5 + 0.5
    a_noisy = agent.select_action(obs_noisy, explore_noise=0.0)
    diff = float(np.max(np.abs(a_noisy - a_clean)))
    assert diff > 1e-4, f"Actor ignored updated actor_edge on same topo_id=0 (diff={diff:.3e})"


def test_plug_and_play_reconnection_obs_nonzero() -> None:
    """Regression: at t=60 DER reconnection, obs_actor must be refreshed with live non-zero values."""
    env = ActiveDistributionNetworkEnv({"grid_name": "ieee33_unbalanced", "horizon": 96})
    obs = env.reset(seed=55, topo_id=0)
    full_mask = np.ones(env.n_act, dtype=np.float32)
    drop_mask = full_mask.copy()
    drop_mask[0::4] = 0.0

    for t in range(61):
        if t == 40:
            env.set_plug_and_play_mask(drop_mask)
            obs = env._construct_obs_and_state()
            assert float(np.linalg.norm(obs["obs_actor"][0])) == 0.0
        elif t == 60:
            env.set_plug_and_play_mask(full_mask)
            obs = env._construct_obs_and_state()
            assert float(np.linalg.norm(obs["obs_actor"][0])) > 0.1
            assert float(np.sum(obs["obs_actor"][0, 3:6])) > 0.0
        obs, _, _, term, trunc, _ = env.step(np.zeros((env.n_act, 2), dtype=np.float32))
        assert not term


def test_mappo_lagrangian_bootstrap_last_obs() -> None:
    """Regression: MAPPOLagrangianAgent.update_from_episode accepts last_obs_dict for truncation bootstrap."""
    cfg = {"grid_name": "ieee33_unbalanced", "horizon": 12, "enable_shield": False}
    env = ActiveDistributionNetworkEnv(cfg)
    agent = MAPPOLagrangianAgent(env.n_act, cfg, device="cpu")
    obs = env.reset(seed=105)
    traj = []
    for _ in range(env.horizon):
        act, logp, vr, vc = agent.sample_rollout_step(obs)
        next_obs, r_t, h_t, term, trunc, _ = env.step(act)
        traj.append(
            {
                "obs_actor": obs["obs_actor"],
                "local_adj": obs["local_adj"],
                "actor_edge": obs["actor_edge"],
                "state_critic": obs["state_critic"],
                "z_edge": obs["z_edge"],
                "node_mask": obs["node_mask"],
                "action": act,
                "logp": logp,
                "reward": r_t,
                "cost": float(max(0.0, np.max(h_t))),
                "vr": vr,
                "vc": vc,
                "d_term": 1.0 if term else 0.0,
            }
        )
        obs = next_obs
    m = agent.update_from_episode(traj, obs)
    assert np.isfinite(m["loss_actor"]) and np.isfinite(m["loss_v"])


def test_matd3_lagrangian_and_mean_critic_and_seasons() -> None:
    """Smoke check for MATD3-Lagrangian, scalar mean HJI ablation, and 3 new seasonal profiles."""
    for sm in ("summer_overvoltage", "cloudy_volatile", "winter_duck_ev"):
        env_s = ActiveDistributionNetworkEnv({"grid_name": "ieee33_unbalanced", "horizon": 24, "stress_mode": sm})
        obs_s = env_s.reset(seed=33)
        assert obs_s["obs_actor"].shape == (env_s.n_act, 23)

    cfg = {"grid_name": "ieee33_unbalanced", "horizon": 24, "enable_shield": False, "policy_delay": 1}
    env = ActiveDistributionNetworkEnv(cfg)
    buf = GraphReplayBuffer(64, env.n_act, env.n_u, env.n_mon, topo_caches=env.topo_caches, device="cpu")
    mt = MATD3LagrangianAgent(env.n_act, env.n_u, env.act_idx, cfg, device="cpu")
    obs = env.reset(seed=44)
    for _ in range(12):
        act = mt.select_action(obs, explore_noise=0.05)
        no, r_t, h_t, term, _, _ = env.step(act)
        buf.add(obs, act, r_t, h_t, no, term)
        obs = no
    m_mt = mt.update(buf.sample(8))
    assert np.isfinite(m_mt["loss_actor"]) and np.isfinite(m_mt["loss_qc"]) and m_mt["lambda_lag"] >= 0.0

    pg_mean = PGDVMARLAgent(
        env.n_act, env.n_u, env.act_idx, env.mon_idx,
        dict(cfg, use_distributional_critic=False), device="cpu",
    )
    assert pg_mean.num_quantiles == 1
    m_pm = pg_mean.update(buf.sample(8))
    assert np.isfinite(m_pm["loss_actor"]) and np.isfinite(m_pm["loss_zh"])
