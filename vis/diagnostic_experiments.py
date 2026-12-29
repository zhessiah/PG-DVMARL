"""Physical & algorithmic diagnostic telemetry collectors for IEEE TSG figures and animations.

Respects the process-global OpenDSS singleton (`AGENTS.md` Rule 3):
  - Never keeps two `ActiveDistributionNetworkEnv` instances alive simultaneously.
  - Runs `CentralizedMultiPeriodOPFOracle` cleanly via its saved action replay inside a single env.
  - Saves compact `.npz` + `.json` archives under `out_dir/telemetry/`.
"""

from __future__ import annotations

import glob
import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..algos.pg_dvmarl import (
    PGDVMARLAgent,
    compute_cvar_from_quantiles,
    compute_smooth_estep_direction,
)
from ..baselines.ac_opf_oracle import (
    CentralizedMultiPeriodOPFOracle,
    DistributedADMMController,
    compute_full_cross_sensitivities,
    physical_pq_to_normalized_action,
)
from ..baselines.dgppo_baseline import DGPPOAgent
from ..baselines.droop_1547 import IEEE1547DroopController
from ..baselines.mappo_lagrangian import MAPPOLagrangianAgent
from ..baselines.safety_layer_marl import (
    SingleStepGlobalZRedShield,
    SingleStepSafetyLayerAgent,
)
from ..envs.adn_marl_env import ActiveDistributionNetworkEnv
from ..envs.kron_physics import build_topology_physics_cache
from ..shields.local_vvw_shield import solve_local_vvw_shield_2d
from .feeder_layout import FeederGraphSpec, build_feeder_layout, extract_full_circuit_snapshot


def _layout_to_dict(layout: FeederGraphSpec) -> Dict[str, Any]:
    return {
        "grid_name": layout.grid_name,
        "root_bus": layout.root_bus,
        "bus_names": layout.bus_names,
        "bus_coords": {k: [float(v[0]), float(v[1])] for k, v in layout.bus_coords.items()},
        "bus_elec_dist_ohm": {
            k: (None if not np.isfinite(v) else float(v)) for k, v in layout.bus_elec_dist_ohm.items()
        },
        "bus_kv_ln": {k: float(v) for k, v in layout.bus_kv_ln.items()},
        "bus_phases": {k: [int(p) for p in v] for k, v in layout.bus_phases.items()},
        "tree_edges": [[u, v, int(nph), ln] for u, v, nph, ln in layout.tree_edges],
        "tie_edges": [[u, v, int(nph), ln] for u, v, nph, ln in layout.tie_edges],
        "xfm_edges": [[u, v, tn] for u, v, tn in layout.xfm_edges],
        "der_info": layout.der_info,
        "cap_buses": list(layout.cap_buses),
    }


def _to_device_obs(obs: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "obs": torch.from_numpy(obs["obs_actor"]).unsqueeze(0).to(device, dtype=torch.float32),
        "local_adj": torch.from_numpy(obs["local_adj"]).unsqueeze(0).to(device, dtype=torch.float32),
        "actor_edge": torch.from_numpy(obs["actor_edge"]).unsqueeze(0).to(device, dtype=torch.float32),
        "state": torch.from_numpy(obs["state_critic"]).unsqueeze(0).to(device, dtype=torch.float32),
        "z_edge": torch.from_numpy(obs["z_edge"]).unsqueeze(0).to(device, dtype=torch.float32),
        "coup_mask": torch.from_numpy(obs["coup_mask"]).unsqueeze(0).to(device, dtype=torch.float32),
        "node_mask": torch.from_numpy(obs["node_mask"]).unsqueeze(0).to(device, dtype=torch.float32),
    }


def _extract_estep_telemetry(
    agent: PGDVMARLAgent,
    obs: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Extract 64-quantile distributional safety fan, CVaR barrier, and smooth E-step gates."""
    t_obs = _to_device_obs(obs, agent.device)
    act_mask = t_obs["node_mask"][:, : agent.n_act]
    with torch.no_grad():
        a_raw = agent.actor(t_obs["obs"], t_obs["local_adj"], t_obs["actor_edge"], act_mask)

    a_leaf = a_raw.detach().requires_grad_(True)
    q1 = agent.critic_r.q1_net(t_obs["state"], a_leaf, t_obs["z_edge"], t_obs["node_mask"]).sum()
    u_r = torch.autograd.grad(q1, a_leaf, retain_graph=False)[0]

    z1, z2 = agent.critic_h(t_obs["state"], a_leaf, t_obs["z_edge"], t_obs["node_mask"])
    z_pess = torch.maximum(z1, z2)
    z_sorted, _ = torch.sort(z_pess, dim=-1)
    b_cvar = compute_cvar_from_quantiles(z_pess, alpha=agent.alpha_cvar, cvar_weights=agent.cvar_weights)
    mon_mask = t_obs["node_mask"].index_select(dim=1, index=agent.mon_idx_tensor)
    l_safe = 0.5 * (F.relu(b_cvar + agent.delta_band) * mon_mask).pow(2).sum()
    u_b = -torch.autograd.grad(l_safe, a_leaf, retain_graph=False)[0]

    with torch.no_grad():
        d_star, sigma_loc, lam_i, eta_i = compute_smooth_estep_direction(
            u_r=u_r.detach(),
            u_b=u_b.detach(),
            b_cvar=b_cvar.detach(),
            coup_mask=t_obs["coup_mask"],
            act_mask=act_mask,
            delta_band=agent.delta_band,
        )
    return {
        "a_raw": a_raw[0].detach().cpu().numpy().astype(np.float32),
        "z_quantiles": z_sorted[0].detach().cpu().numpy().astype(np.float32),
        "b_cvar": b_cvar[0].detach().cpu().numpy().astype(np.float32),
        "u_r": u_r[0].detach().cpu().numpy().astype(np.float32),
        "u_b": u_b[0].detach().cpu().numpy().astype(np.float32),
        "d_star": d_star[0].detach().cpu().numpy().astype(np.float32),
        "sigma_loc": sigma_loc[0].detach().cpu().numpy().astype(np.float32),
        "lambda_i": lam_i[0].detach().cpu().numpy().astype(np.float32),
        "eta_i": eta_i[0].detach().cpu().numpy().astype(np.float32),
    }


def _solve_opf_schedule(cfg: Dict[str, Any], seed: int, topo_id: int = 0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run 2-iteration multi-period AC-SCA-OPF and return exact [H, N_act, 2] normalized actions."""
    import cvxpy as cp

    cfg_ns = dict(cfg)
    cfg_ns["enable_shield"] = False
    sim_env = ActiveDistributionNetworkEnv(cfg_ns)
    sim_env.reset(seed=seed, topo_id=topo_id)
    assert sim_env.profiles is not None

    H = sim_env.horizon
    n_act = sim_env.n_act
    dt_h = sim_env.dt_hours
    s_max = sim_env.der_bank.s_max
    has_pv = sim_env.der_bank.has_pv
    has_bess = sim_env.der_bank.has_bess
    e_cap = sim_env.der_bank.e_cap
    p_ch_rat = sim_env.der_bank.p_ch_rat
    p_dis_rat = sim_env.der_bank.p_dis_rat
    eta_ch = sim_env.der_bank.eta_ch
    eta_dis = sim_env.der_bank.eta_dis
    soc_min = sim_env.der_bank.soc_min
    soc_max = sim_env.der_bank.soc_max
    init_soc = sim_env.profiles.init_soc.copy()

    p_av_all = sim_env.profiles.pv_irrad[:H] * sim_env.der_bank.p_pv_peak[None, :]
    p_av_all[:, ~has_pv] = 0.0
    tou = sim_env.profiles.tou_price[:H] if sim_env.use_tou else np.zeros(H)

    s_p_full, s_q_full, pm_mon = compute_full_cross_sensitivities(sim_env, topo_id=topo_id)
    active_bus_ph = [(j, ph) for j in range(pm_mon.shape[0]) for ph in range(3) if pm_mon[j, ph]]
    m_v = len(active_bus_ph)
    sp_mat = np.array([s_p_full[j, ph, :] for (j, ph) in active_bus_ph], dtype=np.float64)
    sq_mat = np.array([s_q_full[j, ph, :] for (j, ph) in active_bus_ph], dtype=np.float64)
    s_tr_lim = 1.12 * sim_env.thermal.cfg.s_rated_kva

    p_ref = np.zeros((H, n_act), dtype=np.float64)
    q_ref = np.zeros((H, n_act), dtype=np.float64)

    for _ in range(2):
        sim_env.reset(seed=seed, topo_id=topo_id)
        v_traj = np.zeros((H, m_v), dtype=np.float64)
        p_sub_traj = np.zeros(H, dtype=np.float64)
        q_sub_traj = np.zeros(H, dtype=np.float64)
        for t in range(H):
            p_min_t, p_max_t, _, _ = sim_env.der_bank.compute_power_bounds(p_av_all[t])
            a_t = physical_pq_to_normalized_action(sim_env, p_ref[t], q_ref[t], p_min_t, p_max_t)
            _, _, _, _, _, info_t = sim_env.step(a_t)
            vm = sim_env.last_meas["v_mag_u"]
            v_traj[t] = np.array([vm[j, ph] for (j, ph) in active_bus_ph], dtype=np.float64)
            p_sub_traj[t] = info_t["p_sub_kw"]
            q_sub_traj[t] = float(sim_env.last_meas["q_sub_kvar"])

        p_pv = cp.Variable((H, n_act), nonneg=True)
        p_dis = cp.Variable((H, n_act), nonneg=True)
        p_ch = cp.Variable((H, n_act), nonneg=True)
        q_der = cp.Variable((H, n_act))
        soc = cp.Variable((H + 1, n_act))
        xi_v = cp.Variable((H, m_v), nonneg=True)
        xi_tr = cp.Variable(H, nonneg=True)
        p_tot = p_pv + p_dis - p_ch
        cons: List[Any] = [p_pv <= p_av_all]
        for i in range(n_act):
            if not has_bess[i]:
                cons += [p_dis[:, i] == 0.0, p_ch[:, i] == 0.0, soc[:, i] == 0.0]
            else:
                cons += [
                    soc[0, i] == float(init_soc[i]),
                    p_dis[:, i] <= float(p_dis_rat[i]),
                    p_ch[:, i] <= float(p_ch_rat[i]),
                    soc[1:, i] == soc[:-1, i] - (dt_h / float(e_cap[i])) * (p_dis[:, i] / eta_dis - eta_ch * p_ch[:, i]),
                    soc[1:, i] >= soc_min,
                    soc[1:, i] <= soc_max,
                ]
            cons.append(cp.SOC(np.full(H, float(s_max[i])), cp.vstack([p_tot[:, i], q_der[:, i]]), axis=0))
        dp = p_tot - p_ref
        dq = q_der - q_ref
        v_pred = v_traj + dp @ sp_mat.T + dq @ sq_mat.T
        cons += [v_pred <= sim_env.v_max - 0.0015 + xi_v, v_pred >= sim_env.v_min + 0.0015 - xi_v]
        p_sub_pred = p_sub_traj - 1.03 * cp.sum(dp, axis=1)
        q_sub_pred = q_sub_traj - 1.03 * cp.sum(dq, axis=1)
        cons.append(cp.SOC(np.full(H, s_tr_lim) + xi_tr, cp.vstack([p_sub_pred, q_sub_pred]), axis=0))
        econ_cost = dt_h * (
            tou @ p_sub_pred
            + sim_env.c_curt * cp.sum(p_av_all - p_pv)
            + sim_env.c_deg * cp.sum(p_dis + p_ch)
        )
        prob = cp.Problem(cp.Minimize(econ_cost + 5e5 * cp.sum(xi_v) + 50.0 * cp.sum(xi_tr)), cons)
        prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-6, tol_gap_rel=1e-6)
        if p_tot.value is not None and q_der.value is not None:
            p_ref = np.asarray(p_tot.value, dtype=np.float64)
            q_ref = np.asarray(q_der.value, dtype=np.float64)

    sim_env.reset(seed=seed, topo_id=topo_id)
    actions = np.zeros((H, n_act, 2), dtype=np.float32)
    for t in range(H):
        p_min_t, p_max_t, _, _ = sim_env.der_bank.compute_power_bounds(p_av_all[t])
        actions[t] = physical_pq_to_normalized_action(sim_env, p_ref[t], q_ref[t], p_min_t, p_max_t)
        sim_env.step(actions[t])
    return actions, {"p_ref": p_ref, "q_ref": q_ref}


def _rollout_full_telemetry(
    env: ActiveDistributionNetworkEnv,
    layout: FeederGraphSpec,
    policy_fn: Callable[[ActiveDistributionNetworkEnv, Dict[str, np.ndarray], int], np.ndarray],
    seed: int,
    topo_id: int = 0,
    enable_shield: bool = False,
    extra_step_fn: Optional[Callable[[ActiveDistributionNetworkEnv, Dict[str, np.ndarray], int], Dict[str, np.ndarray]]] = None,
    contingency_mode: bool = False,
) -> Dict[str, np.ndarray]:
    """Roll out a full 96-step episode capturing every bus, phase, branch, DER, and thermal state."""
    env.enable_shield = bool(enable_shield)
    obs = env.reset(seed=seed, topo_id=topo_id)
    assert env.profiles is not None

    H = env.horizon
    n_bus = len(layout.bus_names)
    n_br = len(layout.tree_edges) + len(layout.tie_edges)
    n_act = env.n_act

    v_bus_ph = np.full((H, n_bus, 3), np.nan, dtype=np.float32)
    v_bus_min = np.full((H, n_bus), np.nan, dtype=np.float32)
    v_bus_max = np.full((H, n_bus), np.nan, dtype=np.float32)
    v_bus_worst = np.full((H, n_bus), 1.0, dtype=np.float32)
    vuf_bus_pct = np.full((H, n_bus), np.nan, dtype=np.float32)
    br_enabled = np.zeros((H, n_br), dtype=bool)
    br_loading_pct = np.zeros((H, n_br), dtype=np.float32)
    br_p_kw = np.zeros((H, n_br), dtype=np.float32)

    p_der_kw = np.zeros((H, n_act), dtype=np.float32)
    q_der_kvar = np.zeros((H, n_act), dtype=np.float32)
    p_pv_avail = np.zeros((H, n_act), dtype=np.float32)
    soc_all = np.zeros((H, n_act), dtype=np.float32)
    act_mask_hist = np.ones((H, n_act), dtype=bool)

    v_min_env = np.zeros(H, dtype=np.float32)
    v_max_env = np.zeros(H, dtype=np.float32)
    v_viol_flag = np.zeros(H, dtype=bool)
    max_v_viol = np.zeros(H, dtype=np.float32)
    max_vuf = np.zeros(H, dtype=np.float32)
    theta_oil = np.zeros(H, dtype=np.float32)
    theta_hs = np.zeros(H, dtype=np.float32)
    p_sub_kw = np.zeros(H, dtype=np.float32)
    s_tr_kva = np.zeros(H, dtype=np.float32)
    step_cost = np.zeros(H, dtype=np.float32)
    shield_rate = np.zeros(H, dtype=np.float32)
    pv_curt_kw = np.zeros(H, dtype=np.float32)
    ev_total_kw = np.zeros(H, dtype=np.float32)
    tou_price = np.zeros(H, dtype=np.float32)
    load_total_kw = np.zeros(H, dtype=np.float32)
    topo_id_hist = np.zeros(H, dtype=np.int32)

    extras_acc: Dict[str, List[np.ndarray]] = {}
    full_mask = np.ones(n_act, dtype=np.float32)
    drop_mask = full_mask.copy()
    drop_mask[0::4] = 0.0

    for t in range(H):
        if contingency_mode:
            if t == 32:
                env.current_topo_id = 1
                env.wrapper.apply_topology(1)
                c1 = env.topo_caches[1]
                env.shield.update_sensitivities(
                    s_p=c1.s_p_act,
                    s_q=c1.s_q_act,
                    phase_mask_act=env.wrapper.phase_mask_u[:n_act],
                )
                obs = env._construct_obs_and_state()
            elif t == 46:
                env.set_plug_and_play_mask(drop_mask)
                obs = env._construct_obs_and_state()
            elif t == 64:
                env.set_plug_and_play_mask(full_mask)
                obs = env._construct_obs_and_state()

        topo_id_hist[t] = env.current_topo_id
        act_mask_hist[t] = env.node_mask_u[:n_act] > 0.5
        p_pv_avail[t] = env._get_current_pv_avail(t).astype(np.float32)
        ev_total_kw[t] = float(np.sum(env.profiles.ev_kw[t]))
        tou_price[t] = float(env.profiles.tou_price[t])

        if extra_step_fn is not None:
            ex = extra_step_fn(env, obs, t)
            for k, arr in ex.items():
                extras_acc.setdefault(k, []).append(arr)

        act = policy_fn(env, obs, t)
        q_load_t = env.q_load_u[:n_act].copy()
        load_total_kw[t] = float(np.sum(env.p_load_u[:-1]))
        obs, _, _, term, trunc, info = env.step(act)

        snap = extract_full_circuit_snapshot(env, layout)
        v_bus_ph[t] = snap["v_bus_ph"]
        v_bus_min[t] = snap["v_bus_min"]
        v_bus_max[t] = snap["v_bus_max"]
        v_bus_worst[t] = snap["v_bus_worst"]
        vuf_bus_pct[t] = snap["vuf_bus_pct"]
        br_enabled[t] = snap["br_enabled"]
        br_loading_pct[t] = snap["br_loading_pct"]
        br_p_kw[t] = snap["br_p_kw"]

        p_der_kw[t] = env.p_safe_prev_act.astype(np.float32)
        q_der_kvar[t] = (env.q_net_prev_act + q_load_t).astype(np.float32)
        soc_all[t] = env.der_bank.soc.astype(np.float32)

        pm = env.wrapper.phase_mask_u[:-1] > 0.5
        va = env.last_meas["v_mag_u"][:-1][pm]
        v_min_env[t] = float(np.min(va)) if va.size > 0 else 1.0
        v_max_env[t] = float(np.max(va)) if va.size > 0 else 1.0
        v_viol_flag[t] = bool(info["v_violated"])
        max_v_viol[t] = float(info["max_v_viol_pu"])
        max_vuf[t] = float(100.0 * info["max_vuf"])
        theta_oil[t] = float(info["theta_oil_c"])
        theta_hs[t] = float(info["theta_hs_c"])
        p_sub_kw[t] = float(info["p_sub_kw"])
        s_tr_kva[t] = float(env.last_meas["s_tr_kva"])
        step_cost[t] = float(info["step_cost_usd"])
        shield_rate[t] = float(info["shield_trigger_rate"])
        pv_curt_kw[t] = float(info["pv_curt_kw"])

        if term or trunc:
            break

    out: Dict[str, np.ndarray] = {
        "v_bus_ph": v_bus_ph,
        "v_bus_min": v_bus_min,
        "v_bus_max": v_bus_max,
        "v_bus_worst": v_bus_worst,
        "vuf_bus_pct": vuf_bus_pct,
        "br_enabled": br_enabled,
        "br_loading_pct": br_loading_pct,
        "br_p_kw": br_p_kw,
        "p_der_kw": p_der_kw,
        "q_der_kvar": q_der_kvar,
        "p_pv_avail": p_pv_avail,
        "soc_all": soc_all,
        "act_mask_hist": act_mask_hist,
        "v_min_env": v_min_env,
        "v_max_env": v_max_env,
        "v_viol_flag": v_viol_flag,
        "max_v_viol": max_v_viol,
        "max_vuf": max_vuf,
        "theta_oil": theta_oil,
        "theta_hs": theta_hs,
        "p_sub_kw": p_sub_kw,
        "s_tr_kva": s_tr_kva,
        "step_cost": step_cost,
        "shield_rate": shield_rate,
        "pv_curt_kw": pv_curt_kw,
        "ev_total_kw": ev_total_kw,
        "tou_price": tou_price,
        "load_total_kw": load_total_kw,
        "topo_id_hist": topo_id_hist,
    }
    for k, lst in extras_acc.items():
        out[k] = np.stack(lst, axis=0)
    return out


def _save_nested_npz(path: str, data: Dict[str, Dict[str, np.ndarray]]) -> None:
    flat: Dict[str, np.ndarray] = {}
    for m_key, sub in data.items():
        for k, arr in sub.items():
            flat[f"{m_key}__{k}"] = arr
    np.savez_compressed(path, **flat)


def run_exp1_ieee33_24h_deep_telemetry(
    cfg: Dict[str, Any],
    ckpt_map: Dict[str, str],
    out_dir: str,
    device: torch.device,
    seed: int = 80000,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    """Exp 1: 96-step full spatial, thermal, BESS SoC, 64-quantile CVaR & E-step telemetry on IEEE 33-bus."""
    tel_dir = os.path.join(out_dir, "telemetry")
    os.makedirs(tel_dir, exist_ok=True)

    print(f"[Exp1] Solving AC-OPF Oracle schedule (seed={seed})...")
    opf_actions, _ = _solve_opf_schedule(cfg, seed=seed, topo_id=0)

    env = ActiveDistributionNetworkEnv(cfg)
    layout = build_feeder_layout(env)
    with open(os.path.join(tel_dir, "ieee33_layout.json"), "w", encoding="utf-8") as f:
        json.dump(_layout_to_dict(layout), f, indent=2)

    all_runs: Dict[str, Dict[str, np.ndarray]] = {}

    print("[Exp1] Rolling out AC-OPF (Oracle)...")
    all_runs["ac_opf"] = _rollout_full_telemetry(
        env, layout, lambda e, o, t: opf_actions[t], seed=seed, enable_shield=False
    )

    print("[Exp1] Rolling out IEEE 1547 Droop...")
    droop = IEEE1547DroopController()
    all_runs["droop"] = _rollout_full_telemetry(
        env, layout, lambda e, o, t: droop.select_action(e, o), seed=seed, enable_shield=False
    )

    print("[Exp1] Rolling out Distributed ADMM...")
    admm = DistributedADMMController()
    all_runs["admm"] = _rollout_full_telemetry(
        env, layout, lambda e, o, t: admm.select_action(e), seed=seed, enable_shield=False
    )

    if ckpt_map.get("sl") and os.path.exists(ckpt_map["sl"]):
        print("[Exp1] Rolling out Single-Step Safety Layer...")
        sl_ag = SingleStepSafetyLayerAgent(env.n_act, env.n_u, env.act_idx, cfg, device=device)
        sl_ag.load_state_dict(torch.load(ckpt_map["sl"], map_location=device, weights_only=False))
        sl_sh = SingleStepGlobalZRedShield(env)
        all_runs["safety_layer"] = _rollout_full_telemetry(
            env,
            layout,
            lambda e, o, t: sl_sh.project_single_step(e, sl_ag.select_raw_action(o, 0.0)),
            seed=seed,
            enable_shield=False,
        )

    if ckpt_map.get("mappo") and os.path.exists(ckpt_map["mappo"]):
        print("[Exp1] Rolling out MAPPO-Lagrangian...")
        mp_ag = MAPPOLagrangianAgent(env.n_act, cfg, device=device)
        mp_ag.load_state_dict(torch.load(ckpt_map["mappo"], map_location=device, weights_only=False))
        all_runs["mappo_lag"] = _rollout_full_telemetry(
            env, layout, lambda e, o, t: mp_ag.select_action(o, deterministic=True), seed=seed, enable_shield=False
        )

    if ckpt_map.get("dgppo5x") and os.path.exists(ckpt_map["dgppo5x"]):
        print("[Exp1] Rolling out DGPPO (5x)...")
        dg_ag = DGPPOAgent(env.n_act, cfg, device=device)
        dg_ag.load_state_dict(torch.load(ckpt_map["dgppo5x"], map_location=device, weights_only=False))
        all_runs["dgppo_5x"] = _rollout_full_telemetry(
            env, layout, lambda e, o, t: dg_ag.select_action(o, deterministic=True), seed=seed, enable_shield=False
        )

    if ckpt_map.get("pg") and os.path.exists(ckpt_map["pg"]):
        print("[Exp1] Rolling out PG-DVMARL (with 64-quantile CVaR & E-step gradients)...")
        pg_ag = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, cfg, device=device)
        pg_ag.load_state_dict(torch.load(ckpt_map["pg"], map_location=device, weights_only=False))
        all_runs["pg_dvmarl"] = _rollout_full_telemetry(
            env,
            layout,
            lambda e, o, t: pg_ag.select_action(o, explore_noise=0.0),
            seed=seed,
            enable_shield=True,
            extra_step_fn=lambda e, o, t: _extract_estep_telemetry(pg_ag, o),
        )

    if ckpt_map.get("mean_critic") and os.path.exists(ckpt_map["mean_critic"]):
        print("[Exp1] Rolling out w/o Distributional CVaR (Scalar Huber HJI)...")
        mc_cfg = dict(cfg, use_distributional_critic=False)
        mc_ag = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, mc_cfg, device=device)
        mc_ag.load_state_dict(torch.load(ckpt_map["mean_critic"], map_location=device, weights_only=False))
        all_runs["ab_mean_critic"] = _rollout_full_telemetry(
            env,
            layout,
            lambda e, o, t: mc_ag.select_action(o, explore_noise=0.0),
            seed=seed,
            enable_shield=True,
            extra_step_fn=lambda e, o, t: _extract_estep_telemetry(mc_ag, o),
        )

    if ckpt_map.get("no_trunc") and os.path.exists(ckpt_map["no_trunc"]):
        print("[Exp1] Rolling out w/o Lower Truncation...")
        nt_cfg = dict(cfg, use_lower_truncation=False)
        nt_ag = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, nt_cfg, device=device)
        nt_ag.load_state_dict(torch.load(ckpt_map["no_trunc"], map_location=device, weights_only=False))
        all_runs["ab_no_trunc"] = _rollout_full_telemetry(
            env, layout, lambda e, o, t: nt_ag.select_action(o, explore_noise=0.0), seed=seed, enable_shield=True
        )

    # Save metadata summary
    meta = {
        "seed": seed,
        "methods": list(all_runs.keys()),
        "summary": {
            m: {
                "vvr_pct": float(100.0 * np.mean(r["v_viol_flag"])),
                "cost_usd": float(np.sum(r["step_cost"])),
                "max_theta_hs_c": float(np.max(r["theta_hs"])),
                "max_vuf_pct": float(np.max(r["max_vuf"])),
            }
            for m, r in all_runs.items()
        },
        "has_bess": env.der_bank.has_bess.tolist(),
        "der_types": env.der_bank.der_types.tolist(),
        "s_max_kva": env.der_bank.s_max.tolist(),
        "act_buses": list(env.wrapper.act_buses),
    }
    with open(os.path.join(tel_dir, "exp1_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    _save_nested_npz(os.path.join(tel_dir, "exp1_ieee33_24h.npz"), all_runs)
    return _layout_to_dict(layout), all_runs


def run_exp2_pq_shield_and_em_landscape(
    cfg: Dict[str, Any],
    pg_ckpt: str,
    out_dir: str,
    device: torch.device,
    target_der_idx: int = 10,
    seed: int = 80000,
    grid_res: int = 29,
) -> Dict[str, np.ndarray]:
    """Exp 2: 2D (P, Q) inverter capability circle, KKT shield geometry & smooth E-M vector field."""
    tel_dir = os.path.join(out_dir, "telemetry")
    os.makedirs(tel_dir, exist_ok=True)
    if not (pg_ckpt and os.path.exists(pg_ckpt)):
        print("[Exp2] Skipping (no PG checkpoint)")
        return {}

    print(f"[Exp2] Computing 2D (P,Q) shield + E-M landscape at DER idx={target_der_idx} (grid={grid_res}x{grid_res})...")
    env = ActiveDistributionNetworkEnv(cfg)
    pg_ag = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, cfg, device=device)
    pg_ag.load_state_dict(torch.load(pg_ckpt, map_location=device, weights_only=False))

    env.enable_shield = True
    obs = env.reset(seed=seed, topo_id=0)
    H = env.horizon
    i_t = int(target_der_idx)
    sm = float(env.der_bank.s_max[i_t])
    pm_i = env.wrapper.phase_mask_u[i_t] > 0.5
    n_ph = int(np.sum(pm_i))

    # Normalized action grid [-1, 1]^2
    lin = np.linspace(-1.0, 1.0, grid_res, dtype=np.float32)
    ap_g, aq_g = np.meshgrid(lin, lin)
    grid_flat = np.stack([ap_g.ravel(), aq_g.ravel()], axis=-1)  # [G^2, 2]
    bsz = grid_flat.shape[0]
    grid_t = torch.from_numpy(grid_flat).to(device)

    # Probe points in physical normalized box for illustrating exact KKT projections
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    probe_pq = np.stack([1.18 * sm * np.cos(angles), 1.18 * sm * np.sin(angles)], axis=-1).astype(np.float32)

    p_min_h = np.zeros(H, dtype=np.float32)
    p_max_h = np.zeros(H, dtype=np.float32)
    p_safe_h = np.zeros(H, dtype=np.float32)
    q_safe_h = np.zeros(H, dtype=np.float32)
    a_exec_h = np.zeros((H, 2), dtype=np.float32)
    a_coef_h = np.zeros((H, 2 * n_ph), dtype=np.float32)
    b_coef_h = np.zeros((H, 2 * n_ph), dtype=np.float32)
    c_coef_h = np.zeros((H, 2 * n_ph), dtype=np.float32)
    probe_proj_h = np.zeros((H, len(probe_pq), 2), dtype=np.float32)

    qr_field = np.zeros((H, grid_res, grid_res), dtype=np.float32)
    bc_field = np.zeros((H, grid_res, grid_res), dtype=np.float32)
    ur_field = np.zeros((H, grid_res, grid_res, 2), dtype=np.float32)
    ub_field = np.zeros((H, grid_res, grid_res, 2), dtype=np.float32)
    dstar_field = np.zeros((H, grid_res, grid_res, 2), dtype=np.float32)
    raw_lag_field = np.zeros((H, grid_res, grid_res, 2), dtype=np.float32)
    sigma_h = np.zeros(H, dtype=np.float32)
    lam_h = np.zeros(H, dtype=np.float32)
    eta_h = np.zeros(H, dtype=np.float32)

    for t in range(H):
        p_pv_av = env._get_current_pv_avail(t)
        p_min, p_max, _, _ = env.der_bank.compute_power_bounds(p_pv_av)
        p_min_h[t] = float(p_min[i_t])
        p_max_h[t] = float(p_max[i_t])

        # Exact LocalVVWShield half-spaces at bus i_t (identical formula to local_vvw_shield.py)
        sp_i = env.shield.s_p[i_t, pm_i]
        sq_i = env.shield.s_q[i_t, pm_i]
        vp_i = env.last_meas["v_mag_u"][i_t, pm_i]
        dp_base = float(env.p_load_u[i_t] + env.p_net_prev_act[i_t])
        dq_base = float(env.q_load_u[i_t] + env.q_net_prev_act[i_t])
        v0 = vp_i - sp_i * dp_base - sq_i * dq_base
        a_i = np.concatenate([sp_i, -sp_i], axis=0)
        b_i = np.concatenate([sq_i, -sq_i], axis=0)
        c_i = np.concatenate([env.shield.v_hi - v0, v0 - env.shield.v_lo], axis=0)
        a_coef_h[t] = a_i.astype(np.float32)
        b_coef_h[t] = b_i.astype(np.float32)
        c_coef_h[t] = c_i.astype(np.float32)

        for kp, (pp, qq) in enumerate(probe_pq):
            ps, qs, _ = solve_local_vvw_shield_2d(
                float(pp), float(qq), float(p_min[i_t]), float(p_max[i_t]), sm, a_i, b_i, c_i, dv_ref=env.dv_ref
            )
            probe_proj_h[t, kp] = [ps, qs]

        a_pi = pg_ag.select_action(obs, explore_noise=0.0)
        a_exec_h[t] = a_pi[i_t]

        # Batched Critic landscape over 2D action slice of target DER i_t (holding other DERs fixed at a_pi)
        t_obs = _to_device_obs(obs, device)
        state_b = t_obs["state"].expand(bsz, -1, -1)
        z_edge_b = t_obs["z_edge"]  # [1, N_U, N_U, 18] broadcasts in GAT layer!
        nmask_b = t_obs["node_mask"].expand(bsz, -1)
        coup_b = t_obs["coup_mask"].expand(bsz, -1, -1)
        amask_b = nmask_b[:, : env.n_act]

        a_base = torch.from_numpy(a_pi).to(device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1, -1).clone()
        a_base[:, i_t, :] = grid_t
        a_leaf = a_base.detach().requires_grad_(True)

        q_vec = pg_ag.critic_r.q1_net(state_b, a_leaf, z_edge_b, nmask_b).squeeze(-1)
        u_r_all = torch.autograd.grad(q_vec.sum(), a_leaf, retain_graph=False)[0]

        z1, z2 = pg_ag.critic_h(state_b, a_leaf, z_edge_b, nmask_b)
        b_cvar = compute_cvar_from_quantiles(torch.maximum(z1, z2), alpha=pg_ag.alpha_cvar, cvar_weights=pg_ag.cvar_weights)
        mon_mask = nmask_b.index_select(dim=1, index=pg_ag.mon_idx_tensor)
        l_safe = 0.5 * (F.relu(b_cvar + pg_ag.delta_band) * mon_mask).pow(2).sum()
        u_b_all = -torch.autograd.grad(l_safe, a_leaf, retain_graph=False)[0]

        with torch.no_grad():
            d_all, sig_all, lam_all, eta_all = compute_smooth_estep_direction(
                u_r=u_r_all.detach(),
                u_b=u_b_all.detach(),
                b_cvar=b_cvar.detach(),
                coup_mask=coup_b,
                act_mask=amask_b,
                delta_band=pg_ag.delta_band,
            )
            # Effective risk coupled to DER i_t
            coup_i = coup_b[:, i_t, :] > 0.5
            b_eff_i = torch.where(coup_i, b_cvar, torch.full_like(b_cvar, -1e4)).max(dim=-1).values
            raw_lag = u_r_all[:, i_t, :] + 10.0 * u_b_all[:, i_t, :]
            rl_n = torch.linalg.vector_norm(raw_lag, dim=-1, keepdim=True).clamp(min=1e-8)
            raw_lag_u = raw_lag / rl_n

            qr_field[t] = q_vec.detach().cpu().numpy().reshape(grid_res, grid_res)
            bc_field[t] = b_eff_i.detach().cpu().numpy().reshape(grid_res, grid_res)
            ur_field[t] = u_r_all[:, i_t, :].detach().cpu().numpy().reshape(grid_res, grid_res, 2)
            ub_field[t] = u_b_all[:, i_t, :].detach().cpu().numpy().reshape(grid_res, grid_res, 2)
            dstar_field[t] = d_all[:, i_t, :].detach().cpu().numpy().reshape(grid_res, grid_res, 2)
            raw_lag_field[t] = raw_lag_u.detach().cpu().numpy().reshape(grid_res, grid_res, 2)

            # Gate telemetry at executed action a_pi[i_t]
            idx_c = int(np.argmin(np.sum((grid_flat - a_pi[i_t : i_t + 1]) ** 2, axis=-1)))
            sigma_h[t] = float(sig_all[idx_c, i_t].item())
            lam_h[t] = float(lam_all[idx_c, i_t].item())
            eta_h[t] = float(eta_all[idx_c, i_t].item())

        q_load_t = float(env.q_load_u[i_t])
        obs, _, _, term, trunc, _ = env.step(a_pi)
        p_safe_h[t] = float(env.p_safe_prev_act[i_t])
        q_safe_h[t] = float(env.q_net_prev_act[i_t] + q_load_t)
        if term or trunc:
            break

    data = {
        "target_bus": np.array(env.wrapper.act_buses[i_t]),
        "s_max": np.array(sm, dtype=np.float32),
        "lin": lin,
        "probe_pq": probe_pq,
        "p_min": p_min_h,
        "p_max": p_max_h,
        "p_safe": p_safe_h,
        "q_safe": q_safe_h,
        "a_exec": a_exec_h,
        "a_coef": a_coef_h,
        "b_coef": b_coef_h,
        "c_coef": c_coef_h,
        "probe_proj": probe_proj_h,
        "qr_field": qr_field,
        "bc_field": bc_field,
        "ur_field": ur_field,
        "ub_field": ub_field,
        "dstar_field": dstar_field,
        "raw_lag_field": raw_lag_field,
        "sigma": sigma_h,
        "lam": lam_h,
        "eta": eta_h,
    }
    np.savez_compressed(os.path.join(tel_dir, "exp2_pq_em_landscape.npz"), **data)
    return data


@torch.no_grad()
def _extract_gat_attn_weights(
    agent: PGDVMARLAgent,
    obs: Dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    """Compute exact layer-2 multi-head attention weights `[H, N_U, N_U]` from safety critic Z1."""
    t_obs = _to_device_obs(obs, device)
    amask = t_obs["node_mask"][:, : agent.n_act]
    a_pi = agent.actor(t_obs["obs"], t_obs["local_adj"], t_obs["actor_edge"], amask)
    bb = agent.critic_h.z1_net.backbone
    z_edge = t_obs["z_edge"]
    nmask = t_obs["node_mask"]
    bsz, n_u = 1, bb.n_u
    act_full = bb._embed_actions_full(a_pi, bsz) * nmask.unsqueeze(-1)
    h = bb.node_encoder(torch.cat([t_obs["state"], act_full], dim=-1)) * nmask.unsqueeze(-1)
    h = bb.layer1(h, z_edge, nmask, use_impedance_bias=bb.use_impedance_bias)

    lyr = bb.layer2
    nh, hd = lyr.num_heads, lyr.head_dim
    q = lyr.w_q(h).view(bsz, n_u, nh, hd).transpose(1, 2)
    k = lyr.w_k(h).view(bsz, n_u, nh, hd).transpose(1, 2)
    logits = torch.matmul(q, k.transpose(-2, -1)) * lyr.scale
    if bb.use_impedance_bias:
        phys_bias = (lyr.phi_phys(z_edge[0]) * lyr.beta_phys.view(1, 1, nh)).permute(2, 0, 1).unsqueeze(0)
        logits = logits + phys_bias
    valid_j = nmask.unsqueeze(1) > 0.5
    eye = torch.eye(n_u, device=device, dtype=torch.bool).unsqueeze(0)
    valid_j = valid_j | eye
    logits = logits.masked_fill(~valid_j.unsqueeze(1), -1e9)
    attn = torch.softmax(logits, dim=-1)[0]  # [H, N_U, N_U]
    return attn.cpu().numpy().astype(np.float32)


def run_exp3_gat_attention_and_contingency(
    cfg: Dict[str, Any],
    ckpt_map: Dict[str, str],
    out_dir: str,
    device: torch.device,
    seed: int = 80000,
) -> Dict[str, Any]:
    """Exp 3: GAT attention vs Kron coupling, parametric Z mismatch sweep, & live cascading contingency."""
    tel_dir = os.path.join(out_dir, "telemetry")
    os.makedirs(tel_dir, exist_ok=True)
    env = ActiveDistributionNetworkEnv(cfg)
    layout = build_feeder_layout(env)

    # (a) Attention vs Kron Coupling (Nominal vs N-1 topo_id=1)
    print("[Exp3a] Extracting GAT attention & Kron coupling matrices (Nominal vs N-1)...")
    attn_data: Dict[str, np.ndarray] = {"entity_names": np.array(env.wrapper.u_entity_names)}
    for tid, tlabel in ((0, "nom"), (1, "n1")):
        cache = env.topo_caches[tid]
        n_u = env.n_u
        frob_ij = np.linalg.norm(cache.z_red_pu.reshape(n_u, n_u, 9), ord=2, axis=-1)
        frob_jj = np.maximum(1e-12, np.diag(frob_ij))
        attn_data[f"kron_ratio_{tlabel}"] = (frob_ij / frob_jj[None, :]).astype(np.float32)

        obs = env.reset(seed=seed, topo_id=tid)
        # Advance to solar peak (t=48) or EV peak (t=78)
        for _ in range(78):
            obs, _, _, _, _, _ = env.step(np.zeros((env.n_act, 2), dtype=np.float32))
        if ckpt_map.get("pg") and os.path.exists(ckpt_map["pg"]):
            pg_ag = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, cfg, device=device)
            pg_ag.load_state_dict(torch.load(ckpt_map["pg"], map_location=device, weights_only=False))
            attn_data[f"pg_attn_{tlabel}"] = _extract_gat_attn_weights(pg_ag, obs, device)
        if ckpt_map.get("plain_gat") and os.path.exists(ckpt_map["plain_gat"]):
            pl_cfg = dict(cfg, use_impedance_bias=False)
            pl_ag = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, pl_cfg, device=device)
            pl_ag.load_state_dict(torch.load(ckpt_map["plain_gat"], map_location=device, weights_only=False))
            attn_data[f"plain_attn_{tlabel}"] = _extract_gat_attn_weights(pl_ag, obs, device)
    np.savez_compressed(os.path.join(tel_dir, "exp3a_gat_attention.npz"), **attn_data)

    # (b) Parametric Impedance Mismatch Sweep (0% to +/-30%)
    print("[Exp3b] Running parametric impedance mismatch sweep (0% to +/-30%)...")
    noise_levels = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    sweep_seeds = [seed + i for i in range(5)]
    sweep_res: Dict[str, Dict[str, List[List[float]]]] = {}

    pg_ag_sw = None
    if ckpt_map.get("pg") and os.path.exists(ckpt_map["pg"]):
        pg_ag_sw = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, cfg, device=device)
        pg_ag_sw.load_state_dict(torch.load(ckpt_map["pg"], map_location=device, weights_only=False))
    pl_ag_sw = None
    if ckpt_map.get("plain_gat") and os.path.exists(ckpt_map["plain_gat"]):
        pl_ag_sw = PGDVMARLAgent(
            env.n_act, env.n_u, env.act_idx, env.mon_idx, dict(cfg, use_impedance_bias=False), device=device
        )
        pl_ag_sw.load_state_dict(torch.load(ckpt_map["plain_gat"], map_location=device, weights_only=False))
    sl_ag_sw = None
    if ckpt_map.get("sl") and os.path.exists(ckpt_map["sl"]):
        sl_ag_sw = SingleStepSafetyLayerAgent(env.n_act, env.n_u, env.act_idx, cfg, device=device)
        sl_ag_sw.load_state_dict(torch.load(ckpt_map["sl"], map_location=device, weights_only=False))

    admm_sw = DistributedADMMController()
    for eps in noise_levels:
        rng_z = np.random.default_rng(202604 + int(eps * 1000))
        env.topo_caches[0] = build_topology_physics_cache(
            env.wrapper, topo_id=0, k_hop=env.k_hop, tau_z=env.tau_z, z_noise_scale=eps, rng=rng_z
        )
        env.wrapper.apply_topology(0)
        sl_sh_eps = SingleStepGlobalZRedShield(env) if sl_ag_sw is not None else None

        methods_sw: List[Tuple[str, Callable, bool]] = [
            ("Distributed ADMM", lambda e, o: admm_sw.select_action(e), False),
        ]
        if sl_ag_sw is not None and sl_sh_eps is not None:
            methods_sw.append(
                ("Single-Step Safety Layer", lambda e, o, _a=sl_ag_sw, _s=sl_sh_eps: _s.project_single_step(e, _a.select_raw_action(o, 0.0)), False)
            )
        if pl_ag_sw is not None:
            methods_sw.append(
                ("w/o Impedance Bias", lambda e, o, _a=pl_ag_sw: _a.select_action(o, explore_noise=0.0), True)
            )
        if pg_ag_sw is not None:
            methods_sw.append(
                ("PG-DVMARL", lambda e, o, _a=pg_ag_sw: _a.select_action(o, explore_noise=0.0), True)
            )

        for mname, pol, use_sh in methods_sw:
            env.enable_shield = use_sh
            vs, cs = [], []
            for sd in sweep_seeds:
                obs = env.reset(seed=sd, topo_id=0)
                vv = 0
                tc = 0.0
                for _ in range(env.horizon):
                    obs, _, _, term, trunc, info = env.step(pol(env, obs))
                    vv += int(info["v_violated"])
                    tc += float(info["step_cost_usd"])
                    if term or trunc:
                        break
                vs.append(100.0 * vv / float(env.horizon))
                cs.append(tc)
            sweep_res.setdefault(mname, {"vvr_pct": [], "cost_usd": []})
            sweep_res[mname]["vvr_pct"].append(vs)
            sweep_res[mname]["cost_usd"].append(cs)

    # Restore clean nominal cache
    env.topo_caches[0] = build_topology_physics_cache(env.wrapper, topo_id=0, k_hop=env.k_hop, tau_z=env.tau_z)
    env.topo_caches[1] = build_topology_physics_cache(env.wrapper, topo_id=1, k_hop=env.k_hop, tau_z=env.tau_z)
    with open(os.path.join(tel_dir, "exp3b_znoise_sweep.json"), "w", encoding="utf-8") as f:
        json.dump({"noise_levels_pct": [int(round(e * 100)) for e in noise_levels], "results": sweep_res}, f, indent=2)

    # (c) Live Mid-Episode Cascading Contingency Rollout (t=32 N-1 fault + t=46..63 DER dropout)
    print("[Exp3c] Rolling out live cascading N-1 + Plug-and-Play contingency...")
    cont_runs: Dict[str, Dict[str, np.ndarray]] = {}
    droop = IEEE1547DroopController()
    cont_runs["droop"] = _rollout_full_telemetry(
        env, layout, lambda e, o, t: droop.select_action(e, o), seed=seed, enable_shield=False, contingency_mode=True
    )
    if sl_ag_sw is not None:
        # Update SingleStepGlobalZRedShield on topology switch dynamically
        sh_by_tid = {
            0: SingleStepGlobalZRedShield(env),
        }
        orig_tid = env.current_topo_id
        env.current_topo_id = 1
        sh_by_tid[1] = SingleStepGlobalZRedShield(env)
        env.current_topo_id = orig_tid

        def _sl_cont(e: ActiveDistributionNetworkEnv, o: Dict[str, np.ndarray], t: int) -> np.ndarray:
            sh = sh_by_tid.get(e.current_topo_id, sh_by_tid[0])
            return sh.project_single_step(e, sl_ag_sw.select_raw_action(o, 0.0))

        cont_runs["safety_layer"] = _rollout_full_telemetry(
            env, layout, _sl_cont, seed=seed, enable_shield=False, contingency_mode=True
        )
    if pg_ag_sw is not None:
        cont_runs["pg_dvmarl"] = _rollout_full_telemetry(
            env,
            layout,
            lambda e, o, t: pg_ag_sw.select_action(o, explore_noise=0.0),
            seed=seed,
            enable_shield=True,
            contingency_mode=True,
        )
    _save_nested_npz(os.path.join(tel_dir, "exp3c_contingency.npz"), cont_runs)
    return {"attn": attn_data, "znoise": sweep_res, "cont_runs": cont_runs}


def _collect_sensitivity_summary(v4_dir: str) -> Dict[str, Any]:
    """Aggregate all P3 sensitivity training metrics (3 seeds each) into plotting structure."""
    sens_root = os.path.join(v4_dir, "p3_sensitivity33")

    def _read_group(names: List[str], x_vals: List[float], fallback_g10: bool = True) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {
            "x": x_vals, "vvr_mean": [], "vvr_std": [], "cost_mean": [], "cost_std": [], "viol_mean": [], "viol_std": []
        }
        for nm in names:
            if nm == "g10_ref" and fallback_g10:
                dirs = sorted(glob.glob(os.path.join(v4_dir, "p1_deep33/ieee33_g10_s4[2-6]")))[:3]
            else:
                dirs = sorted(glob.glob(os.path.join(sens_root, f"{nm}_s*")))
            vv, cc, cv = [], [], []
            for d in dirs:
                mh_p = os.path.join(d, "metrics_history.json")
                if not os.path.exists(mh_p):
                    continue
                mh = json.load(open(mh_p, "r", encoding="utf-8"))
                # Use eval records up to episode 400 so budget matches sensitivity sweep identically!
                sub = [r for r in mh if int(r.get("episode", 0)) <= 400 and "eval_vvr" in r]
                if not sub:
                    sub = [r for r in mh if "eval_vvr" in r]
                if sub:
                    tail = sub[-3:]
                    vv.append(100.0 * float(np.mean([r["eval_vvr"] for r in tail])))
                    cc.append(float(np.mean([r.get("eval_daily_cost_usd", r.get("ep_cost_usd", 0.0)) for r in tail])))
                    cv.append(float(sub[-1].get("cum_train_violations", 0.0)))
            out["vvr_mean"].append(float(np.mean(vv)) if vv else float("nan"))
            out["vvr_std"].append(float(np.std(vv)) if vv else float("nan"))
            out["cost_mean"].append(float(np.mean(cc)) if cc else float("nan"))
            out["cost_std"].append(float(np.std(cc)) if cc else float("nan"))
            out["viol_mean"].append(float(np.mean(cv)) if cv else float("nan"))
            out["viol_std"].append(float(np.std(cv)) if cv else float("nan"))
        return out

    # Also read ab_mean_critic (alpha=0.0) up to ep 400
    mc_dirs = sorted(glob.glob(os.path.join(v4_dir, "w1_ab33_mean_critic/ab_mean_critic_s4[2-4]")))
    mc_v, mc_c, mc_cv = [], [], []
    for d in mc_dirs:
        mh_p = os.path.join(d, "metrics_history.json")
        if os.path.exists(mh_p):
            mh = json.load(open(mh_p, "r", encoding="utf-8"))
            sub = [r for r in mh if int(r.get("episode", 0)) <= 400 and "eval_vvr" in r]
            if sub:
                tail = sub[-3:]
                mc_v.append(100.0 * float(np.mean([r["eval_vvr"] for r in tail])))
                mc_c.append(float(np.mean([r.get("eval_daily_cost_usd", r.get("ep_cost_usd", 0.0)) for r in tail])))
                mc_cv.append(float(sub[-1].get("cum_train_violations", 0.0)))

    cvar_grp = _read_group(["sens_cvar80", "sens_cvar90", "g10_ref", "sens_cvar99"], [0.80, 0.90, 0.95, 0.99])
    if mc_v:
        cvar_grp["x"] = [0.0] + cvar_grp["x"]
        cvar_grp["vvr_mean"] = [float(np.mean(mc_v))] + cvar_grp["vvr_mean"]
        cvar_grp["vvr_std"] = [float(np.std(mc_v))] + cvar_grp["vvr_std"]
        cvar_grp["cost_mean"] = [float(np.mean(mc_c))] + cvar_grp["cost_mean"]
        cvar_grp["cost_std"] = [float(np.std(mc_c))] + cvar_grp["cost_std"]
        cvar_grp["viol_mean"] = [float(np.mean(mc_cv))] + cvar_grp["viol_mean"]
        cvar_grp["viol_std"] = [float(np.std(mc_cv))] + cvar_grp["viol_std"]

    return {
        "delta_cap": _read_group(
            ["sens_dc04", "sens_dc08", "sens_dc12", "g10_ref", "sens_dc26", "sens_dc35"],
            [0.04, 0.08, 0.12, 0.18, 0.26, 0.35],
        ),
        "alpha_cvar": cvar_grp,
        "k_m": _read_group(["sens_km1", "sens_km2", "g10_ref", "sens_km5"], [1, 2, 3, 5]),
        "k_hop": _read_group(["sens_khop1", "g10_ref", "sens_khop3"], [1, 2, 3]),
    }


def _collect_learning_curves(run_dirs: List[str], max_ep: int = 800, bin_size: int = 20) -> Dict[str, List[float]]:
    """Aggregate binned training VVR (%) and daily cost ($) mean/std curves apples-to-apples across seeds."""
    by_bin_v: Dict[int, List[float]] = {}
    by_bin_c: Dict[int, List[float]] = {}
    for d in run_dirs:
        mh_p = os.path.join(d, "metrics_history.json")
        if not os.path.exists(mh_p):
            continue
        mh = json.load(open(mh_p, "r", encoding="utf-8"))
        # Prefer deterministic eval_vvr if present across runs? No: baselines only log ep_viol_steps,
        # so bin ep_viol_steps/96 consistently for apples-to-apples training convergence curves.
        acc_v: Dict[int, List[float]] = {}
        acc_c: Dict[int, List[float]] = {}
        for r in mh:
            ep = int(r.get("episode", 0))
            if ep <= 0 or ep > max_ep:
                continue
            b_ep = int(min(max_ep, math.ceil(ep / float(bin_size)) * bin_size))
            if "ep_viol_steps" in r:
                acc_v.setdefault(b_ep, []).append(100.0 * float(r["ep_viol_steps"]) / 96.0)
            elif "eval_vvr" in r:
                acc_v.setdefault(b_ep, []).append(100.0 * float(r["eval_vvr"]))
            if "ep_cost_usd" in r:
                acc_c.setdefault(b_ep, []).append(float(r["ep_cost_usd"]))
            elif "eval_daily_cost_usd" in r:
                acc_c.setdefault(b_ep, []).append(float(r["eval_daily_cost_usd"]))
        for b_ep, vs in acc_v.items():
            by_bin_v.setdefault(b_ep, []).append(float(np.mean(vs)))
        for b_ep, cs in acc_c.items():
            by_bin_c.setdefault(b_ep, []).append(float(np.mean(cs)))
    eps = sorted(by_bin_v.keys())
    return {
        "episodes": eps,
        "vvr_mean": [float(np.mean(by_bin_v[e])) for e in eps],
        "vvr_std": [float(np.std(by_bin_v[e])) for e in eps],
        "cost_mean": [float(np.mean(by_bin_c[e])) for e in eps if e in by_bin_c],
        "cost_std": [float(np.std(by_bin_c[e])) for e in eps if e in by_bin_c],
    }


def run_exp4_campaign_synthesis_and_ieee123(
    v4_dir: str,
    cfg33: Dict[str, Any],
    cfg123: Dict[str, Any],
    ckpt_map_123: Dict[str, str],
    out_dir: str,
    device: torch.device,
    seed: int = 80000,
) -> Dict[str, Any]:
    """Exp 4: Sensitivity curves, IEEE 33-bus training curves, & IEEE 123-bus multi-voltage atlas telemetry."""
    tel_dir = os.path.join(out_dir, "telemetry")
    os.makedirs(tel_dir, exist_ok=True)
    out_root = os.path.dirname(v4_dir)

    print("[Exp4] Aggregating P3 sensitivity curves & IEEE 33/123 learning curves...")
    sens = _collect_sensitivity_summary(v4_dir)
    with open(os.path.join(tel_dir, "exp4_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(sens, f, indent=2)

    curves_123 = {
        "PG-DVMARL": _collect_learning_curves(sorted(glob.glob(os.path.join(v4_dir, "p5_deep123/ieee123_g10_s*"))), max_ep=800),
        "Single-Step Safety Layer": _collect_learning_curves(
            sorted(glob.glob(os.path.join(out_root, "campaign_v3/ieee123/baseline_safety_layer_s*")))
            + sorted(glob.glob(os.path.join(v4_dir, "p5_baselines123/safety_layer_s*"))),
            max_ep=400,
        ),
        "MAPPO-Lagrangian": _collect_learning_curves(
            sorted(glob.glob(os.path.join(out_root, "campaign_main/ieee123/baseline_mappo_lag_s*")))
            + sorted(glob.glob(os.path.join(out_root, "campaign_v3/ieee123/baseline_mappo_lag_s*")))
            + sorted(glob.glob(os.path.join(v4_dir, "p5_baselines123/mappo_lag_s*"))),
            max_ep=400,
        ),
        "DGPPO (1x)": _collect_learning_curves(
            sorted(glob.glob(os.path.join(out_root, "campaign_main/ieee123/baseline_dgppo_s*")))
            + sorted(glob.glob(os.path.join(out_root, "campaign_v3/ieee123/baseline_dgppo_s*")))
            + sorted(glob.glob(os.path.join(v4_dir, "p5_baselines123/dgppo_s*"))),
            max_ep=400,
        ),
    }
    with open(os.path.join(tel_dir, "exp4_curves_123.json"), "w", encoding="utf-8") as f:
        json.dump(curves_123, f, indent=2)

    # Full IEEE 123-bus spatial & multi-voltage (4.16 kV / 0.48 kV bus610) 96-step rollout!
    print("[Exp4] Instantiating IEEE 123-bus environment for spatial multi-voltage telemetry...")
    env123 = ActiveDistributionNetworkEnv(cfg123)
    layout123 = build_feeder_layout(env123)
    with open(os.path.join(tel_dir, "ieee123_layout.json"), "w", encoding="utf-8") as f:
        json.dump(_layout_to_dict(layout123), f, indent=2)

    runs_123: Dict[str, Dict[str, np.ndarray]] = {}
    droop = IEEE1547DroopController()
    print("[Exp4] IEEE 123-bus: Rolling out IEEE 1547 Droop...")
    runs_123["droop"] = _rollout_full_telemetry(
        env123, layout123, lambda e, o, t: droop.select_action(e, o), seed=seed, enable_shield=False
    )

    if ckpt_map_123.get("sl") and os.path.exists(ckpt_map_123["sl"]):
        print("[Exp4] IEEE 123-bus: Rolling out Single-Step Safety Layer...")
        sl123 = SingleStepSafetyLayerAgent(env123.n_act, env123.n_u, env123.act_idx, cfg123, device=device)
        sl123.load_state_dict(torch.load(ckpt_map_123["sl"], map_location=device, weights_only=False))
        sh123 = SingleStepGlobalZRedShield(env123)
        runs_123["safety_layer"] = _rollout_full_telemetry(
            env123,
            layout123,
            lambda e, o, t: sh123.project_single_step(e, sl123.select_raw_action(o, 0.0)),
            seed=seed,
            enable_shield=False,
        )

    if ckpt_map_123.get("pg") and os.path.exists(ckpt_map_123["pg"]):
        print("[Exp4] IEEE 123-bus: Rolling out PG-DVMARL...")
        pg123 = PGDVMARLAgent(env123.n_act, env123.n_u, env123.act_idx, env123.mon_idx, cfg123, device=device)
        pg123.load_state_dict(torch.load(ckpt_map_123["pg"], map_location=device, weights_only=False))
        runs_123["pg_dvmarl"] = _rollout_full_telemetry(
            env123,
            layout123,
            lambda e, o, t: pg123.select_action(o, explore_noise=0.0),
            seed=seed,
            enable_shield=True,
        )

    meta123 = {
        "seed": seed,
        "summary": {
            m: {
                "vvr_pct": float(100.0 * np.mean(r["v_viol_flag"])),
                "cost_usd": float(np.sum(r["step_cost"])),
                "max_theta_hs_c": float(np.max(r["theta_hs"])),
                "max_vuf_pct": float(np.max(r["max_vuf"])),
            }
            for m, r in runs_123.items()
        },
        "has_bess": env123.der_bank.has_bess.tolist(),
        "der_types": env123.der_bank.der_types.tolist(),
        "act_buses": list(env123.wrapper.act_buses),
        "n_buses": len(layout123.bus_names),
        "n_act": env123.n_act,
    }
    with open(os.path.join(tel_dir, "exp4_ieee123_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta123, f, indent=2)
    _save_nested_npz(os.path.join(tel_dir, "exp4_ieee123_24h.npz"), runs_123)
    return {"sensitivity": sens, "curves_123": curves_123, "meta123": meta123}
