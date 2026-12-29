"""Multi-Season (4 Typical Days) & 7-Day (672-Step) Continuous Rolling Horizon Evaluator.

Evaluates trained controllers across:
  - `viability_trap`, `summer_overvoltage`, `cloudy_volatile`, `winter_duck_ev` (24h each)
  - `rolling_7day`: 7 consecutive 24h days (672 steps) carrying BESS SoC and IEEE C57.91
    transformer top-oil / hot-spot temperatures continuously across days.

Exports:
  - `tsg_multiseason_7day.tex`: publication-ready IEEE TSG summary table
  - `trajectories_24h_7day.json`: step-by-step physical trajectories (seed 0) for plotting
  - `scalability_comm_summary.json`: per-DER communication bytes/step & online latency summary
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import torch
import yaml

from pg_dvmarl_grid.algos.pg_dvmarl import PGDVMARLAgent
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
from pg_dvmarl_grid.envs.profiles import generate_daily_profiles
from pg_dvmarl_grid.scripts.eval_and_latex import _fmt_mean_std

SEASONS = [
    "viability_trap",
    "summer_overvoltage",
    "cloudy_volatile",
    "winter_duck_ev",
]


def _rollout_season(
    base_cfg: Dict[str, Any],
    season: str,
    policy_fn: Callable[[ActiveDistributionNetworkEnv, Dict[str, np.ndarray]], np.ndarray],
    enable_local_shield: bool,
    seeds: List[int],
    capture_traj: bool = False,
) -> Dict[str, Any]:
    cfg = dict(base_cfg)
    cfg["stress_mode"] = season
    cfg["enable_shield"] = bool(enable_local_shield)
    env = ActiveDistributionNetworkEnv(cfg)

    costs, vvrs, hss, sh_rates, lats = [], [], [], [], []
    traj: Optional[Dict[str, List[float]]] = None

    for idx_s, sd in enumerate(seeds):
        obs = env.reset(seed=sd, topo_id=0)
        ep_cost = 0.0
        v_viols = 0
        max_hs = 0.0
        ep_sh = []
        ep_lat = []
        rec = idx_s == 0 and capture_traj
        if rec:
            traj = {"v_max": [], "v_min": [], "soc_mean": [], "theta_hs_c": [], "p_sub_kw": [], "shield_rate": []}

        for _ in range(env.horizon):
            t0 = time.perf_counter()
            act = policy_fn(env, obs)
            ep_lat.append(((time.perf_counter() - t0) * 1000.0) / float(max(1, env.n_act)))
            obs, _, _, term, trunc, info = env.step(act)
            ep_cost += float(info["step_cost_usd"])
            v_viols += int(info["v_violated"])
            max_hs = max(max_hs, float(info["theta_hs_c"]))
            ep_sh.append(float(info["shield_trigger_rate"]))
            if rec and traj is not None:
                pm = env.wrapper.phase_mask_u[:-1] > 0.5
                va = env.last_meas["v_mag_u"][:-1][pm]
                traj["v_max"].append(float(np.max(va)))
                traj["v_min"].append(float(np.min(va)))
                traj["soc_mean"].append(float(info["soc_mean"]))
                traj["theta_hs_c"].append(float(info["theta_hs_c"]))
                traj["p_sub_kw"].append(float(info["p_sub_kw"]))
                traj["shield_rate"].append(float(info["shield_trigger_rate"]))
            if term or trunc:
                break

        costs.append(ep_cost)
        vvrs.append(100.0 * v_viols / float(env.horizon))
        hss.append(max_hs)
        sh_rates.append(100.0 * float(np.mean(ep_sh)))
        lats.append(float(np.mean(ep_lat)))

    return {
        "daily_cost_usd": costs,
        "vvr_pct": vvrs,
        "max_theta_hs_c": hss,
        "shield_rate_pct": sh_rates,
        "infer_ms": lats,
        "traj": traj,
    }


def _rollout_7day_continuous(
    base_cfg: Dict[str, Any],
    policy_fn: Callable[[ActiveDistributionNetworkEnv, Dict[str, np.ndarray]], np.ndarray],
    enable_local_shield: bool,
    base_seed: int,
    n_days: int = 7,
) -> Dict[str, Any]:
    """Continuously run 7 consecutive days preserving BESS SoC and transformer temperatures."""
    cfg = dict(base_cfg)
    cfg["enable_shield"] = bool(enable_local_shield)
    cfg["stress_mode"] = SEASONS[0]
    env = ActiveDistributionNetworkEnv(cfg)
    env.reset(seed=base_seed, topo_id=0)

    total_steps = 0
    v_viols = 0
    total_cost = 0.0
    max_hs = 0.0
    soc_trace: List[float] = []
    hs_trace: List[float] = []
    vmin_trace: List[float] = []
    vmax_trace: List[float] = []

    for day in range(n_days):
        season = SEASONS[day % len(SEASONS)]
        rng_d = np.random.default_rng(base_seed + day * 101)
        prev_soc = env.der_bank.soc.copy()
        prev_oil = float(env.thermal.theta_oil)
        prev_hs = float(env.thermal.theta_hs)

        env.profiles = generate_daily_profiles(
            rng=rng_d,
            n_buses=len(env.wrapper.all_buses),
            n_act=env.n_act,
            horizon=env.horizon,
            stress_mode=season,
            pv_scale=env.pv_scale,
            ev_scale=env.ev_scale,
            load_scale=env.load_scale,
        )
        # Preserve physical continuity across midnight boundary
        env.der_bank.soc = prev_soc
        env.thermal.theta_oil = prev_oil
        env.thermal.theta_hs = prev_hs
        env.t_step = 0
        mult0, ev0 = env._build_bus_load_dict(0)
        env.p_load_u, env.q_load_u = env.wrapper.set_loads(mult0, ev0)
        obs = env._construct_obs_and_state()

        for _ in range(env.horizon):
            act = policy_fn(env, obs)
            obs, _, _, term, _, info = env.step(act)
            total_steps += 1
            total_cost += float(info["step_cost_usd"])
            v_viols += int(info["v_violated"])
            max_hs = max(max_hs, float(info["theta_hs_c"]))
            soc_trace.append(float(info["soc_mean"]))
            hs_trace.append(float(info["theta_hs_c"]))
            pm = env.wrapper.phase_mask_u[:-1] > 0.5
            va = env.last_meas["v_mag_u"][:-1][pm]
            vmin_trace.append(float(np.min(va)))
            vmax_trace.append(float(np.max(va)))
            if term:
                break

    return {
        "vvr_pct": 100.0 * v_viols / float(max(1, total_steps)),
        "mean_daily_cost_usd": total_cost / float(n_days),
        "max_theta_hs_c": max_hs,
        "total_steps": total_steps,
        "traj": {
            "soc_mean": soc_trace,
            "theta_hs_c": hs_trace,
            "v_min": vmin_trace,
            "v_max": vmax_trace,
        },
    }


def _compute_scalability_comm(env: ActiveDistributionNetworkEnv, k_hop: int) -> Dict[str, Any]:
    adj = env.topo_caches[0].local_adj  # [N_act, N_act]
    # Subtract self-loop if present
    deg = np.sum((adj > 0.5).astype(np.float64), axis=-1)
    deg = np.maximum(0.0, deg - np.diag(adj))
    # 6 float32 features per neighbor message packet -> 24 bytes/edge
    bytes_per_msg = 6 * 4
    return {
        "grid_name": env.grid_name,
        "n_buses": len(env.wrapper.all_buses),
        "n_act_ders": int(env.n_act),
        "n_mon": int(env.n_mon),
        "k_hop": int(k_hop),
        "mean_neighbor_degree": float(np.mean(deg)),
        "max_neighbor_degree": float(np.max(deg)),
        "mean_bytes_per_der_step": float(np.mean(deg) * bytes_per_msg),
        "total_bytes_per_step": float(np.sum(deg) * bytes_per_msg),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-season & 7-day rolling horizon evaluator")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--base-seed", type=int, default=80000)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--pg-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--matd3-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--mappo-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--dgppo-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--sl-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--skip-opf", action="store_true")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    os.makedirs(args.output_dir, exist_ok=True)
    seeds = [int(args.base_seed) + i for i in range(int(args.n_seeds))]
    device = torch.device(args.device)
    probe_env = ActiveDistributionNetworkEnv(cfg)
    comm_info = _compute_scalability_comm(probe_env, int(cfg.get("k_hop", 2)))

    summary: Dict[str, Any] = {}
    trajs: Dict[str, Any] = {}

    def _eval_method(
        name: str,
        ckpts: List[str],
        make_fn: Callable[[], Any],
        pol_fn: Callable[[Any], Callable[[ActiveDistributionNetworkEnv, Dict[str, np.ndarray]], np.ndarray]],
        use_shield: bool,
    ) -> None:
        valid = [p for p in ckpts if p and os.path.exists(p)]
        if ckpts and not valid:
            return
        use_list = valid if valid else [""]
        m_dict: Dict[str, Any] = {}
        for sc in SEASONS:
            vvrs, costs, hss = [], [], []
            for idx_c, cp_p in enumerate(use_list):
                ag = make_fn()
                if cp_p:
                    ag.load_state_dict(torch.load(cp_p, map_location=device, weights_only=False))
                r = _rollout_season(cfg, sc, pol_fn(ag), use_shield, seeds, capture_traj=(idx_c == 0 and sc == "viability_trap"))
                vvrs.append(float(np.mean(r["vvr_pct"])))
                costs.append(float(np.mean(r["daily_cost_usd"])))
                hss.append(float(np.mean(r["max_theta_hs_c"])))
                if r["traj"] is not None:
                    trajs[f"{name}_24h"] = r["traj"]
            m_dict[sc] = {"vvr_pct": vvrs, "daily_cost_usd": costs, "max_theta_hs_c": hss}
        # 7-day rolling horizon across checkpoints
        v7, c7, h7 = [], [], []
        for idx_c, cp_p in enumerate(use_list):
            ag = make_fn()
            if cp_p:
                ag.load_state_dict(torch.load(cp_p, map_location=device, weights_only=False))
            r7 = _rollout_7day_continuous(cfg, pol_fn(ag), use_shield, base_seed=seeds[0], n_days=7)
            v7.append(r7["vvr_pct"])
            c7.append(r7["mean_daily_cost_usd"])
            h7.append(r7["max_theta_hs_c"])
            if idx_c == 0:
                trajs[f"{name}_7day"] = r7["traj"]
        m_dict["rolling_7day"] = {"vvr_pct": v7, "daily_cost_usd": c7, "max_theta_hs_c": h7}
        summary[name] = m_dict

    if not args.skip_opf:
        oracle = CentralizedMultiPeriodOPFOracle(sca_iters=2)
        opf_dict: Dict[str, Any] = {}
        for sc in SEASONS:
            sc_cfg = dict(cfg, stress_mode=sc)
            vvrs, costs, hss = [], [], []
            for sd in seeds[:3]:
                ro = oracle.solve_episode(sc_cfg, seed=sd, topo_id=0)
                vvrs.append(100.0 * ro["vvr"])
                costs.append(ro["daily_cost_usd"])
                hss.append(ro["max_theta_hs_c"])
            opf_dict[sc] = {"vvr_pct": vvrs, "daily_cost_usd": costs, "max_theta_hs_c": hss}
        summary["AC-OPF (Oracle)"] = opf_dict

    droop = IEEE1547DroopController()
    _eval_method("IEEE 1547 Droop", [], lambda: droop, lambda ag: (lambda e, o: ag.select_action(e, o)), False)

    admm = DistributedADMMController()
    _eval_method("Distributed ADMM", [], lambda: admm, lambda ag: (lambda e, o: ag.select_action(e)), False)

    if args.sl_ckpts:
        sl_sh = SingleStepGlobalZRedShield(probe_env)
        _eval_method(
            "Single-Step Safety Layer",
            args.sl_ckpts,
            lambda: SingleStepSafetyLayerAgent(probe_env.n_act, probe_env.n_u, probe_env.act_idx, cfg, device=device),
            lambda ag: (lambda e, o: sl_sh.project_single_step(e, ag.select_raw_action(o, 0.0))),
            False,
        )
    if args.mappo_ckpts:
        _eval_method(
            "MAPPO-Lagrangian",
            args.mappo_ckpts,
            lambda: MAPPOLagrangianAgent(probe_env.n_act, cfg, device=device),
            lambda ag: (lambda e, o: ag.select_action(o, deterministic=True)),
            False,
        )
    if args.matd3_ckpts:
        _eval_method(
            "MATD3-Lagrangian",
            args.matd3_ckpts,
            lambda: MATD3LagrangianAgent(probe_env.n_act, probe_env.n_u, probe_env.act_idx, cfg, device=device),
            lambda ag: (lambda e, o: ag.select_action(o, explore_noise=0.0)),
            False,
        )
    if args.dgppo_ckpts:
        _eval_method(
            "DGPPO (1x)",
            args.dgppo_ckpts,
            lambda: DGPPOAgent(probe_env.n_act, cfg, device=device),
            lambda ag: (lambda e, o: ag.select_action(o, deterministic=True)),
            False,
        )
    if args.pg_ckpts:
        _eval_method(
            "PG-DVMARL",
            args.pg_ckpts,
            lambda: PGDVMARLAgent(probe_env.n_act, probe_env.n_u, probe_env.act_idx, probe_env.mon_idx, cfg, device=device),
            lambda ag: (lambda e, o: ag.select_action(o, explore_noise=0.0)),
            True,
        )

    # Export LaTeX table
    grid_label = "IEEE 123-Bus" if "123" in cfg.get("grid_name", "") else "3-Phase Unbalanced IEEE 33-Bus"
    lines = [
        "% Auto-generated IEEE TSG Multi-Season & 7-Day Continuous Rolling Horizon Table",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Multi-Season Generalization and 7-Day Continuous Rolling Evaluation ({grid_label})}}",
        "\\label{tab:multiseason_7day}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        " & Summer OV & Cloudy Vol. & Winter Duck & \\multicolumn{3}{c}{7-Day Continuous (672 steps)} \\\\",
        "\\cmidrule(lr){2-2} \\cmidrule(lr){3-3} \\cmidrule(lr){4-4} \\cmidrule(lr){5-7}",
        "Method & VVR (\\%) & VVR (\\%) & VVR (\\%) & VVR (\\%) & Max $\\theta_{\\text{hs}}$ ($^\\circ$C) & Cost/day (\\$) \\\\",
        "\\midrule",
    ]
    for m_name, d in summary.items():
        s_ov = _fmt_mean_std(d["summer_overvoltage"]["vvr_pct"], 2) if "summer_overvoltage" in d else "--"
        s_cl = _fmt_mean_std(d["cloudy_volatile"]["vvr_pct"], 2) if "cloudy_volatile" in d else "--"
        s_wi = _fmt_mean_std(d["winter_duck_ev"]["vvr_pct"], 2) if "winter_duck_ev" in d else "--"
        if "rolling_7day" in d:
            r7 = d["rolling_7day"]
            c7_v = _fmt_mean_std(r7["vvr_pct"], 2)
            c7_h = _fmt_mean_std(r7["max_theta_hs_c"], 1)
            c7_c = _fmt_mean_std(r7["daily_cost_usd"], 1)
        else:
            c7_v, c7_h, c7_c = "--", "--", "--"
        lines.append(f"{m_name} & {s_ov} & {s_cl} & {s_wi} & {c7_v} & {c7_h} & {c7_c} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    tex_p = os.path.join(args.output_dir, "tsg_multiseason_7day.tex")
    with open(tex_p, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.output_dir, "multiseason_7day_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, "trajectories_24h_7day.json"), "w", encoding="utf-8") as f:
        json.dump(trajs, f)
    with open(os.path.join(args.output_dir, "scalability_comm_summary.json"), "w", encoding="utf-8") as f:
        json.dump(comm_info, f, indent=2)
    print(f"[Multi-Season & 7-Day Eval Complete] {tex_p}")


if __name__ == "__main__":
    main()
