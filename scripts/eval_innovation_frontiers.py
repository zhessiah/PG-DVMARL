"""Automated Frontier & Superiority Evaluators for IEEE TSG Campaign v5 (`wuxi`).

Modes:
  - `u1_holdout_topo`:      Unseen N-1 holdout topology `topo_id=3` transfer benchmark
  - `u2_cyber_sweep`:       Packet-drop sweep p_drop in {0.0, 0.10, 0.25, 0.50, 0.75, 1.00}
                            under Class-0.5 AMI noise (0.003 p.u.)
  - `u3_bess1h_thermal`:    1.0h BESS + 85%-derated substation transformer bottleneck
                            including IEEE C57.91 aging acceleration factor F_EQA
  - `u4_hosting_frontier`:  DER + EV hosting-capacity frontier across {1.00, 1.25, 1.40, 1.55}x
  - `u5_ieee123_multiseason`: IEEE 123-bus multi-season comparative table (4 typical days)

Exports publication-ready JSON summaries and IEEE TSG `booktabs` LaTeX tables.
All statistics use complete consecutive seed sets with one-sided Mann-Whitney U tests.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import torch
import yaml

from pg_dvmarl_grid.algos.pg_dvmarl import PGDVMARLAgent
from pg_dvmarl_grid.baselines.ac_opf_oracle import DistributedADMMController
from pg_dvmarl_grid.baselines.dgppo_baseline import DGPPOAgent
from pg_dvmarl_grid.baselines.droop_1547 import IEEE1547DroopController
from pg_dvmarl_grid.baselines.mappo_lagrangian import MAPPOLagrangianAgent
from pg_dvmarl_grid.baselines.matd3_lagrangian import MATD3LagrangianAgent
from pg_dvmarl_grid.baselines.safety_layer_marl import (
    SingleStepGlobalZRedShield,
    SingleStepSafetyLayerAgent,
)
from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv
from pg_dvmarl_grid.scripts.eval_and_latex import _fmt_mean_std, mann_whitney_one_sided

PolicyFn = Callable[[ActiveDistributionNetworkEnv, Dict[str, np.ndarray]], np.ndarray]


def _ieee_c5791_faa(theta_hs_c: float) -> float:
    """IEEE Std C57.91 insulation aging acceleration factor F_AA (ref 110 C)."""
    t_k = max(273.15, float(theta_hs_c) + 273.15)
    return float(np.exp((15000.0 / 383.0) - (15000.0 / t_k)))


def _load_controller(
    kind: str,
    ckpt_path: Optional[str],
    env: ActiveDistributionNetworkEnv,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[PolicyFn, bool]:
    """Instantiate deterministic policy callable and whether env local 2D shield is active."""
    if kind == "droop":
        ctrl = IEEE1547DroopController(env)
        return (lambda e, o: ctrl.select_action(e, o)), False
    if kind == "admm":
        ctrl_admm = DistributedADMMController(env, max_iters=50)
        return (lambda e, o: ctrl_admm.select_action(e, o)), False

    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint for {kind}: {ckpt_path}")

    ckpt_cfg = dict(cfg)
    resolved_yaml = os.path.join(os.path.dirname(ckpt_path), "config_resolved.yaml")
    if os.path.exists(resolved_yaml):
        with open(resolved_yaml, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        ckpt_cfg.update(loaded)

    if kind == "pg":
        agent = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, ckpt_cfg, device=device)
        agent.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        return (lambda e, o: agent.select_action(o, explore_noise=0.0)), bool(ckpt_cfg.get("enable_shield", True))

    if kind == "matd3_lag":
        ag_m = MATD3LagrangianAgent(env.n_act, env.n_u, env.act_idx, ckpt_cfg, device=device)
        ag_m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        return (lambda e, o: ag_m.select_action(o, explore_noise=0.0)), False

    if kind == "mappo_lag":
        ag_mp = MAPPOLagrangianAgent(env.n_act, ckpt_cfg, device=device)
        ag_mp.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        return (lambda e, o: ag_mp.select_action(o, deterministic=True)), False

    if kind == "dgppo":
        ag_dg = DGPPOAgent(env.n_act, ckpt_cfg, total_train_episodes=400, device=device)
        ag_dg.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        return (lambda e, o: ag_dg.select_action(o, deterministic=True)), False

    if kind == "safety_layer":
        ag_sl = SingleStepSafetyLayerAgent(env.n_act, env.n_u, env.act_idx, ckpt_cfg, device=device)
        ag_sl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        sh = SingleStepGlobalZRedShield(env)
        return (lambda e, o: sh.project_single_step(e, ag_sl.select_raw_action(o, explore_noise=0.0))), False

    raise ValueError(f"Unknown controller kind: {kind}")


def _rollout_episode(
    env: ActiveDistributionNetworkEnv,
    policy_fn: PolicyFn,
    seed: int,
    topo_id: int = 0,
) -> Dict[str, float]:
    obs = env.reset(seed=seed, topo_id=topo_id)
    ep_cost = 0.0
    v_viols = 0
    max_dv = 0.0
    max_vuf = 0.0
    max_hs = 0.0
    faa_sum = 0.0
    sh_rates = []
    lat_ms = []
    steps = 0

    for _ in range(env.horizon):
        t0 = time.perf_counter()
        act = policy_fn(env, obs)
        lat_ms.append(((time.perf_counter() - t0) * 1000.0) / float(max(1, env.n_act)))
        obs, _, _, term, trunc, info = env.step(act)
        steps += 1
        ep_cost += float(info["step_cost_usd"])
        v_viols += int(info["v_violated"])
        max_dv = max(max_dv, float(info["max_v_viol_pu"]))
        max_vuf = max(max_vuf, float(info["max_vuf"]))
        hs = float(info["theta_hs_c"])
        max_hs = max(max_hs, hs)
        faa_sum += _ieee_c5791_faa(hs)
        sh_rates.append(float(info["shield_trigger_rate"]))
        if term or trunc:
            break

    denom = float(max(1, env.horizon))
    return {
        "daily_cost_usd": float(ep_cost),
        "vvr_pct": 100.0 * float(v_viols) / denom,
        "max_v_viol_pu": float(max_dv),
        "max_vuf_pct": 100.0 * float(max_vuf),
        "max_theta_hs_c": float(max_hs),
        "f_eqa": float(faa_sum / float(max(1, steps))),
        "shield_rate_pct": 100.0 * float(np.mean(sh_rates)) if sh_rates else 0.0,
        "infer_ms": float(np.mean(lat_ms)) if lat_ms else 0.0,
    }


def _eval_group(
    env_cfg: Dict[str, Any],
    kind: str,
    ckpts: List[str],
    eval_seeds: List[int],
    topo_id: int,
    device: torch.device,
) -> Dict[str, List[float]]:
    agg: Dict[str, List[float]] = {
        "daily_cost_usd": [], "vvr_pct": [], "max_v_viol_pu": [],
        "max_vuf_pct": [], "max_theta_hs_c": [], "f_eqa": [],
        "shield_rate_pct": [], "infer_ms": [],
    }
    if kind in ("droop", "admm"):
        cfg_run = dict(env_cfg, enable_shield=False)
        env = ActiveDistributionNetworkEnv(cfg_run)
        fn, _ = _load_controller(kind, None, env, cfg_run, device)
        for sd in eval_seeds:
            m = _rollout_episode(env, fn, seed=sd, topo_id=topo_id)
            for k, v in m.items():
                agg[k].append(v)
        return agg

    valid_ckpts = [p for p in ckpts if os.path.exists(p)]
    if not valid_ckpts:
        return agg

    # Evaluate each trained checkpoint across all eval seeds and average per checkpoint
    # so n_samples reflects independent training seeds cleanly.
    tmp_env = ActiveDistributionNetworkEnv(dict(env_cfg, enable_shield=False))
    for p in valid_ckpts:
        fn, use_sh = _load_controller(kind, p, tmp_env, env_cfg, device)
        cfg_run = dict(env_cfg, enable_shield=use_sh)
        env = ActiveDistributionNetworkEnv(cfg_run)
        per_ckpt: Dict[str, List[float]] = {k: [] for k in agg}
        for sd in eval_seeds:
            m = _rollout_episode(env, fn, seed=sd, topo_id=topo_id)
            for k, v in m.items():
                per_ckpt[k].append(v)
        for k in agg:
            agg[k].append(float(np.mean(per_ckpt[k])))
    return agg


def _run_u1(spec: Dict[str, Any], out_dir: str, device: torch.device) -> None:
    eval_seeds = [int(spec.get("base_seed", 80000)) + i for i in range(int(spec.get("n_seeds", 5)))]
    cfg = yaml.safe_load(open(spec["config"], "r", encoding="utf-8"))
    summary: Dict[str, Dict[str, Any]] = {}
    tex = [
        "% Auto-generated IEEE TSG U1 Multi-Topology Physics Transfer Table",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Multi-Topology Transfer to Unseen $N-1$ Holdout Topology ($\\mathcal{{T}}_3$) on {spec.get('grid_label', 'IEEE 123-Bus')}}}",
        "\\label{tab:u1_holdout_topo}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Seen $\\mathcal{T}_0$ VVR (\\%) & Unseen $\\mathcal{T}_3$ VVR (\\%) & $\\mathcal{T}_3$ Max $\\Delta V$ (p.u.) & $\\mathcal{T}_3$ Max $\\theta_{\\text{hs}}$ ($^\\circ$C) & $\\mathcal{T}_3$ Daily Cost (\\$) \\\\",
        "\\midrule",
    ]
    ref_vvr: Optional[List[float]] = None
    for entry in spec["methods"]:
        name = entry["name"]
        m_t0 = _eval_group(cfg, entry["kind"], entry.get("ckpts", []), eval_seeds, topo_id=0, device=device)
        m_t3 = _eval_group(cfg, entry["kind"], entry.get("ckpts", []), eval_seeds, topo_id=3, device=device)
        if not m_t3["vvr_pct"]:
            continue
        if ref_vvr is None:
            ref_vvr = m_t3["vvr_pct"]
            pval = None
        else:
            pval = mann_whitney_one_sided(ref_vvr, m_t3["vvr_pct"])
        summary[name] = {"topo0": m_t0, "topo3": m_t3, "p_vvr_topo3": pval}
        tex.append(
            " & ".join([
                name,
                _fmt_mean_std(m_t0["vvr_pct"], 2),
                _fmt_mean_std(m_t3["vvr_pct"], 2, pval),
                _fmt_mean_std(m_t3["max_v_viol_pu"], 4),
                _fmt_mean_std(m_t3["max_theta_hs_c"], 1),
                _fmt_mean_std(m_t3["daily_cost_usd"], 1),
            ]) + " \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    with open(os.path.join(out_dir, "u1_holdout_topo_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "tsg_u1_holdout_topo.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex))


def _run_u2(spec: Dict[str, Any], out_dir: str, device: torch.device) -> None:
    eval_seeds = [int(spec.get("base_seed", 80000)) + i for i in range(int(spec.get("n_seeds", 5)))]
    base_cfg = yaml.safe_load(open(spec["config"], "r", encoding="utf-8"))
    drop_rates = [float(x) for x in spec.get("drop_rates", [0.0, 0.10, 0.25, 0.50, 0.75, 1.00])]
    noise_pu = float(spec.get("obs_noise_pu", 0.003))
    summary: Dict[str, Dict[str, Any]] = {}
    cols = " & ".join([f"{int(round(d * 100))}\\%" for d in drop_rates])
    tex = [
        "% Auto-generated IEEE TSG U2 Cyber-Physical Resilience Table",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Zero-Shot Packet-Drop Sweep (AMI Noise $\\sigma_V={noise_pu}$ p.u.) VVR (\\%) on {spec.get('grid_label', 'Feeder')}}}",
        "\\label{tab:u2_cyber}",
        "\\begin{tabular}{l" + "c" * len(drop_rates) + "}",
        "\\toprule",
        f"Method & {cols} \\\\",
        "\\midrule",
    ]
    for entry in spec["methods"]:
        name = entry["name"]
        row_cells = [name]
        summary[name] = {}
        for p_drop in drop_rates:
            cfg = dict(base_cfg, comm_drop_prob=p_drop, obs_noise_pu=noise_pu)
            m = _eval_group(cfg, entry["kind"], entry.get("ckpts", []), eval_seeds, topo_id=0, device=device)
            if not m["vvr_pct"]:
                row_cells.append("--")
                continue
            summary[name][f"drop_{int(round(p_drop * 100))}"] = m
            row_cells.append(_fmt_mean_std(m["vvr_pct"], 2))
        tex.append(" & ".join(row_cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    with open(os.path.join(out_dir, "u2_cyber_resilience_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "tsg_u2_cyber_resilience.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex))


def _run_u3(spec: Dict[str, Any], out_dir: str, device: torch.device) -> None:
    eval_seeds = [int(spec.get("base_seed", 80000)) + i for i in range(int(spec.get("n_seeds", 5)))]
    cfg = yaml.safe_load(open(spec["config"], "r", encoding="utf-8"))
    summary: Dict[str, Dict[str, Any]] = {}
    tex = [
        "% Auto-generated IEEE TSG U3 1-Hour BESS & 85% Derated Transformer Table",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Severe Inter-Temporal Viability Bottleneck (1.0 h BESS, 85\\% Transformer Rating) on {spec.get('grid_label', 'Feeder')}}}",
        "\\label{tab:u3_bottleneck}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & VVR (\\%) & Max $\\Delta V$ (p.u.) & Max $\\theta_{\\text{hs}}$ ($^\\circ$C) & $F_{\\text{EQA}}$ (C57.91) & Daily Cost (\\$) \\\\",
        "\\midrule",
    ]
    ref_vvr: Optional[List[float]] = None
    for entry in spec["methods"]:
        name = entry["name"]
        m = _eval_group(cfg, entry["kind"], entry.get("ckpts", []), eval_seeds, topo_id=0, device=device)
        if not m["vvr_pct"]:
            continue
        if ref_vvr is None:
            ref_vvr = m["vvr_pct"]
            pval = None
        else:
            pval = mann_whitney_one_sided(ref_vvr, m["vvr_pct"])
        summary[name] = {**m, "p_vvr": pval}
        tex.append(
            " & ".join([
                name,
                _fmt_mean_std(m["vvr_pct"], 2, pval),
                _fmt_mean_std(m["max_v_viol_pu"], 4),
                _fmt_mean_std(m["max_theta_hs_c"], 1),
                _fmt_mean_std(m["f_eqa"], 3),
                _fmt_mean_std(m["daily_cost_usd"], 1),
            ]) + " \\\\"
        )
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    with open(os.path.join(out_dir, "u3_viability_bottleneck_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "tsg_u3_viability_bottleneck.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex))


def _run_u4(spec: Dict[str, Any], out_dir: str, device: torch.device) -> None:
    eval_seeds = [int(spec.get("base_seed", 80000)) + i for i in range(int(spec.get("n_seeds", 5)))]
    summary: Dict[str, Dict[str, Any]] = {}
    scales = spec["scales"]
    tex = [
        "% Auto-generated IEEE TSG U4 DER/EV Hosting-Capacity Frontier Table",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{DER + EV Hosting-Capacity Frontier (VVR \\%) on {spec.get('grid_label', 'Feeder')}}}",
        "\\label{tab:u4_hosting}",
        "\\begin{tabular}{l" + "c" * len(scales) + "}",
        "\\toprule",
        "Method & " + " & ".join([s["label"] for s in scales]) + " \\\\",
        "\\midrule",
    ]
    method_names = spec["method_order"]
    for mn in method_names:
        row_cells = [mn]
        summary[mn] = {}
        for s_item in scales:
            s_lbl = s_item["label"]
            cfg = yaml.safe_load(open(s_item["config"], "r", encoding="utf-8"))
            entry = s_item["methods"].get(mn)
            if not entry:
                row_cells.append("--")
                continue
            m = _eval_group(cfg, entry["kind"], entry.get("ckpts", []), eval_seeds, topo_id=0, device=device)
            if not m["vvr_pct"]:
                row_cells.append("--")
                continue
            summary[mn][s_lbl] = m
            row_cells.append(_fmt_mean_std(m["vvr_pct"], 2))
        tex.append(" & ".join(row_cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    with open(os.path.join(out_dir, "u4_hosting_frontier_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "tsg_u4_hosting_frontier.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex))


def _run_u5(spec: Dict[str, Any], out_dir: str, device: torch.device) -> None:
    eval_seeds = [int(spec.get("base_seed", 80000)) + i for i in range(int(spec.get("n_seeds", 5)))]
    seasons = spec["seasons"]
    summary: Dict[str, Dict[str, Any]] = {}
    tex = [
        "% Auto-generated IEEE TSG U5 IEEE 123-Bus Multi-Season Table",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Multi-Season Generalization on IEEE 123-Bus (VVR \\% / Daily Cost \\$)}",
        "\\label{tab:u5_ms123}",
        "\\begin{tabular}{l" + "c" * len(seasons) + "}",
        "\\toprule",
        "Method & " + " & ".join([s["label"] for s in seasons]) + " \\\\",
        "\\midrule",
    ]
    for mn in spec["method_order"]:
        row_cells = [mn]
        summary[mn] = {}
        for s_item in seasons:
            s_lbl = s_item["label"]
            cfg = yaml.safe_load(open(s_item["config"], "r", encoding="utf-8"))
            entry = s_item["methods"].get(mn)
            if not entry:
                row_cells.append("--")
                continue
            m = _eval_group(cfg, entry["kind"], entry.get("ckpts", []), eval_seeds, topo_id=0, device=device)
            if not m["vvr_pct"]:
                row_cells.append("--")
                continue
            summary[mn][s_lbl] = m
            row_cells.append(f"{np.mean(m['vvr_pct']):.2f}\\% / \\${np.mean(m['daily_cost_usd']):.0f}")
        tex.append(" & ".join(row_cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    with open(os.path.join(out_dir, "u5_ieee123_multiseason_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "tsg_u5_ieee123_multiseason.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex))


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier evaluator for Campaign v5 innovation pillars")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "u1_holdout_topo",
            "u2_cyber_sweep",
            "u3_bess1h_thermal",
            "u4_hosting_frontier",
            "u5_ieee123_multiseason",
        ],
    )
    parser.add_argument("--spec-json", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.spec_json, "r", encoding="utf-8") as f:
        spec = json.load(f)
    device = torch.device(args.device)

    runners = {
        "u1_holdout_topo": _run_u1,
        "u2_cyber_sweep": _run_u2,
        "u3_bess1h_thermal": _run_u3,
        "u4_hosting_frontier": _run_u4,
        "u5_ieee123_multiseason": _run_u5,
    }
    runners[args.mode](spec, args.output_dir, device)
    print(f"[eval_innovation_frontiers] Completed mode={args.mode} -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
