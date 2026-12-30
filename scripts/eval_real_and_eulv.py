"""Deterministic Evaluator & LaTeX Exporter for Real-World OPSD & IEEE European LV (906-Bus).

Supports:
  - Chronological unseen OPSD test-month evaluation (`real_data_split: "test"`, 20 unseen days)
  - High R/X IEEE European LV (906-bus, N_act=36, N_U=56) Viability Trap & stress tests
  - One-sided Mann-Whitney U significance tests vs. PG-DVMARL
  - Exports JSON summary + publication-ready IEEE TSG `booktabs` LaTeX table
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


def _load_ctrl(
    kind: str,
    ckpt_path: Optional[str],
    probe_env: ActiveDistributionNetworkEnv,
    base_cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[PolicyFn, bool]:
    if kind == "droop":
        ctrl = IEEE1547DroopController(probe_env)
        return (lambda e, o: ctrl.select_action(e, o)), False
    if kind == "admm":
        admm = DistributedADMMController(probe_env, max_iters=50)
        return (lambda e, o: admm.select_action(e, o)), False

    ckpt_cfg = dict(base_cfg)
    res_yaml = os.path.join(os.path.dirname(ckpt_path or ""), "config_resolved.yaml")
    if os.path.exists(res_yaml):
        with open(res_yaml, "r", encoding="utf-8") as f:
            ckpt_cfg.update(yaml.safe_load(f) or {})

    if kind == "pg":
        ag = PGDVMARLAgent(probe_env.n_act, probe_env.n_u, probe_env.act_idx, probe_env.mon_idx, ckpt_cfg, device=device)
        ag.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        return (lambda e, o: ag.select_action(o, explore_noise=0.0)), bool(ckpt_cfg.get("enable_shield", True))
    if kind == "matd3_lag":
        ag_m = MATD3LagrangianAgent(probe_env.n_act, probe_env.n_u, probe_env.act_idx, ckpt_cfg, device=device)
        ag_m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        return (lambda e, o: ag_m.select_action(o, explore_noise=0.0)), False
    if kind == "mappo_lag":
        ag_mp = MAPPOLagrangianAgent(probe_env.n_act, ckpt_cfg, device=device)
        ag_mp.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        return (lambda e, o: ag_mp.select_action(o, deterministic=True)), False
    if kind == "dgppo":
        ag_dg = DGPPOAgent(probe_env.n_act, ckpt_cfg, total_train_episodes=300, device=device)
        ag_dg.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        return (lambda e, o: ag_dg.select_action(o, deterministic=True)), False
    if kind == "safety_layer":
        ag_sl = SingleStepSafetyLayerAgent(probe_env.n_act, probe_env.n_u, probe_env.act_idx, ckpt_cfg, device=device)
        ag_sl.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
        sh = SingleStepGlobalZRedShield(probe_env)
        return (lambda e, o: sh.project_single_step(e, ag_sl.select_raw_action(o, explore_noise=0.0))), False
    raise ValueError(f"Unknown kind: {kind}")


def _eval_one_ep(env: ActiveDistributionNetworkEnv, fn: PolicyFn, seed: int) -> Dict[str, float]:
    obs = env.reset(seed=seed, topo_id=0)
    cost = 0.0
    v_viols = 0
    max_dv = 0.0
    max_vuf = 0.0
    max_hs = 0.0
    sh_list, lat_list = [], []
    for _ in range(env.horizon):
        t0 = time.perf_counter()
        act = fn(env, obs)
        lat_list.append(((time.perf_counter() - t0) * 1000.0) / float(max(1, env.n_act)))
        obs, _, _, term, trunc, info = env.step(act)
        cost += float(info["step_cost_usd"])
        v_viols += int(info["v_violated"])
        max_dv = max(max_dv, float(info["max_v_viol_pu"]))
        max_vuf = max(max_vuf, float(info["max_vuf"]))
        max_hs = max(max_hs, float(info["theta_hs_c"]))
        sh_list.append(float(info["shield_trigger_rate"]))
        if term or trunc:
            break
    return {
        "daily_cost_usd": float(cost),
        "vvr_pct": 100.0 * float(v_viols) / float(env.horizon),
        "max_v_viol_pu": float(max_dv),
        "max_vuf_pct": 100.0 * float(max_vuf),
        "max_theta_hs_c": float(max_hs),
        "shield_rate_pct": 100.0 * float(np.mean(sh_list)) if sh_list else 0.0,
        "infer_ms": float(np.mean(lat_list)) if lat_list else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Real-World OPSD & IEEE European LV benchmarks")
    parser.add_argument("--spec-json", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    spec = json.load(open(args.spec_json, "r", encoding="utf-8"))
    cfg = yaml.safe_load(open(spec["config"], "r", encoding="utf-8"))
    if spec.get("eval_split"):
        cfg["real_data_split"] = spec["eval_split"]
    eval_seeds = [int(spec.get("base_seed", 85000)) + i for i in range(int(spec.get("n_seeds", 10)))]
    device = torch.device(args.device)

    probe_env = ActiveDistributionNetworkEnv(dict(cfg, enable_shield=False))
    summary: Dict[str, Dict[str, Any]] = {}
    tex_name = spec.get("tex_name", "tsg_real_or_eulv.tex")
    caption = spec.get("caption", "Performance Evaluation")
    label = spec.get("label", "tab:real_eulv")

    lines = [
        f"% Auto-generated IEEE TSG Table: {caption}",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & VVR (\\%) & Max $\\Delta V$ (p.u.) & Max VUF (\\%) & Max $\\theta_{\\text{hs}}$ ($^\\circ$C) & Daily Cost (\\$) & Shield (\\%) & Latency (ms) \\\\",
        "\\midrule",
    ]
    ref_vvr: Optional[List[float]] = None

    for entry in spec["methods"]:
        name = entry["name"]
        kind = entry["kind"]
        ckpts = [p for p in entry.get("ckpts", []) if os.path.exists(p)]
        if kind not in ("droop", "admm") and not ckpts:
            continue

        agg: Dict[str, List[float]] = {
            "daily_cost_usd": [], "vvr_pct": [], "max_v_viol_pu": [],
            "max_vuf_pct": [], "max_theta_hs_c": [], "shield_rate_pct": [], "infer_ms": [],
        }
        if kind in ("droop", "admm"):
            env = ActiveDistributionNetworkEnv(dict(cfg, enable_shield=False))
            fn, _ = _load_ctrl(kind, None, env, cfg, device)
            for sd in eval_seeds:
                m = _eval_one_ep(env, fn, sd)
                for k, v in m.items():
                    agg[k].append(v)
        else:
            for cp_p in ckpts:
                fn, use_sh = _load_ctrl(kind, cp_p, probe_env, cfg, device)
                env = ActiveDistributionNetworkEnv(dict(cfg, enable_shield=use_sh))
                per_c: Dict[str, List[float]] = {k: [] for k in agg}
                for sd in eval_seeds:
                    m = _eval_one_ep(env, fn, sd)
                    for k, v in m.items():
                        per_c[k].append(v)
                for k in agg:
                    agg[k].append(float(np.mean(per_c[k])))

        if ref_vvr is None:
            ref_vvr = agg["vvr_pct"]
            pval = None
        else:
            pval = mann_whitney_one_sided(ref_vvr, agg["vvr_pct"])
        summary[name] = {**agg, "p_vvr": pval}
        lines.append(
            " & ".join([
                name,
                _fmt_mean_std(agg["vvr_pct"], 2, pval),
                _fmt_mean_std(agg["max_v_viol_pu"], 4),
                _fmt_mean_std(agg["max_vuf_pct"], 2),
                _fmt_mean_std(agg["max_theta_hs_c"], 1),
                _fmt_mean_std(agg["daily_cost_usd"], 1),
                _fmt_mean_std(agg["shield_rate_pct"], 1),
                f"{float(np.mean(agg['infer_ms'])):.3f}",
            ]) + " \\\\"
        )

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, tex_name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[eval_real_and_eulv] Wrote {tex_name} -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
