"""Standalone Multi-Seed Ablation Evaluator & IEEE TSG LaTeX Exporter.

Evaluates PG-DVMARL (Full) and its 4 canonical ablations across all 4 stress scenarios:
  - Full PG-DVMARL
  - w/o Distributional CVaR (`use_distributional_critic=False`, scalar expected HJI critic)
  - w/o Lower Truncation (`use_lower_truncation=False`)
  - w/o E-M Projection (`use_em_projection=False`)
  - w/o Impedance Bias (`use_impedance_bias=False`)
  - w/o Shield Residual Penalty (`c_sh=0.0, c_inf=0.0`; shield remains enabled at inference)
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List
import numpy as np
import torch
import yaml

from pg_dvmarl_grid.algos.pg_dvmarl import PGDVMARLAgent
from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv
from pg_dvmarl_grid.scripts.eval_and_latex import (
    SCENARIO_NAMES,
    _fmt_mean_std,
    mann_whitney_one_sided,
    rollout_controller_on_scenario,
)


def _eval_variant(
    base_cfg: Dict[str, Any],
    overrides: Dict[str, Any],
    ckpts: List[str],
    seeds: List[int],
    device: torch.device,
) -> Dict[str, Dict[str, List[float]]]:
    v_cfg = dict(base_cfg)
    v_cfg.update(overrides)
    probe_env = ActiveDistributionNetworkEnv(v_cfg)

    out: Dict[str, Dict[str, List[float]]] = {}
    for sc in SCENARIO_NAMES:
        agg: Dict[str, List[float]] = {
            "daily_cost_usd": [],
            "vvr_pct": [],
            "unshielded_vvr_pct": [],
            "max_v_viol_pu": [],
            "max_vuf_pct": [],
            "max_theta_hs_c": [],
            "shield_rate_pct": [],
            "infer_ms": [],
            "tap_changes": [],
        }
        for cp_p in ckpts:
            ag = PGDVMARLAgent(
                probe_env.n_act,
                probe_env.n_u,
                probe_env.act_idx,
                probe_env.mon_idx,
                v_cfg,
                device=device,
            )
            ag.load_state_dict(torch.load(cp_p, map_location=device, weights_only=False))
            m_i = rollout_controller_on_scenario(
                v_cfg,
                lambda e, o, _a=ag: _a.select_action(o, explore_noise=0.0),
                enable_local_shield=True,
                scenario=sc,
                seeds=seeds,
            )
            for k in (
                "daily_cost_usd",
                "vvr_pct",
                "max_v_viol_pu",
                "max_vuf_pct",
                "max_theta_hs_c",
                "shield_rate_pct",
                "infer_ms",
                "tap_changes",
            ):
                agg[k].append(float(np.mean(m_i[k])))
            if sc == "viability_trap":
                m_u = rollout_controller_on_scenario(
                    v_cfg,
                    lambda e, o, _a=ag: _a.select_action(o, explore_noise=0.0),
                    enable_local_shield=False,
                    scenario=sc,
                    seeds=seeds,
                )
                agg["unshielded_vvr_pct"].append(float(np.mean(m_u["vvr_pct"])))
            else:
                agg["unshielded_vvr_pct"].append(0.0)
        out[sc] = agg
    return out


def export_ablation_latex(
    results: Dict[str, Dict[str, Dict[str, List[float]]]],
    out_dir: str,
    grid_label: str,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    full_d = results.get("PG-DVMARL (Full)", {})
    lines = [
        "% Auto-generated IEEE TSG Ablation Table",
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Ablation Study Across Core and Zero-Shot Stress Scenarios ({grid_label})}}",
        "\\label{tab:ablations}",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        " & \\multicolumn{4}{c}{Viability Trap} & \\multicolumn{2}{c}{$N-1$ Reconfig} & Plug-and-Play & $\\pm 20\\%$ $Z_{\\text{red}}$ \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-8} \\cmidrule(lr){9-9}",
        "Variant & VVR (\\%) & No-Sh VVR (\\%) & Max $\\theta_{\\text{hs}}$ ($^\\circ$C) & Cost (\\$) & VVR (\\%) & Cost (\\$) & VVR (\\%) & VVR (\\%) \\\\",
        "\\midrule",
    ]
    for v_name, sc_dict in results.items():
        vt = sc_dict["viability_trap"]
        n1 = sc_dict["n1_reconfig"]
        pp = sc_dict["plug_and_play"]
        zm = sc_dict["impedance_mismatch_20"]
        p_vt = None
        if v_name != "PG-DVMARL (Full)" and "viability_trap" in full_d:
            p_vt = mann_whitney_one_sided(full_d["viability_trap"]["vvr_pct"], vt["vvr_pct"])
        row = " & ".join(
            [
                v_name,
                _fmt_mean_std(vt["vvr_pct"], 2, p_vt),
                _fmt_mean_std(vt.get("unshielded_vvr_pct", vt["vvr_pct"]), 2),
                _fmt_mean_std(vt["max_theta_hs_c"], 1),
                _fmt_mean_std(vt["daily_cost_usd"], 1),
                _fmt_mean_std(n1["vvr_pct"], 2),
                _fmt_mean_std(n1["daily_cost_usd"], 1),
                _fmt_mean_std(pp["vvr_pct"], 2),
                _fmt_mean_std(zm["vvr_pct"], 2),
            ]
        )
        lines.append(row + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    tex_path = os.path.join(out_dir, "tsg_ablations.tex")
    with open(tex_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    return tex_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PG-DVMARL ablations across 4 TSG scenarios")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--base-seed", type=int, default=80000)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--full-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--mean-critic-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--no-trunc-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--single-step-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--plain-gat-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--no-shield-ckpts", type=str, nargs="+", default=[])
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        base_cfg: Dict[str, Any] = yaml.safe_load(f)

    seeds = [int(args.base_seed) + i for i in range(int(args.n_seeds))]
    device = torch.device(args.device)
    grid_name = base_cfg.get("grid_name", "ieee33_unbalanced")
    os.makedirs(args.output_dir, exist_ok=True)

    specs = [
        ("PG-DVMARL (Full)", {}, args.full_ckpts),
        ("w/o Distributional CVaR", {"use_distributional_critic": False}, args.mean_critic_ckpts),
        ("w/o Lower Truncation", {"use_lower_truncation": False}, args.no_trunc_ckpts),
        ("w/o E-M Projection", {"use_em_projection": False}, args.single_step_ckpts),
        ("w/o Impedance Bias", {"use_impedance_bias": False}, args.plain_gat_ckpts),
        ("w/o Shield Penalty", {"c_sh": 0.0, "c_inf": 0.0}, args.no_shield_ckpts),
    ]

    results: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for label, ov, raw_ckpts in specs:
        ckpts = [p for p in raw_ckpts if p and os.path.exists(p)]
        if not ckpts:
            continue
        results[label] = _eval_variant(base_cfg, ov, ckpts, seeds, device)

    if not results:
        raise RuntimeError("No valid ablation checkpoints provided.")

    tex_path = export_ablation_latex(
        results,
        args.output_dir,
        grid_label="IEEE 123-Bus" if "123" in grid_name else "3-Phase Unbalanced IEEE 33-Bus",
    )
    json_path = os.path.join(args.output_dir, "ablation_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "results": results, "tex_path": tex_path}, f, indent=2)

    print(f"[Ablation Eval Complete] Summary: {json_path}")
    print(f"  LaTeX: {tex_path}")


if __name__ == "__main__":
    main()
