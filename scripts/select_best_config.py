"""Select the winning hyperparameter configuration from Stage 1 sweep (`outputs/sweep_ieee33/cfg*`).

Ranking criterion (IEEE TSG safety-first):
  1. Best evaluation point: (lowest rounded eval_vvr, eval_max_theta_hs_c > 110.0, lowest eval_daily_cost_usd)
  2. Tie-break by final-3-eval average (eval_vvr, eval_daily_cost_usd)

Also provides `--make-derived-configs` to automatically generate:
  - 4 ablation YAMLs (`no_trunc`, `single_step_bp`, `plain_gat`, `no_shield_res`) inheriting winning hyperparameters
  - `ieee123_best.yaml` transferring winning hyperparameters to `configs/ieee123.yaml`
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict, List
import numpy as np
import yaml


def _score_eval_row(row: Dict[str, Any]) -> tuple:
    return (
        round(float(row.get("eval_vvr", 1.0)), 4),
        int(float(row.get("eval_max_theta_hs_c", 999.0)) > 110.0),
        float(row.get("eval_daily_cost_usd", 1e9)),
    )


def summarize_sweep(sweep_dir: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    cand_dirs = sorted(
        set(
            glob.glob(os.path.join(sweep_dir, "g*"))
            + glob.glob(os.path.join(sweep_dir, "hp*"))
            + glob.glob(os.path.join(sweep_dir, "cfg*"))
        )
    )
    for rdir in cand_dirs:
        if not os.path.isdir(rdir):
            continue
        mh_path = os.path.join(rdir, "metrics_history.json")
        cfg_path = os.path.join(rdir, "config_resolved.yaml")
        if not (os.path.exists(mh_path) and os.path.exists(cfg_path)):
            continue
        try:
            with open(mh_path, "r", encoding="utf-8") as f:
                mh = json.load(f)
        except Exception:
            continue
        eval_rows = [r for r in mh if "eval_daily_cost_usd" in r]
        if not eval_rows:
            continue
        best_row = min(eval_rows, key=_score_eval_row)
        tail = eval_rows[-3:]
        tail_vvr = float(np.mean([r["eval_vvr"] for r in tail]))
        tail_cost = float(np.mean([r["eval_daily_cost_usd"] for r in tail]))
        tail_hs = float(np.max([r["eval_max_theta_hs_c"] for r in tail]))

        entries.append(
            {
                "run_name": os.path.basename(rdir),
                "run_dir": rdir,
                "config_path": cfg_path,
                "episodes_done": int(mh[-1]["episode"]),
                "best_ep": int(best_row["episode"]),
                "best_vvr": float(best_row["eval_vvr"]),
                "best_max_dv": float(best_row.get("eval_max_v_viol_pu", 0.0)),
                "best_max_hs": float(best_row.get("eval_max_theta_hs_c", 0.0)),
                "best_cost": float(best_row["eval_daily_cost_usd"]),
                "best_n1_vvr": float(best_row.get("n1_eval_vvr", 0.0)),
                "best_shield_rate": float(best_row.get("eval_shield_trigger_rate", 0.0)),
                "tail3_vvr": tail_vvr,
                "tail3_cost": tail_cost,
                "tail3_max_hs": tail_hs,
                "sort_key": [
                    round(tail_vvr, 4),
                    int(tail_hs > 110.0),
                    round(float(best_row["eval_vvr"]), 4),
                    float(best_row["eval_daily_cost_usd"]),
                ],
            }
        )

    entries.sort(
        key=lambda e: (
            e["tail3_vvr"] > 0.002,
            e["best_vvr"] > 0.001,
            e["best_n1_vvr"] > 0.005,
            int(e["best_max_hs"] > 110.0),
            round(e["tail3_vvr"], 4),
            round(e["best_vvr"], 4),
            0.5 * e["best_cost"] + 0.5 * e["tail3_cost"],
        )
    )
    return entries


def generate_derived_configs(best_cfg_path: str, base_123_path: str, out_cfg_dir: str) -> Dict[str, str]:
    os.makedirs(out_cfg_dir, exist_ok=True)
    with open(best_cfg_path, "r", encoding="utf-8") as f:
        best_cfg: Dict[str, Any] = yaml.safe_load(f)

    # 1. Four IEEE 33-bus ablations inheriting winning hyperparameters
    ablation_specs = {
        "ieee33_best_no_trunc.yaml": {"use_lower_truncation": False},
        "ieee33_best_single_step_bp.yaml": {"use_em_projection": False},
        "ieee33_best_plain_gat.yaml": {"use_impedance_bias": False},
        "ieee33_best_no_shield_res.yaml": {"c_sh": 0.0, "c_inf": 0.0},
    }
    created: Dict[str, str] = {}
    for fname, overrides in ablation_specs.items():
        c = dict(best_cfg)
        c.update(overrides)
        c["buffer_capacity"] = 80000
        p = os.path.join(out_cfg_dir, fname)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            yaml.safe_dump(c, f, sort_keys=False)
        created[fname] = p

    # 2. IEEE 123-bus config inheriting winning algorithmic hyperparameters
    with open(base_123_path, "r", encoding="utf-8") as f:
        cfg123: Dict[str, Any] = yaml.safe_load(f)
    transfer_keys = [
        "gamma", "delta_cap", "delta_band", "alpha_a", "k_m", "w_act",
        "c_sh", "c_inf", "eps_sh", "lr_actor", "lr_critic", "tau_polyak",
        "num_quantiles", "kappa_huber", "policy_delay", "update_freq",
        "explore_noise_init", "explore_noise_final",
    ]
    for k in transfer_keys:
        if k in best_cfg:
            cfg123[k] = best_cfg[k]
    cfg123["buffer_capacity"] = 80000
    p123 = os.path.join(out_cfg_dir, "ieee123_best.yaml")
    with open(p123, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(cfg123, f, sort_keys=False)
    created["ieee123_best.yaml"] = p123

    return created


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Rank Stage-1 sweep configs and pick winner")
    parser.add_argument(
        "--sweep-dir",
        type=str,
        default=os.path.join(repo_root, "outputs", "sweep_v3_ieee33"),
    )
    parser.add_argument("--print-best-cfg", action="store_true")
    parser.add_argument("--make-derived-configs", type=str, default="")
    parser.add_argument(
        "--base-123",
        type=str,
        default=os.path.join(repo_root, "configs", "ieee123.yaml"),
    )
    args = parser.parse_args()

    entries = summarize_sweep(args.sweep_dir)
    if not entries:
        raise RuntimeError(f"No completed cfg* runs with evaluation metrics found in {args.sweep_dir}")

    best = entries[0]
    summary = {
        "best_run": best["run_name"],
        "best_config_path": best["config_path"],
        "ranking": entries,
    }
    out_json = os.path.join(args.sweep_dir, "best_config_selection.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if args.make_derived_configs:
        generate_derived_configs(best["config_path"], args.base_123, args.make_derived_configs)

    if args.print_best_cfg:
        print(best["config_path"])
        return

    print(f"=== Sweep Ranking ({args.sweep_dir}) ===")
    print(f"{'Run':<28} {'Ep':>4} {'BestEp':>6} {'BestVVR%':>9} {'MaxDV':>7} {'MaxHS':>7} {'Cost$':>8} {'N1_VVR%':>8} {'Tail3VVR%':>10} {'Tail3Cost':>10}")
    for e in entries:
        print(
            f"{e['run_name']:<28} {e['episodes_done']:>4d} {e['best_ep']:>6d} "
            f"{e['best_vvr']*100:>8.2f}% {e['best_max_dv']:>7.4f} {e['best_max_hs']:>6.1f}C "
            f"{e['best_cost']:>8.1f} {e['best_n1_vvr']*100:>7.2f}% "
            f"{e['tail3_vvr']*100:>9.2f}% {e['tail3_cost']:>10.1f}"
        )
    print(f"\nWinner: {best['run_name']} -> {best['config_path']}")
    print(f"Saved:  {out_json}")


if __name__ == "__main__":
    main()
