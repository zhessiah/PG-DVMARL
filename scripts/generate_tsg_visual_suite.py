"""CLI Entrypoint: Generate IEEE TSG Diagnostic Telemetry, 8 Figures (.png/.pdf) & 4 Simulations (.gif/.mp4)."""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any, Dict, List, Tuple
import torch
import yaml

from pg_dvmarl_grid.vis.animate_tsg_simulations import render_all_tsg_animations
from pg_dvmarl_grid.vis.diagnostic_experiments import (
    run_exp1_ieee33_24h_deep_telemetry,
    run_exp2_pq_shield_and_em_landscape,
    run_exp3_gat_attention_and_contingency,
    run_exp4_campaign_synthesis_and_ieee123,
)
from pg_dvmarl_grid.vis.plot_tsg_suite import render_all_tsg_figures


def _first_existing(candidates: List[str]) -> str:
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return ""


def _discover_checkpoints(v4_dir: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    out_root = os.path.dirname(v4_dir)
    ckpt33 = {
        "pg": _first_existing(sorted(glob.glob(os.path.join(v4_dir, "p1_deep33/ieee33_g10_s42/checkpoint_best.pt")))
                              + sorted(glob.glob(os.path.join(v4_dir, "p1_deep33/ieee33_g10_s*/checkpoint_best.pt")))),
        "sl": _first_existing([
            os.path.join(v4_dir, "p2_baselines33/safety_layer_s43/checkpoint_best.pt"),
            os.path.join(out_root, "sweep_v2_ieee33/baseline_safety_layer_s42/checkpoint_best.pt"),
        ]),
        "mappo": _first_existing([
            os.path.join(v4_dir, "p2_baselines33/mappo_lag_s43/checkpoint_best.pt"),
            os.path.join(out_root, "sweep_v2_ieee33/baseline_mappo_lag_s42/checkpoint_best.pt"),
        ]),
        "dgppo5x": _first_existing([
            os.path.join(v4_dir, "p2_baselines33/dgppo_5x_s43/checkpoint_best.pt"),
            os.path.join(out_root, "campaign_v3/ieee33/baseline_dgppo_5x_s42/checkpoint_best.pt"),
        ]),
        "mean_critic": _first_existing([
            os.path.join(v4_dir, "w1_ab33_mean_critic/ab_mean_critic_s42/checkpoint_best.pt"),
        ]),
        "no_trunc": _first_existing([
            os.path.join(v4_dir, "p2_ablations33/ab_no_trunc_s42/checkpoint_best.pt"),
        ]),
        "plain_gat": _first_existing([
            os.path.join(v4_dir, "p2_ablations33/ab_plain_gat_s42/checkpoint_best.pt"),
        ]),
    }
    ckpt123 = {
        "pg": _first_existing(sorted(glob.glob(os.path.join(v4_dir, "p5_deep123/ieee123_g10_s42/checkpoint_best.pt")))
                              + sorted(glob.glob(os.path.join(v4_dir, "p5_deep123/ieee123_g10_s*/checkpoint_best.pt")))),
        "sl": _first_existing([
            os.path.join(v4_dir, "p5_baselines123/safety_layer_s43/checkpoint_best.pt"),
            os.path.join(out_root, "campaign_v3/ieee123/baseline_safety_layer_s42/checkpoint_best.pt"),
        ]),
    }
    return ckpt33, ckpt123


def main() -> None:
    parser = argparse.ArgumentParser(description="IEEE TSG Visual Analytics & Dynamic Simulation Suite")
    parser.add_argument("--stage", type=str, default="all", choices=["all", "telemetry", "exp4", "plots", "animations"])
    parser.add_argument("--v4-dir", type=str, required=True)
    parser.add_argument("--cfg33", type=str, default="")
    parser.add_argument("--cfg123", type=str, default="")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=80000)
    parser.add_argument("--max-frames", type=int, default=96)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg33_p = args.cfg33 or os.path.join(proj_root, "configs/v4_marathon/ieee33_g10.yaml")
    cfg123_p = args.cfg123 or os.path.join(proj_root, "configs/v4_marathon/ieee123_g10.yaml")
    with open(cfg33_p, "r", encoding="utf-8") as f:
        cfg33 = yaml.safe_load(f)
    with open(cfg123_p, "r", encoding="utf-8") as f:
        cfg123 = yaml.safe_load(f)

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)
    ckpt33, ckpt123 = _discover_checkpoints(args.v4_dir)
    print("[Suite] Discovered IEEE 33-bus checkpoints:", json.dumps(ckpt33, indent=2))
    print("[Suite] Discovered IEEE 123-bus checkpoints:", json.dumps(ckpt123, indent=2))

    manifest_p = os.path.join(args.out_dir, "visual_manifest.json")
    manifest: Dict[str, Any] = {}
    if os.path.exists(manifest_p):
        try:
            manifest = json.load(open(manifest_p, "r", encoding="utf-8"))
        except Exception:
            manifest = {}

    if args.stage in ("all", "telemetry"):
        run_exp1_ieee33_24h_deep_telemetry(cfg33, ckpt33, args.out_dir, device=device, seed=args.seed)
        run_exp2_pq_shield_and_em_landscape(cfg33, ckpt33.get("pg", ""), args.out_dir, device=device, seed=args.seed)
        run_exp3_gat_attention_and_contingency(cfg33, ckpt33, args.out_dir, device=device, seed=args.seed)
    if args.stage in ("all", "telemetry", "exp4"):
        run_exp4_campaign_synthesis_and_ieee123(
            args.v4_dir, cfg33, cfg123, ckpt123, args.out_dir, device=device, seed=args.seed
        )
        manifest["checkpoints_33"] = ckpt33
        manifest["checkpoints_123"] = ckpt123

    if args.stage in ("all", "plots"):
        manifest["figures"] = render_all_tsg_figures(args.v4_dir, args.out_dir)

    if args.stage in ("all", "animations"):
        manifest["animations"] = render_all_tsg_animations(
            args.out_dir, max_frames=args.max_frames, fps=args.fps
        )

    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Suite Complete] Manifest saved to: {manifest_p}")


if __name__ == "__main__":
    main()
