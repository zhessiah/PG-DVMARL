"""Non-Stop 3-GPU Innovation & Superiority Marathon Scheduler for `wuxi` (`campaign_v5_wuxi`).

Queue: 234 training runs + 5 automatic milestone frontier evaluators = 239 jobs
(~20-24h continuous 95-100% GPU utilization across 3x RTX 3090 24 GB, 18 concurrent slots).

Pillars:
  U1_multitopo            (46 runs): Train on topologies {0,1,2} -> zero-shot holdout topo 3
  U2_cyber_resilience     (36 runs): 25% packet drop + Class-0.5 AMI noise (0.003 p.u.)
  U3_viability_bottleneck (40 runs): 1.0h shallow BESS + 85% derated substation transformer
  U4_hosting_frontier     (48 runs): Extreme DER+EV hosting-capacity scaling (1.25x-1.55x)
  U5_ms123_and_mechanism  (64 runs): IEEE 123-bus multi-season baselines (36) + M/K_M sweeps (28)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

ENV_PY = os.environ.get("PG_DVMARL_PY", sys.executable)
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V4_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v4_marathon")
V5_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v5_tri_server")
V6_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v6_innovation")
OUT_ROOT = os.path.join(PROJ_DIR, "outputs")
V4_DIR = os.path.join(OUT_ROOT, "campaign_v4")
V5_DIR = os.path.join(OUT_ROOT, "campaign_v5_wuxi")
LOG_DIR = os.path.join(V5_DIR, "logs")
SPEC_DIR = os.path.join(V5_DIR, "specs")
STATUS_PATH = os.path.join(V5_DIR, "scheduler_status.json")
EXTRA_JOBS_PATH = os.path.join(V5_DIR, "extra_jobs.json")
INDUCTOR_CACHE = os.path.join(PROJ_DIR, ".inductor_cache")

BASE_ENV = dict(os.environ)
BASE_ENV.update(
    {
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "PYTHONPATH": os.path.dirname(PROJ_DIR),
        "TORCHINDUCTOR_CACHE_DIR": INDUCTOR_CACHE,
    }
)

VRAM_SAFETY_MARGIN_MIB = 2000
PER_GPU_COOLDOWN_S = 6.0


def _ts() -> str:
    return time.strftime("%F %T")


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


def _gpu_free_mib() -> Dict[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        res: Dict[int, int] = {}
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                res[int(parts[0])] = int(parts[1])
        return res
    except Exception as exc:
        _log(f"WARN: nvidia-smi failed: {exc}")
        return {}


def _is_run_complete(out_dir: str, target_eps: int) -> bool:
    mh_path = os.path.join(out_dir, "metrics_history.json")
    ckpt_path = os.path.join(out_dir, "checkpoint_best.pt")
    if not (os.path.exists(mh_path) and os.path.exists(ckpt_path)):
        return False
    try:
        with open(mh_path, "r", encoding="utf-8") as f:
            mh = json.load(f)
        return bool(mh) and int(mh[-1].get("episode", 0)) >= int(target_eps)
    except Exception:
        return False


def _max_slots(gid: int, tier: str, free_m: int, active_123: int) -> int:
    """Coexistence-friendly slots on 3x RTX 3090 (12-14 total alongside other users)."""
    if tier == "ieee123" and active_123 >= 3:
        return 0
    if free_m >= 18000:
        return 5
    if free_m >= 12000:
        return 4
    if free_m >= 8000:
        return 3
    if free_m >= 4500:
        return 2
    return 1


def _pg_job(
    job_id: str,
    phase: str,
    cfg_path: str,
    seed: int,
    episodes: int,
    out_subdir: str,
    tier: str = "ieee33",
    use_compile: bool = True,
) -> Dict[str, Any]:
    out_dir = os.path.join(V5_DIR, out_subdir)
    cmd = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.train",
        "--config", cfg_path,
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--eval-interval", "20",
        "--buffer-capacity", "80000",
        "--resume",
        "--output-dir", out_dir,
    ]
    if use_compile:
        cmd.append("--compile")
    return {
        "id": job_id,
        "phase": phase,
        "kind": "pg",
        "tier": tier,
        "est_vram_mib": 1200 if tier == "ieee123" else 750,
        "target_eps": episodes,
        "out_dir": out_dir,
        "log_path": os.path.join(LOG_DIR, f"{job_id}.log"),
        "cmd": cmd,
        "attempts": 0,
    }


def _baseline_job(
    job_id: str,
    phase: str,
    algo: str,
    cfg_path: str,
    seed: int,
    episodes: int,
    out_subdir: str,
    tier: str = "ieee33",
) -> Dict[str, Any]:
    out_dir = os.path.join(V5_DIR, out_subdir)
    target_eps = episodes * (5 if algo == "dgppo_5x" else 1)
    cmd = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.train_baselines",
        "--algo", algo,
        "--config", cfg_path,
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--buffer-capacity", "80000",
        "--resume",
        "--output-dir", out_dir,
    ]
    est = 1050 if tier == "ieee123" else 650
    if algo == "safety_layer":
        est = 900 if tier == "ieee123" else 550
    return {
        "id": job_id,
        "phase": phase,
        "kind": "baseline",
        "tier": tier,
        "est_vram_mib": est,
        "target_eps": target_eps,
        "out_dir": out_dir,
        "log_path": os.path.join(LOG_DIR, f"{job_id}.log"),
        "cmd": cmd,
        "attempts": 0,
    }


def _prewarm(cfg_path: str, label: str) -> None:
    tmp_out = os.path.join(V5_DIR, f"_prewarm_{label}")
    _log(f"Prewarming Inductor cache for {label} ...")
    env = dict(BASE_ENV)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    rc = subprocess.call(
        [
            ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.train",
            "--config", cfg_path, "--episodes", "1", "--seed", "999",
            "--warmup-steps", "32", "--batch-size", "32", "--buffer-capacity", "256",
            "--compile", "--output-dir", tmp_out,
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _log(f"Prewarm {label} finished (rc={rc})")


def build_queue() -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []

    # ── Pillar U1: Multi-Topology Physics Transfer (train {0,1,2} -> unseen holdout topo 3) (46 runs)
    c123_mt = os.path.join(V6_CFG_DIR, "ieee123_multitopo_g10.yaml")
    c123_mt_pgat = os.path.join(V6_CFG_DIR, "ieee123_multitopo_plain_gat.yaml")
    c123_mt_mean = os.path.join(V6_CFG_DIR, "ieee123_multitopo_mean_critic.yaml")
    c33_mt = os.path.join(V6_CFG_DIR, "ieee33_multitopo_g10.yaml")
    c33_mt_pgat = os.path.join(V6_CFG_DIR, "ieee33_multitopo_plain_gat.yaml")

    for sd in range(42, 47):
        jobs.append(_pg_job(f"u1_i123_mt_pg_s{sd}", "U1_multitopo", c123_mt, sd, 800, f"u1_multitopo123/pg_s{sd}", "ieee123"))
        jobs.append(_pg_job(f"u1_i123_mt_plaingat_s{sd}", "U1_multitopo", c123_mt_pgat, sd, 800, f"u1_multitopo123/plain_gat_s{sd}", "ieee123"))
        jobs.append(_baseline_job(f"u1_i123_mt_matd3_s{sd}", "U1_multitopo", "matd3_lag", c123_mt, sd, 800, f"u1_multitopo123/matd3_lag_s{sd}", "ieee123"))
    for sd in range(42, 46):
        jobs.append(_pg_job(f"u1_i123_mt_mean_s{sd}", "U1_multitopo", c123_mt_mean, sd, 800, f"u1_multitopo123/mean_critic_s{sd}", "ieee123"))
    for alg in ("safety_layer", "mappo_lag", "dgppo"):
        for sd in (42, 43, 44):
            jobs.append(_baseline_job(f"u1_i123_mt_{alg}_s{sd}", "U1_multitopo", alg, c123_mt, sd, 400, f"u1_multitopo123/{alg}_s{sd}", "ieee123"))

    for sd in range(42, 47):
        jobs.append(_pg_job(f"u1_i33_mt_pg_s{sd}", "U1_multitopo", c33_mt, sd, 800, f"u1_multitopo33/pg_s{sd}", "ieee33"))
        jobs.append(_pg_job(f"u1_i33_mt_plaingat_s{sd}", "U1_multitopo", c33_mt_pgat, sd, 800, f"u1_multitopo33/plain_gat_s{sd}", "ieee33"))
        jobs.append(_baseline_job(f"u1_i33_mt_matd3_s{sd}", "U1_multitopo", "matd3_lag", c33_mt, sd, 800, f"u1_multitopo33/matd3_lag_s{sd}", "ieee33"))
    for sd in (42, 43, 44):
        jobs.append(_baseline_job(f"u1_i33_mt_sl_s{sd}", "U1_multitopo", "safety_layer", c33_mt, sd, 400, f"u1_multitopo33/safety_layer_s{sd}", "ieee33"))

    # ── Pillar U2: Cyber-Physical Packet-Drop (25%) + AMI Noise (0.003 p.u.) (36 runs)
    c33_cy = os.path.join(V6_CFG_DIR, "ieee33_cyber_drop25_g10.yaml")
    c33_cy_mean = os.path.join(V6_CFG_DIR, "ieee33_cyber_drop25_mean_critic.yaml")
    c33_cy_nosh = os.path.join(V6_CFG_DIR, "ieee33_cyber_drop25_no_shield_res.yaml")
    c123_cy = os.path.join(V6_CFG_DIR, "ieee123_cyber_drop25_g10.yaml")
    c123_cy_mean = os.path.join(V6_CFG_DIR, "ieee123_cyber_drop25_mean_critic.yaml")

    for sd in range(42, 47):
        jobs.append(_pg_job(f"u2_i33_cy_pg_s{sd}", "U2_cyber_resilience", c33_cy, sd, 800, f"u2_cyber33/pg_s{sd}", "ieee33"))
        jobs.append(_baseline_job(f"u2_i33_cy_matd3_s{sd}", "U2_cyber_resilience", "matd3_lag", c33_cy, sd, 800, f"u2_cyber33/matd3_lag_s{sd}", "ieee33"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(f"u2_i33_cy_mean_s{sd}", "U2_cyber_resilience", c33_cy_mean, sd, 800, f"u2_cyber33/mean_critic_s{sd}", "ieee33"))
        jobs.append(_pg_job(f"u2_i33_cy_nosh_s{sd}", "U2_cyber_resilience", c33_cy_nosh, sd, 800, f"u2_cyber33/no_shield_res_s{sd}", "ieee33"))
        jobs.append(_baseline_job(f"u2_i33_cy_mappo_s{sd}", "U2_cyber_resilience", "mappo_lag", c33_cy, sd, 400, f"u2_cyber33/mappo_lag_s{sd}", "ieee33"))
        jobs.append(_baseline_job(f"u2_i33_cy_dgppo_s{sd}", "U2_cyber_resilience", "dgppo", c33_cy, sd, 400, f"u2_cyber33/dgppo_s{sd}", "ieee33"))

    for sd in range(42, 47):
        jobs.append(_pg_job(f"u2_i123_cy_pg_s{sd}", "U2_cyber_resilience", c123_cy, sd, 800, f"u2_cyber123/pg_s{sd}", "ieee123"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(f"u2_i123_cy_mean_s{sd}", "U2_cyber_resilience", c123_cy_mean, sd, 800, f"u2_cyber123/mean_critic_s{sd}", "ieee123"))
        jobs.append(_baseline_job(f"u2_i123_cy_matd3_s{sd}", "U2_cyber_resilience", "matd3_lag", c123_cy, sd, 800, f"u2_cyber123/matd3_lag_s{sd}", "ieee123"))
        jobs.append(_baseline_job(f"u2_i123_cy_mappo_s{sd}", "U2_cyber_resilience", "mappo_lag", c123_cy, sd, 400, f"u2_cyber123/mappo_lag_s{sd}", "ieee123"))

    # ── Pillar U3: 1.0h Shallow BESS + 85% Derated Transformer Bottleneck (40 runs)
    c33_b1 = os.path.join(V6_CFG_DIR, "ieee33_bess1h_tr85_g10.yaml")
    c33_b1_mean = os.path.join(V6_CFG_DIR, "ieee33_bess1h_tr85_mean_critic.yaml")
    c33_b1_ss = os.path.join(V6_CFG_DIR, "ieee33_bess1h_tr85_single_step_bp.yaml")
    c123_b1 = os.path.join(V6_CFG_DIR, "ieee123_bess1h_tr85_g10.yaml")
    c123_b1_mean = os.path.join(V6_CFG_DIR, "ieee123_bess1h_tr85_mean_critic.yaml")

    for sd in range(42, 47):
        jobs.append(_pg_job(f"u3_i33_b1_pg_s{sd}", "U3_viability_bottleneck", c33_b1, sd, 800, f"u3_bess1h_33/pg_s{sd}", "ieee33"))
        jobs.append(_pg_job(f"u3_i33_b1_mean_s{sd}", "U3_viability_bottleneck", c33_b1_mean, sd, 800, f"u3_bess1h_33/mean_critic_s{sd}", "ieee33"))
        jobs.append(_baseline_job(f"u3_i33_b1_sl_s{sd}", "U3_viability_bottleneck", "safety_layer", c33_b1, sd, 400, f"u3_bess1h_33/safety_layer_s{sd}", "ieee33"))
        jobs.append(_baseline_job(f"u3_i33_b1_matd3_s{sd}", "U3_viability_bottleneck", "matd3_lag", c33_b1, sd, 800, f"u3_bess1h_33/matd3_lag_s{sd}", "ieee33"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(f"u3_i33_b1_ss_s{sd}", "U3_viability_bottleneck", c33_b1_ss, sd, 800, f"u3_bess1h_33/single_step_bp_s{sd}", "ieee33"))
        jobs.append(_baseline_job(f"u3_i33_b1_mappo_s{sd}", "U3_viability_bottleneck", "mappo_lag", c33_b1, sd, 400, f"u3_bess1h_33/mappo_lag_s{sd}", "ieee33"))

    for sd in range(42, 47):
        jobs.append(_pg_job(f"u3_i123_b1_pg_s{sd}", "U3_viability_bottleneck", c123_b1, sd, 800, f"u3_bess1h_123/pg_s{sd}", "ieee123"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(f"u3_i123_b1_mean_s{sd}", "U3_viability_bottleneck", c123_b1_mean, sd, 800, f"u3_bess1h_123/mean_critic_s{sd}", "ieee123"))
        jobs.append(_baseline_job(f"u3_i123_b1_sl_s{sd}", "U3_viability_bottleneck", "safety_layer", c123_b1, sd, 400, f"u3_bess1h_123/safety_layer_s{sd}", "ieee123"))
        jobs.append(_baseline_job(f"u3_i123_b1_matd3_s{sd}", "U3_viability_bottleneck", "matd3_lag", c123_b1, sd, 800, f"u3_bess1h_123/matd3_lag_s{sd}", "ieee123"))

    # ── Pillar U4: Extreme DER + EV Hosting-Capacity Frontier (48 runs)
    c123_s125 = os.path.join(V6_CFG_DIR, "ieee123_stress125.yaml")
    c123_s140 = os.path.join(V6_CFG_DIR, "ieee123_stress140.yaml")
    c123_s155 = os.path.join(V6_CFG_DIR, "ieee123_stress155.yaml")
    c33_s140 = os.path.join(V5_CFG_DIR, "ieee33_stress140.yaml")
    c33_s155 = os.path.join(V6_CFG_DIR, "ieee33_stress155.yaml")

    for sd in (42, 43, 44):
        jobs.append(_baseline_job(f"u4_i123_s125_matd3_s{sd}", "U4_hosting_frontier", "matd3_lag", c123_s125, sd, 600, f"u4_host123/s125_matd3_s{sd}", "ieee123"))
    for sd in (42, 43, 44, 45):
        jobs.append(_pg_job(f"u4_i123_s140_pg_s{sd}", "U4_hosting_frontier", c123_s140, sd, 600, f"u4_host123/s140_pg_s{sd}", "ieee123"))
        jobs.append(_baseline_job(f"u4_i123_s140_matd3_s{sd}", "U4_hosting_frontier", "matd3_lag", c123_s140, sd, 600, f"u4_host123/s140_matd3_s{sd}", "ieee123"))
    for alg in ("safety_layer", "mappo_lag", "dgppo"):
        for sd in (42, 43, 44):
            jobs.append(_baseline_job(f"u4_i123_s140_{alg}_s{sd}", "U4_hosting_frontier", alg, c123_s140, sd, 400, f"u4_host123/s140_{alg}_s{sd}", "ieee123"))
    for sd in (42, 43, 44, 45):
        jobs.append(_pg_job(f"u4_i123_s155_pg_s{sd}", "U4_hosting_frontier", c123_s155, sd, 600, f"u4_host123/s155_pg_s{sd}", "ieee123"))
        jobs.append(_baseline_job(f"u4_i123_s155_matd3_s{sd}", "U4_hosting_frontier", "matd3_lag", c123_s155, sd, 600, f"u4_host123/s155_matd3_s{sd}", "ieee123"))
    for alg in ("safety_layer", "mappo_lag"):
        for sd in (42, 43, 44):
            jobs.append(_baseline_job(f"u4_i123_s155_{alg}_s{sd}", "U4_hosting_frontier", alg, c123_s155, sd, 400, f"u4_host123/s155_{alg}_s{sd}", "ieee123"))

    for sd in (42, 43, 44):
        jobs.append(_baseline_job(f"u4_i33_s140_matd3_s{sd}", "U4_hosting_frontier", "matd3_lag", c33_s140, sd, 600, f"u4_host33/s140_matd3_s{sd}", "ieee33"))
    for sd in (42, 43, 44, 45):
        jobs.append(_pg_job(f"u4_i33_s155_pg_s{sd}", "U4_hosting_frontier", c33_s155, sd, 600, f"u4_host33/s155_pg_s{sd}", "ieee33"))
        jobs.append(_baseline_job(f"u4_i33_s155_matd3_s{sd}", "U4_hosting_frontier", "matd3_lag", c33_s155, sd, 600, f"u4_host33/s155_matd3_s{sd}", "ieee33"))
    for sd in (42, 43, 44):
        jobs.append(_baseline_job(f"u4_i33_s155_sl_s{sd}", "U4_hosting_frontier", "safety_layer", c33_s155, sd, 400, f"u4_host33/s155_safety_layer_s{sd}", "ieee33"))

    # ── Pillar U5a: IEEE 123-Bus Multi-Season Baselines (36 runs, pairing with finished P7c!)
    for season in ("summer_overvoltage", "cloudy_volatile", "winter_duck_ev"):
        cpath = os.path.join(V5_CFG_DIR, f"ieee123_{season}.yaml")
        for alg in ("matd3_lag", "safety_layer", "mappo_lag", "dgppo"):
            for sd in (42, 43, 44):
                jobs.append(
                    _baseline_job(
                        f"u5a_ms123_{season}_{alg}_s{sd}",
                        "U5_ms123_and_mechanism",
                        alg,
                        cpath,
                        sd,
                        400,
                        f"u5a_ms123/{season}_{alg}_s{sd}",
                        "ieee123",
                    )
                )

    # ── Pillar U5b: Quantile Granularity M & Two-Stage E-M Inner Steps K_M (28 runs)
    for name in ("ieee33_quant8", "ieee33_quant16", "ieee33_quant32", "ieee33_quant128", "ieee33_km1", "ieee33_km2", "ieee33_km5"):
        cpath = os.path.join(V6_CFG_DIR, f"{name}.yaml")
        for sd in (42, 43, 44, 45):
            jobs.append(_pg_job(f"u5b_{name}_s{sd}", "U5_ms123_and_mechanism", cpath, sd, 500, f"u5b_mechanism33/{name}_s{sd}", "ieee33"))

    return jobs


def _existing(paths: List[str]) -> List[str]:
    return [p for p in paths if os.path.exists(p)]


def _make_eval_job(phase_key: str) -> Optional[Dict[str, Any]]:
    os.makedirs(SPEC_DIR, exist_ok=True)
    eval_root = os.path.join(V5_DIR, "eval_frontiers")
    os.makedirs(eval_root, exist_ok=True)

    if phase_key == "U1_multitopo":
        spec = {
            "grid_label": "IEEE 123-Bus",
            "config": os.path.join(V4_CFG_DIR, "ieee123_g10.yaml"),
            "n_seeds": 5,
            "base_seed": 80000,
            "methods": [
                {"name": "PG-DVMARL (Multi-Topo)", "kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u1_multitopo123/pg_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "PG-DVMARL (Nominal-Only)", "kind": "pg", "ckpts": _existing([os.path.join(V4_DIR, f"p5_deep123/ieee123_g10_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "w/o Impedance Bias (Multi-Topo)", "kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u1_multitopo123/plain_gat_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "w/o Distributional CVaR (Multi-Topo)", "kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u1_multitopo123/mean_critic_s{s}/checkpoint_best.pt") for s in range(42, 46)])},
                {"name": "MATD3-Lagrangian (Multi-Topo)", "kind": "matd3_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u1_multitopo123/matd3_lag_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "Safety Layer (Multi-Topo)", "kind": "safety_layer", "ckpts": _existing([os.path.join(V5_DIR, f"u1_multitopo123/safety_layer_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                {"name": "MAPPO-Lagrangian (Multi-Topo)", "kind": "mappo_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u1_multitopo123/mappo_lag_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                {"name": "DGPPO (Multi-Topo)", "kind": "dgppo", "ckpts": _existing([os.path.join(V5_DIR, f"u1_multitopo123/dgppo_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                {"name": "IEEE 1547 Droop", "kind": "droop", "ckpts": []},
            ],
        }
        mode, tier = "u1_holdout_topo", "ieee123"
    elif phase_key == "U2_cyber_resilience":
        spec = {
            "grid_label": "IEEE 33-Bus",
            "config": os.path.join(V4_CFG_DIR, "ieee33_g10.yaml"),
            "n_seeds": 5,
            "base_seed": 80000,
            "obs_noise_pu": 0.003,
            "drop_rates": [0.0, 0.10, 0.25, 0.50, 0.75, 1.00],
            "methods": [
                {"name": "PG-DVMARL", "kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u2_cyber33/pg_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "w/o Distributional CVaR", "kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u2_cyber33/mean_critic_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                {"name": "w/o Shield Penalty", "kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u2_cyber33/no_shield_res_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                {"name": "MATD3-Lagrangian", "kind": "matd3_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u2_cyber33/matd3_lag_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "MAPPO-Lagrangian", "kind": "mappo_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u2_cyber33/mappo_lag_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                {"name": "DGPPO", "kind": "dgppo", "ckpts": _existing([os.path.join(V5_DIR, f"u2_cyber33/dgppo_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                {"name": "IEEE 1547 Droop", "kind": "droop", "ckpts": []},
            ],
        }
        mode, tier = "u2_cyber_sweep", "ieee33"
    elif phase_key == "U3_viability_bottleneck":
        spec = {
            "grid_label": "IEEE 33-Bus",
            "config": os.path.join(V6_CFG_DIR, "ieee33_bess1h_tr85_g10.yaml"),
            "n_seeds": 5,
            "base_seed": 80000,
            "methods": [
                {"name": "PG-DVMARL", "kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u3_bess1h_33/pg_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "w/o Distributional CVaR", "kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u3_bess1h_33/mean_critic_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "w/o E-M Projection", "kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u3_bess1h_33/single_step_bp_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                {"name": "Single-Step Safety Layer", "kind": "safety_layer", "ckpts": _existing([os.path.join(V5_DIR, f"u3_bess1h_33/safety_layer_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "MATD3-Lagrangian", "kind": "matd3_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u3_bess1h_33/matd3_lag_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                {"name": "MAPPO-Lagrangian", "kind": "mappo_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u3_bess1h_33/mappo_lag_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                {"name": "Distributed ADMM", "kind": "admm", "ckpts": []},
                {"name": "IEEE 1547 Droop", "kind": "droop", "ckpts": []},
            ],
        }
        mode, tier = "u3_bess1h_thermal", "ieee33"
    elif phase_key == "U4_hosting_frontier":
        spec = {
            "grid_label": "IEEE 123-Bus",
            "n_seeds": 5,
            "base_seed": 80000,
            "method_order": ["PG-DVMARL", "MATD3-Lagrangian", "Safety Layer", "MAPPO-Lagrangian", "DGPPO", "ADMM", "IEEE 1547 Droop"],
            "scales": [
                {
                    "label": "1.00x",
                    "config": os.path.join(V4_CFG_DIR, "ieee123_g10.yaml"),
                    "methods": {
                        "PG-DVMARL": {"kind": "pg", "ckpts": _existing([os.path.join(V4_DIR, f"p5_deep123/ieee123_g10_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                        "Safety Layer": {"kind": "safety_layer", "ckpts": _existing([os.path.join(V4_DIR, f"p5_baselines123/safety_layer_s{s}/checkpoint_best.pt") for s in (43, 44, 45, 46)])},
                        "MAPPO-Lagrangian": {"kind": "mappo_lag", "ckpts": _existing([os.path.join(V4_DIR, f"p5_baselines123/mappo_lag_s{s}/checkpoint_best.pt") for s in (44, 45, 46)])},
                        "DGPPO": {"kind": "dgppo", "ckpts": _existing([os.path.join(V4_DIR, f"p5_baselines123/dgppo_s{s}/checkpoint_best.pt") for s in (44, 45, 46)])},
                        "ADMM": {"kind": "admm", "ckpts": []},
                        "IEEE 1547 Droop": {"kind": "droop", "ckpts": []},
                    },
                },
                {
                    "label": "1.25x",
                    "config": os.path.join(V6_CFG_DIR, "ieee123_stress125.yaml"),
                    "methods": {
                        "MATD3-Lagrangian": {"kind": "matd3_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s125_matd3_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                        "ADMM": {"kind": "admm", "ckpts": []},
                        "IEEE 1547 Droop": {"kind": "droop", "ckpts": []},
                    },
                },
                {
                    "label": "1.40x",
                    "config": os.path.join(V6_CFG_DIR, "ieee123_stress140.yaml"),
                    "methods": {
                        "PG-DVMARL": {"kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s140_pg_s{s}/checkpoint_best.pt") for s in (42, 43, 44, 45)])},
                        "MATD3-Lagrangian": {"kind": "matd3_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s140_matd3_s{s}/checkpoint_best.pt") for s in (42, 43, 44, 45)])},
                        "Safety Layer": {"kind": "safety_layer", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s140_safety_layer_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                        "MAPPO-Lagrangian": {"kind": "mappo_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s140_mappo_lag_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                        "DGPPO": {"kind": "dgppo", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s140_dgppo_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                        "ADMM": {"kind": "admm", "ckpts": []},
                        "IEEE 1547 Droop": {"kind": "droop", "ckpts": []},
                    },
                },
                {
                    "label": "1.55x",
                    "config": os.path.join(V6_CFG_DIR, "ieee123_stress155.yaml"),
                    "methods": {
                        "PG-DVMARL": {"kind": "pg", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s155_pg_s{s}/checkpoint_best.pt") for s in (42, 43, 44, 45)])},
                        "MATD3-Lagrangian": {"kind": "matd3_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s155_matd3_s{s}/checkpoint_best.pt") for s in (42, 43, 44, 45)])},
                        "Safety Layer": {"kind": "safety_layer", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s155_safety_layer_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                        "MAPPO-Lagrangian": {"kind": "mappo_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u4_host123/s155_mappo_lag_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                        "ADMM": {"kind": "admm", "ckpts": []},
                        "IEEE 1547 Droop": {"kind": "droop", "ckpts": []},
                    },
                },
            ],
        }
        mode, tier = "u4_hosting_frontier", "ieee123"
    elif phase_key == "U5a_ms123":
        seasons_cfg = [
            ("Viability Trap", os.path.join(V4_CFG_DIR, "ieee123_g10.yaml"), "viability_trap"),
            ("Summer", os.path.join(V5_CFG_DIR, "ieee123_summer_overvoltage.yaml"), "summer_overvoltage"),
            ("Cloudy", os.path.join(V5_CFG_DIR, "ieee123_cloudy_volatile.yaml"), "cloudy_volatile"),
            ("Winter EV", os.path.join(V5_CFG_DIR, "ieee123_winter_duck_ev.yaml"), "winter_duck_ev"),
        ]
        s_items = []
        for lbl, cpath, skey in seasons_cfg:
            if skey == "viability_trap":
                m_map = {
                    "PG-DVMARL": {"kind": "pg", "ckpts": _existing([os.path.join(V4_DIR, f"p5_deep123/ieee123_g10_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                    "Safety Layer": {"kind": "safety_layer", "ckpts": _existing([os.path.join(V4_DIR, f"p5_baselines123/safety_layer_s{s}/checkpoint_best.pt") for s in (43, 44, 45, 46)])},
                    "MAPPO-Lagrangian": {"kind": "mappo_lag", "ckpts": _existing([os.path.join(V4_DIR, f"p5_baselines123/mappo_lag_s{s}/checkpoint_best.pt") for s in (44, 45, 46)])},
                    "DGPPO": {"kind": "dgppo", "ckpts": _existing([os.path.join(V4_DIR, f"p5_baselines123/dgppo_s{s}/checkpoint_best.pt") for s in (44, 45, 46)])},
                    "ADMM": {"kind": "admm", "ckpts": []},
                    "IEEE 1547 Droop": {"kind": "droop", "ckpts": []},
                }
            else:
                m_map = {
                    "PG-DVMARL": {"kind": "pg", "ckpts": _existing([os.path.join(V4_DIR, f"p7_multiseason123/{skey}_s{s}/checkpoint_best.pt") for s in range(42, 47)])},
                    "MATD3-Lagrangian": {"kind": "matd3_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u5a_ms123/{skey}_matd3_lag_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                    "Safety Layer": {"kind": "safety_layer", "ckpts": _existing([os.path.join(V5_DIR, f"u5a_ms123/{skey}_safety_layer_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                    "MAPPO-Lagrangian": {"kind": "mappo_lag", "ckpts": _existing([os.path.join(V5_DIR, f"u5a_ms123/{skey}_mappo_lag_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                    "DGPPO": {"kind": "dgppo", "ckpts": _existing([os.path.join(V5_DIR, f"u5a_ms123/{skey}_dgppo_s{s}/checkpoint_best.pt") for s in (42, 43, 44)])},
                    "ADMM": {"kind": "admm", "ckpts": []},
                    "IEEE 1547 Droop": {"kind": "droop", "ckpts": []},
                }
            s_items.append({"label": lbl, "config": cpath, "methods": m_map})
        spec = {
            "n_seeds": 5,
            "base_seed": 80000,
            "method_order": ["PG-DVMARL", "MATD3-Lagrangian", "Safety Layer", "MAPPO-Lagrangian", "DGPPO", "ADMM", "IEEE 1547 Droop"],
            "seasons": s_items,
        }
        mode, tier = "u5_ieee123_multiseason", "ieee123"
    else:
        return None

    spec_path = os.path.join(SPEC_DIR, f"{mode}.json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    out_dir = os.path.join(eval_root, mode)
    return {
        "id": f"eval_{mode}",
        "phase": "EVAL",
        "kind": "eval",
        "tier": tier,
        "est_vram_mib": 900 if tier == "ieee123" else 700,
        "target_eps": 0,
        "out_dir": out_dir,
        "log_path": os.path.join(LOG_DIR, f"eval_{mode}.log"),
        "cmd": [
            ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_innovation_frontiers",
            "--mode", mode, "--spec-json", spec_path, "--output-dir", out_dir,
        ],
        "attempts": 0,
    }


def main() -> None:
    os.makedirs(INDUCTOR_CACHE, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SPEC_DIR, exist_ok=True)

    if not (os.path.isdir(INDUCTOR_CACHE) and len(os.listdir(INDUCTOR_CACHE)) > 0):
        _prewarm(os.path.join(V6_CFG_DIR, "ieee33_multitopo_g10.yaml"), "ieee33_mt")
        _prewarm(os.path.join(V6_CFG_DIR, "ieee123_multitopo_g10.yaml"), "ieee123_mt")
    else:
        _log(f"Skipping prewarm: Inductor cache populated ({len(os.listdir(INDUCTOR_CACHE))} entries)")

    all_jobs = build_queue()
    pending: List[Dict[str, Any]] = []
    skipped_done: List[str] = []
    done_ids: Set[str] = set()
    failed_ids: List[str] = []
    known_ids: Set[str] = {j["id"] for j in all_jobs}

    for j in all_jobs:
        if j["target_eps"] > 0 and _is_run_complete(j["out_dir"], j["target_eps"]):
            skipped_done.append(j["id"])
            done_ids.add(j["id"])
        else:
            pending.append(j)

    # Prioritize interrupted partial jobs (closest to completion first!)
    def _resume_sort_key(job: Dict[str, Any]) -> Tuple[int, int]:
        mh_p = os.path.join(job["out_dir"], "metrics_history.json")
        ck_p = os.path.join(job["out_dir"], "checkpoint_latest.pt")
        if os.path.exists(ck_p) and os.path.exists(mh_p):
            try:
                mh = json.load(open(mh_p, "r", encoding="utf-8"))
                if mh:
                    cur_ep = int(mh[-1].get("episode", 0))
                    return (0, max(0, int(job["target_eps"]) - cur_ep))
            except Exception:
                pass
        return (1, 99999)

    pending.sort(key=_resume_sort_key)
    n_resumable = sum(1 for j in pending if _resume_sort_key(j)[0] == 0)
    _log(f"Prioritized {n_resumable} resumable partial jobs at front of pending queue")

    phase_sets = {
        "U1_multitopo": {j["id"] for j in all_jobs if j["phase"] == "U1_multitopo"},
        "U2_cyber_resilience": {j["id"] for j in all_jobs if j["phase"] == "U2_cyber_resilience"},
        "U3_viability_bottleneck": {j["id"] for j in all_jobs if j["phase"] == "U3_viability_bottleneck"},
        "U4_hosting_frontier": {j["id"] for j in all_jobs if j["phase"] == "U4_hosting_frontier"},
        "U5a_ms123": {j["id"] for j in all_jobs if j["id"].startswith("u5a_ms123_")},
    }
    triggered_evals: Set[str] = set()

    running: Dict[str, Tuple[Dict[str, Any], subprocess.Popen, int, float, Any]] = {}
    last_launch_ts: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    retry_after: Dict[str, float] = {}
    t_start = time.time()

    _log(
        f"Campaign v5 wuxi innovation scheduler started: total={len(all_jobs)}, "
        f"pending={len(pending)}, skipped_done={len(skipped_done)}"
    )

    def _write_status(free_map: Dict[int, int]) -> None:
        by_phase: Dict[str, Dict[str, int]] = {}
        for j in all_jobs:
            ph = by_phase.setdefault(j["phase"], {"done": 0, "running": 0, "pending": 0, "failed": 0})
            if j["id"] in done_ids:
                ph["done"] += 1
            elif j["id"] in running:
                ph["running"] += 1
            elif j["id"] in failed_ids:
                ph["failed"] += 1
            else:
                ph["pending"] += 1
        status = {
            "updated_at": _ts(),
            "elapsed_h": round((time.time() - t_start) / 3600.0, 3),
            "total": len(all_jobs),
            "done": len(done_ids),
            "skipped_done": len(skipped_done),
            "running_count": len(running),
            "pending_count": len(pending),
            "failed_count": len(failed_ids),
            "failed_ids": failed_ids,
            "gpu_free_mib": free_map,
            "by_phase": by_phase,
            "running": [
                {
                    "id": jid,
                    "phase": info[0]["phase"],
                    "tier": info[0]["tier"],
                    "gpu": info[2],
                    "pid": info[1].pid,
                    "elapsed_m": round((time.time() - info[3]) / 60.0, 1),
                    "out_dir": info[0]["out_dir"],
                }
                for jid, info in sorted(running.items(), key=lambda kv: (kv[1][2], kv[0]))
            ],
            "evals_triggered": sorted(triggered_evals),
        }
        tmp = STATUS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)
        os.replace(tmp, STATUS_PATH)

    while pending or running:
        now = time.time()

        # 1. Reap finished jobs
        finished_ids = []
        for jid, (j, proc, gid, st, fh) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                fh.close()
                finished_ids.append(jid)
                dur_m = (now - st) / 60.0
                if rc == 0:
                    done_ids.add(jid)
                    _log(f"DONE   [{j['phase']}] {jid} on GPU {gid} ({dur_m:.1f}m)")
                else:
                    if j["attempts"] < 2:
                        retry_after[jid] = now + 30.0
                        pending.insert(0, j)
                        _log(f"RETRY  [{j['phase']}] {jid} rc={rc} on GPU {gid} ({dur_m:.1f}m)")
                    else:
                        failed_ids.append(jid)
                        _log(f"FAILED [{j['phase']}] {jid} rc={rc} on GPU {gid} ({dur_m:.1f}m)")
        for jid in finished_ids:
            running.pop(jid, None)

        # 2. Automatic milestone frontier evaluators
        completed_or_failed = done_ids | set(failed_ids)
        for pkey, jset in phase_sets.items():
            if pkey not in triggered_evals and jset and jset.issubset(completed_or_failed):
                triggered_evals.add(pkey)
                ev_job = _make_eval_job(pkey)
                if ev_job and ev_job["id"] not in known_ids:
                    all_jobs.append(ev_job)
                    known_ids.add(ev_job["id"])
                    pending.insert(0, ev_job)
                    _log(f"EVAL queued for completed phase {pkey}: {ev_job['id']}")

        # 3. Hot-append support
        if os.path.exists(EXTRA_JOBS_PATH):
            try:
                with open(EXTRA_JOBS_PATH, "r", encoding="utf-8") as f:
                    extras = json.load(f)
                added = 0
                for ej in extras if isinstance(extras, list) else []:
                    if ej.get("id") and ej["id"] not in known_ids:
                        ej.setdefault("attempts", 0)
                        ej.setdefault("target_eps", 0)
                        all_jobs.append(ej)
                        pending.append(ej)
                        known_ids.add(ej["id"])
                        added += 1
                os.replace(EXTRA_JOBS_PATH, EXTRA_JOBS_PATH + f".loaded_{int(now)}")
                if added:
                    _log(f"Hot-appended {added} extra jobs")
            except Exception as exc:
                _log(f"WARN: failed loading {EXTRA_JOBS_PATH}: {exc}")

        # 4. Dispatch jobs across all 3 RTX 3090 GPUs respecting VRAM margin & cooldown
        free_map = _gpu_free_mib()
        for gid in sorted(free_map.keys()):
            if not pending:
                break
            if (now - last_launch_ts.get(gid, 0.0)) < PER_GPU_COOLDOWN_S:
                continue
            free_m = free_map[gid]
            active_g = sum(1 for info in running.values() if info[2] == gid)
            active_123 = sum(1 for info in running.values() if info[2] == gid and info[0]["tier"] == "ieee123")

            chosen_idx: Optional[int] = None
            for idx, cand in enumerate(pending):
                if retry_after.get(cand["id"], 0.0) > now:
                    continue
                if free_m < cand["est_vram_mib"] + VRAM_SAFETY_MARGIN_MIB:
                    continue
                slots = _max_slots(gid, cand["tier"], free_m, active_123)
                if active_g >= slots:
                    continue
                chosen_idx = idx
                break

            if chosen_idx is not None:
                j = pending.pop(chosen_idx)
                os.makedirs(j["out_dir"], exist_ok=True)
                fh = open(j["log_path"], "a", encoding="utf-8")
                j["attempts"] += 1
                env = dict(BASE_ENV)
                env["CUDA_VISIBLE_DEVICES"] = str(gid)
                proc = subprocess.Popen(j["cmd"], stdout=fh, stderr=subprocess.STDOUT, env=env)
                running[j["id"]] = (j, proc, gid, now, fh)
                last_launch_ts[gid] = now
                _log(
                    f"LAUNCH [{j['phase']}] {j['id']} -> GPU {gid} pid={proc.pid} "
                    f"(free={free_m}MiB, gpu_slots={active_g+1})"
                )

        _write_status(free_map)
        if pending or running:
            time.sleep(10.0)

    _write_status(_gpu_free_mib())
    _log(f"=== CAMPAIGN v5 WUXI COMPLETE === done={len(done_ids)}, failed={len(failed_ids)}")
    if failed_ids:
        _log(f"Failed jobs: {failed_ids}")


if __name__ == "__main__":
    main()
