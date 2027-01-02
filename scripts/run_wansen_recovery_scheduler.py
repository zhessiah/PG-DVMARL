"""Two-Half Recovery Scheduler for Disconnected Peer Server Experiments.

Splits the uncollected real-world OPSD, IEEE European LV 906-bus, and companion
benchmark experiments evenly into two independent halves with zero overlap
against previously collected results:
  - `--half wxg_half1` (50 training runs + 3 auto-queued eval jobs, eager mode for P100):
      * R1_eulv906_opsd       (22 runs): Official IEEE EU LV 906-bus x real OPSD 15-min
      * R2_i123_matd3_abmean  (10 runs): IEEE 123-bus MATD3-Lagrangian & ab_mean_critic
      * R3_i33_ms_and_bess05h (18 runs): IEEE 33-bus seasonal PG-DVMARL & 0.5h BESS
  - `--half wuxi_half2` (74 training runs + 2 auto-queued eval jobs, compiled mode for 3090):
      * R4_i123_opsd          (22 runs): IEEE 123-bus x real OPSD 15-min
      * R5_eulv906_synth      (22 runs): Official IEEE EU LV 906-bus synthetic trap
      * R6_i123_extreme       (30 runs): IEEE 123-bus 25% Z-noise, 0.5h BESS, cyber drop 50/100%
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

ENV_PY = os.environ.get("PG_DVMARL_PY", sys.executable)
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V4_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v4_marathon")
V5_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v5_tri_server")
V7_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v7_sync_wave")
V8_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v8_real_and_eulv")
OUT_ROOT = os.path.join(PROJ_DIR, "outputs")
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


def _free_disk_gib(path: str) -> float:
    return shutil.disk_usage(path).free / (1024.0 ** 3)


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


def _pg_job(
    run_root: str,
    log_dir: str,
    job_id: str,
    phase: str,
    cfg_path: str,
    seed: int,
    episodes: int,
    out_subdir: str,
    tier: str,
    use_compile: bool,
) -> Dict[str, Any]:
    out_dir = os.path.abspath(os.path.join(run_root, out_subdir))
    cmd = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.train",
        "--config", os.path.abspath(cfg_path),
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--eval-interval", "20",
        "--buffer-capacity", "80000",
        "--resume",
        "--output-dir", out_dir,
    ]
    if use_compile:
        cmd.append("--compile")
    vram_map = {"eulv906": 2200, "ieee123": 1400, "ieee33": 900}
    return {
        "id": job_id,
        "phase": phase,
        "kind": "pg",
        "tier": tier,
        "est_vram_mib": vram_map.get(tier, 1200),
        "target_eps": episodes,
        "out_dir": out_dir,
        "log_path": os.path.join(log_dir, f"{job_id}.log"),
        "cmd": cmd,
        "attempts": 0,
    }


def _baseline_job(
    run_root: str,
    log_dir: str,
    job_id: str,
    phase: str,
    algo: str,
    cfg_path: str,
    seed: int,
    episodes: int,
    out_subdir: str,
    tier: str,
) -> Dict[str, Any]:
    out_dir = os.path.abspath(os.path.join(run_root, out_subdir))
    cmd = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.train_baselines",
        "--algo", algo,
        "--config", os.path.abspath(cfg_path),
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--buffer-capacity", "80000",
        "--resume",
        "--output-dir", out_dir,
    ]
    vram_map = {"eulv906": 1900, "ieee123": 1200, "ieee33": 800}
    return {
        "id": job_id,
        "phase": phase,
        "kind": "baseline",
        "tier": tier,
        "est_vram_mib": vram_map.get(tier, 1000),
        "target_eps": episodes,
        "out_dir": out_dir,
        "log_path": os.path.join(log_dir, f"{job_id}.log"),
        "cmd": cmd,
        "attempts": 0,
    }


def _eval_spec_job(
    run_root: str,
    log_dir: str,
    spec_dir: str,
    job_id: str,
    phase: str,
    tier: str,
    spec_payload: Dict[str, Any],
    out_subdir: str,
) -> Dict[str, Any]:
    os.makedirs(spec_dir, exist_ok=True)
    spec_path = os.path.abspath(os.path.join(spec_dir, f"{job_id}.json"))
    out_dir = os.path.abspath(os.path.join(run_root, out_subdir))
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec_payload, f, indent=2)
    cmd = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_real_and_eulv",
        "--spec-json", spec_path,
        "--output-dir", out_dir,
    ]
    return {
        "id": job_id,
        "phase": phase,
        "kind": "eval",
        "tier": tier,
        "est_vram_mib": 1200 if tier == "eulv906" else 900,
        "target_eps": 0,
        "out_dir": out_dir,
        "log_path": os.path.join(log_dir, f"{job_id}.log"),
        "cmd": cmd,
        "attempts": 0,
        "spec_path": spec_path,
    }


def _build_wxg_half1(run_root: str, log_dir: str, spec_dir: str) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Half 1 on wxg (3x Tesla P100, eager mode): 50 training runs + 3 phase-gated evals."""
    jobs: List[Dict[str, Any]] = []
    # R1: Official IEEE European LV 906-Bus x Real-World OPSD 15-min chronological holdout (22 runs)
    c_eu_opsd = os.path.join(V8_CFG_DIR, "ieee_eu_lv_real_opsd_g10.yaml")
    c_eu_opsd_m = os.path.join(V8_CFG_DIR, "ieee_eu_lv_real_opsd_mean_critic.yaml")
    for sd in range(42, 47):
        jobs.append(_pg_job(run_root, log_dir, f"r1_euopsd_pg_s{sd}", "R1_eulv906_opsd", c_eu_opsd, sd, 350, f"r1_eulv906_opsd/pg_s{sd}", "eulv906", False))
        jobs.append(_baseline_job(run_root, log_dir, f"r1_euopsd_matd3_s{sd}", "R1_eulv906_opsd", "matd3_lag", c_eu_opsd, sd, 350, f"r1_eulv906_opsd/matd3_lag_s{sd}", "eulv906"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"r1_euopsd_mean_s{sd}", "R1_eulv906_opsd", c_eu_opsd_m, sd, 350, f"r1_eulv906_opsd/mean_critic_s{sd}", "eulv906", False))
        jobs.append(_baseline_job(run_root, log_dir, f"r1_euopsd_sl_s{sd}", "R1_eulv906_opsd", "safety_layer", c_eu_opsd, sd, 250, f"r1_eulv906_opsd/safety_layer_s{sd}", "eulv906"))
        jobs.append(_baseline_job(run_root, log_dir, f"r1_euopsd_mappo_s{sd}", "R1_eulv906_opsd", "mappo_lag", c_eu_opsd, sd, 250, f"r1_eulv906_opsd/mappo_lag_s{sd}", "eulv906"))
        jobs.append(_baseline_job(run_root, log_dir, f"r1_euopsd_dgppo_s{sd}", "R1_eulv906_opsd", "dgppo", c_eu_opsd, sd, 250, f"r1_eulv906_opsd/dgppo_s{sd}", "eulv906"))

    # R2: IEEE 123-bus MATD3-Lagrangian & ab_mean_critic (10 runs)
    c123_g10 = os.path.join(V4_CFG_DIR, "ieee123_g10.yaml")
    c123_mean = os.path.join(V5_CFG_DIR, "ieee123_ab_mean_critic.yaml")
    for sd in range(42, 47):
        jobs.append(_baseline_job(run_root, log_dir, f"r2_i123_matd3_s{sd}", "R2_i123_matd3_abmean", "matd3_lag", c123_g10, sd, 600, f"r2_i123_base/matd3_lag_s{sd}", "ieee123"))
        jobs.append(_pg_job(run_root, log_dir, f"r2_i123_abmean_s{sd}", "R2_i123_matd3_abmean", c123_mean, sd, 600, f"r2_i123_base/ab_mean_critic_s{sd}", "ieee123", False))

    # R3: IEEE 33-bus seasonal PG-DVMARL (9 runs) + 0.5h ultra-shallow BESS (9 runs) = 18 runs
    for season in ("summer_overvoltage", "cloudy_volatile", "winter_duck_ev"):
        cp = os.path.join(V5_CFG_DIR, f"ieee33_{season}.yaml")
        for sd in (42, 43, 44):
            jobs.append(_pg_job(run_root, log_dir, f"r3_ms33_{season}_pg_s{sd}", "R3_i33_ms_and_bess05h", cp, sd, 500, f"r3_ms33/{season}_pg_s{sd}", "ieee33", False))
    c33_b05 = os.path.join(V7_CFG_DIR, "ieee33_bess05h_g10.yaml")
    c33_b05_m = os.path.join(V7_CFG_DIR, "ieee33_bess05h_mean_critic.yaml")
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"r3_b05_pg_s{sd}", "R3_i33_ms_and_bess05h", c33_b05, sd, 500, f"r3_bess05h/pg_s{sd}", "ieee33", False))
        jobs.append(_pg_job(run_root, log_dir, f"r3_b05_mean_s{sd}", "R3_i33_ms_and_bess05h", c33_b05_m, sd, 500, f"r3_bess05h/mean_critic_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"r3_b05_matd3_s{sd}", "R3_i33_ms_and_bess05h", "matd3_lag", c33_b05, sd, 500, f"r3_bess05h/matd3_lag_s{sd}", "ieee33"))

    eval_specs: Dict[str, Dict[str, Any]] = {
        "R1_eulv906_opsd": {
            "job_id": "eval_r1_eulv906_opsd",
            "tier": "eulv906",
            "out_subdir": "eval_r1_eulv906_opsd",
            "spec": {
                "config": os.path.abspath(c_eu_opsd),
                "eval_split": "test",
                "base_seed": 85000,
                "n_seeds": 20,
                "tex_name": "tsg_r1_eulv906_opsd.tex",
                "caption": "Official IEEE European LV 906-Bus Feeder Under Unseen Chronological OPSD 15-min Test Months",
                "label": "tab:r1_eulv906_opsd",
                "methods": [
                    {"name": "PG-DVMARL (Ours)", "kind": "pg", "ckpts": [os.path.abspath(os.path.join(run_root, f"r1_eulv906_opsd/pg_s{s}/checkpoint_best.pt")) for s in range(42, 47)]},
                    {"name": "w/o CVaR (Mean Critic)", "kind": "pg", "ckpts": [os.path.abspath(os.path.join(run_root, f"r1_eulv906_opsd/mean_critic_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "MATD3-Lagrangian", "kind": "matd3_lag", "ckpts": [os.path.abspath(os.path.join(run_root, f"r1_eulv906_opsd/matd3_lag_s{s}/checkpoint_best.pt")) for s in range(42, 47)]},
                    {"name": "Single-Step Safety Layer", "kind": "safety_layer", "ckpts": [os.path.abspath(os.path.join(run_root, f"r1_eulv906_opsd/safety_layer_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "MAPPO-Lagrangian", "kind": "mappo_lag", "ckpts": [os.path.abspath(os.path.join(run_root, f"r1_eulv906_opsd/mappo_lag_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "DGPPO (1x)", "kind": "dgppo", "ckpts": [os.path.abspath(os.path.join(run_root, f"r1_eulv906_opsd/dgppo_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "Distributed ADMM", "kind": "admm", "ckpts": []},
                    {"name": "IEEE 1547 Droop", "kind": "droop", "ckpts": []},
                ],
            },
        },
        "R2_i123_matd3_abmean": {
            "job_id": "eval_r2_i123_matd3_abmean",
            "tier": "ieee123",
            "out_subdir": "eval_r2_i123_matd3_abmean",
            "spec": {
                "config": os.path.abspath(c123_g10),
                "base_seed": 80000,
                "n_seeds": 5,
                "tex_name": "tsg_r2_i123.tex",
                "caption": "IEEE 123-Bus Recovery Benchmark: MATD3-Lagrangian and Mean-Critic Ablation",
                "label": "tab:r2_i123",
                "methods": [
                    {"name": "w/o CVaR (Mean Critic)", "kind": "pg", "ckpts": [os.path.abspath(os.path.join(run_root, f"r2_i123_base/ab_mean_critic_s{s}/checkpoint_best.pt")) for s in range(42, 47)]},
                    {"name": "MATD3-Lagrangian", "kind": "matd3_lag", "ckpts": [os.path.abspath(os.path.join(run_root, f"r2_i123_base/matd3_lag_s{s}/checkpoint_best.pt")) for s in range(42, 47)]},
                ],
            },
        },
        "R3_i33_ms_and_bess05h": {
            "job_id": "eval_r3_bess05h",
            "tier": "ieee33",
            "out_subdir": "eval_r3_bess05h",
            "spec": {
                "config": os.path.abspath(c33_b05),
                "base_seed": 80000,
                "n_seeds": 5,
                "tex_name": "tsg_r3_bess05h.tex",
                "caption": "IEEE 33-Bus Ultra-Shallow 0.5 h BESS Bottleneck Benchmark",
                "label": "tab:r3_bess05h",
                "methods": [
                    {"name": "PG-DVMARL (Ours)", "kind": "pg", "ckpts": [os.path.abspath(os.path.join(run_root, f"r3_bess05h/pg_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "w/o CVaR (Mean Critic)", "kind": "pg", "ckpts": [os.path.abspath(os.path.join(run_root, f"r3_bess05h/mean_critic_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "MATD3-Lagrangian", "kind": "matd3_lag", "ckpts": [os.path.abspath(os.path.join(run_root, f"r3_bess05h/matd3_lag_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "IEEE 1547 Droop", "kind": "droop", "ckpts": []},
                ],
            },
        },
    }
    return jobs, eval_specs


def _build_wuxi_half2(run_root: str, log_dir: str, spec_dir: str) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Half 2 prepared for wuxi (3x RTX 3090, compiled mode): 74 training runs + 2 phase-gated evals."""
    jobs: List[Dict[str, Any]] = []
    # R4: IEEE 123-bus x Real-World OPSD 15-min chronological holdout (22 runs)
    c123_opsd = os.path.join(V8_CFG_DIR, "ieee123_real_opsd_g10.yaml")
    c123_opsd_m = os.path.join(V8_CFG_DIR, "ieee123_real_opsd_mean_critic.yaml")
    for sd in range(42, 47):
        jobs.append(_pg_job(run_root, log_dir, f"r4_i123opsd_pg_s{sd}", "R4_i123_opsd", c123_opsd, sd, 500, f"r4_i123_opsd/pg_s{sd}", "ieee123", True))
        jobs.append(_baseline_job(run_root, log_dir, f"r4_i123opsd_matd3_s{sd}", "R4_i123_opsd", "matd3_lag", c123_opsd, sd, 500, f"r4_i123_opsd/matd3_lag_s{sd}", "ieee123"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"r4_i123opsd_mean_s{sd}", "R4_i123_opsd", c123_opsd_m, sd, 500, f"r4_i123_opsd/mean_critic_s{sd}", "ieee123", True))
        jobs.append(_baseline_job(run_root, log_dir, f"r4_i123opsd_sl_s{sd}", "R4_i123_opsd", "safety_layer", c123_opsd, sd, 300, f"r4_i123_opsd/safety_layer_s{sd}", "ieee123"))
        jobs.append(_baseline_job(run_root, log_dir, f"r4_i123opsd_mappo_s{sd}", "R4_i123_opsd", "mappo_lag", c123_opsd, sd, 300, f"r4_i123_opsd/mappo_lag_s{sd}", "ieee123"))
        jobs.append(_baseline_job(run_root, log_dir, f"r4_i123opsd_dgppo_s{sd}", "R4_i123_opsd", "dgppo", c123_opsd, sd, 300, f"r4_i123_opsd/dgppo_s{sd}", "ieee123"))

    # R5: Official IEEE European LV 906-bus synthetic viability trap (22 runs)
    c_eu = os.path.join(V8_CFG_DIR, "ieee_eu_lv_g10.yaml")
    c_eu_m = os.path.join(V8_CFG_DIR, "ieee_eu_lv_mean_critic.yaml")
    for sd in range(42, 47):
        jobs.append(_pg_job(run_root, log_dir, f"r5_eu_pg_s{sd}", "R5_eulv906_synth", c_eu, sd, 350, f"r5_eulv906_synth/pg_s{sd}", "eulv906", True))
        jobs.append(_baseline_job(run_root, log_dir, f"r5_eu_matd3_s{sd}", "R5_eulv906_synth", "matd3_lag", c_eu, sd, 350, f"r5_eulv906_synth/matd3_lag_s{sd}", "eulv906"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"r5_eu_mean_s{sd}", "R5_eulv906_synth", c_eu_m, sd, 350, f"r5_eulv906_synth/mean_critic_s{sd}", "eulv906", True))
        jobs.append(_baseline_job(run_root, log_dir, f"r5_eu_sl_s{sd}", "R5_eulv906_synth", "safety_layer", c_eu, sd, 250, f"r5_eulv906_synth/safety_layer_s{sd}", "eulv906"))
        jobs.append(_baseline_job(run_root, log_dir, f"r5_eu_mappo_s{sd}", "R5_eulv906_synth", "mappo_lag", c_eu, sd, 250, f"r5_eulv906_synth/mappo_lag_s{sd}", "eulv906"))
        jobs.append(_baseline_job(run_root, log_dir, f"r5_eu_dgppo_s{sd}", "R5_eulv906_synth", "dgppo", c_eu, sd, 250, f"r5_eulv906_synth/dgppo_s{sd}", "eulv906"))

    # R6: IEEE 123-bus extreme stress (25% Z-noise, 0.5h BESS/85% tr., 50%/100% cyber blackout) (30 runs)
    for cname, tag in (
        ("ieee123_znoise25_g10.yaml", "zn25_pg"),
        ("ieee123_znoise25_plain_gat.yaml", "zn25_plain"),
        ("ieee123_bess05h_tr85_g10.yaml", "b05_pg"),
        ("ieee123_bess05h_tr85_mean_critic.yaml", "b05_mean"),
        ("ieee123_cyber_drop50_g10.yaml", "d50_pg"),
        ("ieee123_cyber_drop50_mean_critic.yaml", "d50_mean"),
        ("ieee123_cyber_drop100_g10.yaml", "d100_pg"),
        ("ieee123_cyber_drop100_mean_critic.yaml", "d100_mean"),
    ):
        cp = os.path.join(V7_CFG_DIR, cname)
        for sd in (42, 43, 44):
            jobs.append(_pg_job(run_root, log_dir, f"r6_{tag}_s{sd}", "R6_i123_extreme", cp, sd, 600, f"r6_i123_extreme/{tag}_s{sd}", "ieee123", True))
    for cname, tag in (
        ("ieee123_cyber_drop50_g10.yaml", "d50_matd3"),
        ("ieee123_cyber_drop100_g10.yaml", "d100_matd3"),
    ):
        cp = os.path.join(V7_CFG_DIR, cname)
        for sd in (42, 43, 44):
            jobs.append(_baseline_job(run_root, log_dir, f"r6_{tag}_s{sd}", "R6_i123_extreme", "matd3_lag", cp, sd, 600, f"r6_i123_extreme/{tag}_s{sd}", "ieee123"))

    eval_specs: Dict[str, Dict[str, Any]] = {
        "R4_i123_opsd": {
            "job_id": "eval_r4_i123_opsd",
            "tier": "ieee123",
            "out_subdir": "eval_r4_i123_opsd",
            "spec": {
                "config": os.path.abspath(c123_opsd),
                "eval_split": "test",
                "base_seed": 85000,
                "n_seeds": 20,
                "tex_name": "tsg_r4_i123_opsd.tex",
                "caption": "IEEE 123-Bus Multi-Voltage Feeder Under Unseen Chronological OPSD 15-min Test Months",
                "label": "tab:r4_i123_opsd",
                "methods": [
                    {"name": "PG-DVMARL (Ours)", "kind": "pg", "ckpts": [os.path.abspath(os.path.join(run_root, f"r4_i123_opsd/pg_s{s}/checkpoint_best.pt")) for s in range(42, 47)]},
                    {"name": "w/o CVaR (Mean Critic)", "kind": "pg", "ckpts": [os.path.abspath(os.path.join(run_root, f"r4_i123_opsd/mean_critic_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "MATD3-Lagrangian", "kind": "matd3_lag", "ckpts": [os.path.abspath(os.path.join(run_root, f"r4_i123_opsd/matd3_lag_s{s}/checkpoint_best.pt")) for s in range(42, 47)]},
                    {"name": "Single-Step Safety Layer", "kind": "safety_layer", "ckpts": [os.path.abspath(os.path.join(run_root, f"r4_i123_opsd/safety_layer_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "MAPPO-Lagrangian", "kind": "mappo_lag", "ckpts": [os.path.abspath(os.path.join(run_root, f"r4_i123_opsd/mappo_lag_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "DGPPO (1x)", "kind": "dgppo", "ckpts": [os.path.abspath(os.path.join(run_root, f"r4_i123_opsd/dgppo_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "Distributed ADMM", "kind": "admm", "ckpts": []},
                    {"name": "IEEE 1547 Droop", "kind": "droop", "ckpts": []},
                ],
            },
        },
        "R5_eulv906_synth": {
            "job_id": "eval_r5_eulv906_synth",
            "tier": "eulv906",
            "out_subdir": "eval_r5_eulv906_synth",
            "spec": {
                "config": os.path.abspath(c_eu),
                "base_seed": 80000,
                "n_seeds": 10,
                "tex_name": "tsg_r5_eulv906_synth.tex",
                "caption": "Official IEEE European LV 906-Bus High-R/X Feeder Under Synthetic Viability Trap",
                "label": "tab:r5_eulv906_synth",
                "methods": [
                    {"name": "PG-DVMARL (Ours)", "kind": "pg", "ckpts": [os.path.abspath(os.path.join(run_root, f"r5_eulv906_synth/pg_s{s}/checkpoint_best.pt")) for s in range(42, 47)]},
                    {"name": "w/o CVaR (Mean Critic)", "kind": "pg", "ckpts": [os.path.abspath(os.path.join(run_root, f"r5_eulv906_synth/mean_critic_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "MATD3-Lagrangian", "kind": "matd3_lag", "ckpts": [os.path.abspath(os.path.join(run_root, f"r5_eulv906_synth/matd3_lag_s{s}/checkpoint_best.pt")) for s in range(42, 47)]},
                    {"name": "Single-Step Safety Layer", "kind": "safety_layer", "ckpts": [os.path.abspath(os.path.join(run_root, f"r5_eulv906_synth/safety_layer_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "MAPPO-Lagrangian", "kind": "mappo_lag", "ckpts": [os.path.abspath(os.path.join(run_root, f"r5_eulv906_synth/mappo_lag_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "DGPPO (1x)", "kind": "dgppo", "ckpts": [os.path.abspath(os.path.join(run_root, f"r5_eulv906_synth/dgppo_s{s}/checkpoint_best.pt")) for s in (42, 43, 44)]},
                    {"name": "Distributed ADMM", "kind": "admm", "ckpts": []},
                    {"name": "IEEE 1547 Droop", "kind": "droop", "ckpts": []},
                ],
            },
        },
    }
    return jobs, eval_specs


def _max_slots(half: str, tier: str, free_mib: int) -> int:
    if half == "wxg_half1":
        if tier in ("eulv906", "ieee123"):
            return 2 if free_mib >= 5000 else 1
        return 3 if free_mib >= 4000 else 1
    # wuxi_half2 on 3x RTX 3090 (coexistence-friendly)
    if free_mib < 6000:
        return 1
    if tier in ("eulv906", "ieee123"):
        return 3 if free_mib >= 12000 else 2
    return 4 if free_mib >= 12000 else 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-half recovery scheduler for real-world OPSD, EU LV 906-bus, and companion benchmarks.")
    parser.add_argument("--half", required=True, choices=["wxg_half1", "wuxi_half2"])
    parser.add_argument("--max-launch-hours", type=float, default=48.0)
    args = parser.parse_args()

    half = args.half
    run_root = os.path.abspath(os.path.join(OUT_ROOT, "campaign_v8_wxg_half1" if half == "wxg_half1" else "campaign_v6_wuxi_half2"))
    log_dir = os.path.join(run_root, "logs")
    spec_dir = os.path.join(run_root, "eval_specs")
    status_path = os.path.join(run_root, "scheduler_status.json")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(spec_dir, exist_ok=True)
    os.makedirs(INDUCTOR_CACHE, exist_ok=True)

    all_jobs, eval_specs = (_build_wxg_half1 if half == "wxg_half1" else _build_wuxi_half2)(run_root, log_dir, spec_dir)
    pending: List[Dict[str, Any]] = []
    done_ids: Set[str] = set()
    failed_ids: List[str] = []
    eval_queued: Set[str] = set()

    for j in all_jobs:
        if j["target_eps"] > 0 and _is_run_complete(j["out_dir"], j["target_eps"]):
            done_ids.add(j["id"])
        else:
            pending.append(j)

    running: Dict[str, Tuple[Dict[str, Any], subprocess.Popen, int, float, Any]] = {}
    last_launch: Dict[int, float] = {}
    retry_after: Dict[str, float] = {}
    t_start = time.time()
    vram_margin = 2000
    soft_stopped = False

    _log(f"Scheduler [{half}] started: total_train={len(all_jobs)}, pending={len(pending)}, skipped_done={len(done_ids)}")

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
            "half": half,
            "updated_at": _ts(),
            "elapsed_h": round((time.time() - t_start) / 3600.0, 3),
            "free_disk_gib": round(_free_disk_gib(run_root), 2),
            "soft_stopped": soft_stopped,
            "total": len(all_jobs),
            "done": len(done_ids),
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
                }
                for jid, info in sorted(running.items(), key=lambda kv: (kv[1][2], kv[0]))
            ],
        }
        tmp = status_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)
        os.replace(tmp, status_path)

    while (pending and not soft_stopped) or running:
        now = time.time()
        elapsed_h = (now - t_start) / 3600.0

        # 1. Reap finished jobs
        fin = []
        for jid, (j, proc, gid, st, fh) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                fh.close()
                fin.append(jid)
                dur_m = (now - st) / 60.0
                if rc == 0:
                    done_ids.add(jid)
                    _log(f"DONE   [{j['phase']}] {jid} on GPU {gid} ({dur_m:.1f}m)")
                elif j["attempts"] < 2 and not soft_stopped:
                    retry_after[jid] = now + 30.0
                    pending.insert(0, j)
                    _log(f"RETRY  [{j['phase']}] {jid} rc={rc} on GPU {gid} ({dur_m:.1f}m)")
                else:
                    failed_ids.append(jid)
                    _log(f"FAILED [{j['phase']}] {jid} rc={rc} on GPU {gid} ({dur_m:.1f}m)")
        for jid in fin:
            running.pop(jid, None)

        # 2. Queue phase-gated evaluations once all training jobs in a phase complete
        for ph_key, es in eval_specs.items():
            if ph_key in eval_queued:
                continue
            ph_jobs = [j for j in all_jobs if j["phase"] == ph_key and j["kind"] != "eval"]
            if ph_jobs and all((j["id"] in done_ids or j["id"] in failed_ids) for j in ph_jobs):
                eval_job = _eval_spec_job(
                    run_root, log_dir, spec_dir,
                    es["job_id"], "EVAL", es["tier"], es["spec"], es["out_subdir"],
                )
                all_jobs.append(eval_job)
                pending.insert(0, eval_job)
                eval_queued.add(ph_key)
                _log(f"QUEUED EVAL [{ph_key}] -> {es['job_id']}")

        # 3. Soft cap check
        if not soft_stopped and elapsed_h >= args.max_launch_hours and pending:
            if any(j["kind"] != "eval" for j in pending):
                soft_stopped = True
                _log(f"SOFT CAP reached ({elapsed_h:.2f}h); draining {len(running)} active jobs")

        # 4. Dispatch pending jobs
        free_map = _gpu_free_mib()
        disk_free = _free_disk_gib(run_root)
        if not soft_stopped and disk_free >= 2.0:
            for gid in sorted(free_map.keys()):
                if not pending:
                    break
                if (now - last_launch.get(gid, 0.0)) < 10.0:
                    continue
                free_m = free_map[gid]
                active_g = sum(1 for info in running.values() if info[2] == gid)
                chosen_idx: Optional[int] = None
                for idx, cand in enumerate(pending):
                    if retry_after.get(cand["id"], 0.0) > now:
                        continue
                    if free_m < cand["est_vram_mib"] + vram_margin:
                        continue
                    cap = _max_slots(half, cand["tier"], free_m)
                    if active_g >= cap:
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
                    last_launch[gid] = now
                    _log(f"LAUNCH [{j['phase']}] {j['id']} -> GPU {gid} pid={proc.pid} (free={free_m}MiB, active={active_g+1})")

        _write_status(free_map)
        if (pending and not soft_stopped) or running:
            time.sleep(15.0)

    _write_status(_gpu_free_mib())
    _log(f"=== SCHEDULER [{half}] COMPLETE === done={len(done_ids)}, failed={len(failed_ids)}")


if __name__ == "__main__":
    main()
