"""Load-Balanced Multi-Server Dynamic GPU Queue Scheduler (v5: `wansen` & `wxg`).

Supports:
  - `--profile wansen`: 4x RTX 4090-48GB (compiled Triton, ~15.5-16.5h queue)
      W1: IEEE 33-bus budget-matched 1,000-ep ablations + `ab_mean_critic` (25 runs)
      W2: IEEE 123-bus budget-matched 800-ep ablations + `ab_mean_critic` (25 runs)
      W3: IEEE 123-bus `matd3_lag` + `dgppo_5x` + 10-seed `g10` extension (13 runs)
      W4: IEEE 33-bus multi-season `PG-DVMARL` (15 runs)
  - `--profile wxg`: 3x Tesla P100-16GB @ 125W (eager + fused AdamW, soft time cap)
      X1: IEEE 33-bus Off-Policy `MATD3-Lagrangian` (10s 1000ep + 5s stress125)
      X2: IEEE 33-bus multi-season baselines (36 runs)
      X3: IEEE 33-bus 10-seed baseline extension `s47..s51` (20 runs)
      X4: Physical baseline multi-season & 7-day rolling evaluator (1 job)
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
V6_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v6_innovation")
V7_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v7_sync_wave")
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
    return float(shutil.disk_usage(path).free) / float(1024 ** 3)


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
    out_dir = os.path.join(run_root, out_subdir)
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
    out_dir = os.path.join(run_root, out_subdir)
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
        "log_path": os.path.join(log_dir, f"{job_id}.log"),
        "cmd": cmd,
        "attempts": 0,
    }


def _build_wansen_queue(run_root: str, log_dir: str) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    # W1: IEEE 33-bus budget-matched 1,000-ep ablations + mean_critic (25 runs)
    w1_cfgs = [
        ("ab_mean_critic", os.path.join(V5_CFG_DIR, "ieee33_ab_mean_critic.yaml")),
        ("ab_no_trunc", os.path.join(V4_CFG_DIR, "ieee33_ab_no_trunc.yaml")),
        ("ab_single_step_bp", os.path.join(V4_CFG_DIR, "ieee33_ab_single_step_bp.yaml")),
        ("ab_plain_gat", os.path.join(V4_CFG_DIR, "ieee33_ab_plain_gat.yaml")),
        ("ab_no_shield_res", os.path.join(V4_CFG_DIR, "ieee33_ab_no_shield_res.yaml")),
    ]
    for name, cpath in w1_cfgs:
        for sd in (42, 43, 44, 45, 46):
            jobs.append(
                _pg_job(run_root, log_dir, f"w1_i33_{name}_s{sd}", "W1_ab33_1000ep", cpath, sd, 1000, f"w1_ab33/{name}_s{sd}", "ieee33", True)
            )

    # W2: IEEE 123-bus budget-matched 800-ep ablations + mean_critic (25 runs)
    w2_cfgs = [
        ("ab_mean_critic", os.path.join(V5_CFG_DIR, "ieee123_ab_mean_critic.yaml")),
        ("ab_no_trunc", os.path.join(V4_CFG_DIR, "ieee123_ab_no_trunc.yaml")),
        ("ab_single_step_bp", os.path.join(V4_CFG_DIR, "ieee123_ab_single_step_bp.yaml")),
        ("ab_plain_gat", os.path.join(V4_CFG_DIR, "ieee123_ab_plain_gat.yaml")),
        ("ab_no_shield_res", os.path.join(V4_CFG_DIR, "ieee123_ab_no_shield_res.yaml")),
    ]
    for name, cpath in w2_cfgs:
        for sd in (42, 43, 44, 45, 46):
            jobs.append(
                _pg_job(run_root, log_dir, f"w2_i123_{name}_s{sd}", "W2_ab123_800ep", cpath, sd, 800, f"w2_ab123/{name}_s{sd}", "ieee123", True)
            )

    # W3: IEEE 123-bus matd3_lag (5s 800ep) + dgppo_5x (3s 2000ep) + g10 10-seed extension (s47..s51 800ep)
    cfg123_g10 = os.path.join(V4_CFG_DIR, "ieee123_g10.yaml")
    for sd in (42, 43, 44, 45, 46):
        jobs.append(
            _baseline_job(run_root, log_dir, f"w3_i123_matd3_s{sd}", "W3_base_ext123", "matd3_lag", cfg123_g10, sd, 800, f"w3_base123/matd3_lag_s{sd}", "ieee123")
        )
    for sd in (44, 45, 46):
        jobs.append(
            _baseline_job(run_root, log_dir, f"w3_i123_dgppo5x_s{sd}", "W3_base_ext123", "dgppo_5x", cfg123_g10, sd, 400, f"w3_base123/dgppo_5x_s{sd}", "ieee123")
        )
    for sd in (47, 48, 49, 50, 51):
        jobs.append(
            _pg_job(run_root, log_dir, f"w3_i123_g10_s{sd}", "W3_base_ext123", cfg123_g10, sd, 800, f"w3_deep123_ext/ieee123_g10_s{sd}", "ieee123", True)
        )

    # W4: IEEE 33-bus Multi-Season PG-DVMARL (15 runs x 600 ep)
    for season in ("summer_overvoltage", "cloudy_volatile", "winter_duck_ev"):
        cpath = os.path.join(V5_CFG_DIR, f"ieee33_{season}.yaml")
        for sd in (42, 43, 44, 45, 46):
            jobs.append(
                _pg_job(run_root, log_dir, f"w4_ms_{season}_pg_s{sd}", "W4_multiseason33", cpath, sd, 600, f"w4_multiseason33/{season}_pg_s{sd}", "ieee33", True)
            )
    return jobs


def _build_wxg_queue(run_root: str, log_dir: str) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    cfg33_g10 = os.path.join(V4_CFG_DIR, "ieee33_g10.yaml")
    cfg33_st125 = os.path.join(V4_CFG_DIR, "ieee33_stress125.yaml")

    # X1: Priority 1 — Off-Policy MATD3-Lagrangian (10s x 1,000 ep + 5s stress125 x 400 ep)
    for sd in range(42, 52):
        jobs.append(
            _baseline_job(run_root, log_dir, f"x1_i33_matd3_s{sd}", "X1_matd3_33", "matd3_lag", cfg33_g10, sd, 1000, f"x1_matd3_33/matd3_lag_s{sd}", "ieee33")
        )
    for sd in (42, 43, 44, 45, 46):
        jobs.append(
            _baseline_job(run_root, log_dir, f"x1_stress125_matd3_s{sd}", "X1_matd3_33", "matd3_lag", cfg33_st125, sd, 400, f"x1_stress125/matd3_lag_s{sd}", "ieee33")
        )

    # X2: Priority 2 — Complete Multi-Season Baselines (36 runs x 400 ep;
    # completed summer/cloudy runs are auto-skipped via _is_run_complete)
    for season in ("summer_overvoltage", "cloudy_volatile", "winter_duck_ev"):
        cpath = os.path.join(V5_CFG_DIR, f"ieee33_{season}.yaml")
        for alg in ("safety_layer", "mappo_lag", "dgppo", "matd3_lag"):
            for sd in (42, 43, 44):
                jobs.append(
                    _baseline_job(run_root, log_dir, f"x2_ms_{season}_{alg}_s{sd}", "X2_ms_base33", alg, cpath, sd, 400, f"x2_multiseason33/{season}_{alg}_s{sd}", "ieee33")
                )

    # X3: Priority 3 — 10-Seed Baseline Extension s47..s51 (20 runs)
    for alg in ("dgppo", "mappo_lag", "safety_layer"):
        for sd in (47, 48, 49, 50, 51):
            jobs.append(
                _baseline_job(run_root, log_dir, f"x3_i33_{alg}_s{sd}", "X3_ext10s_base33", alg, cfg33_g10, sd, 400, f"x3_ext10s33/{alg}_s{sd}", "ieee33")
            )
    for sd in (47, 48, 49, 50, 51):
        jobs.append(
            _baseline_job(run_root, log_dir, f"x3_i33_dgppo5x_s{sd}", "X3_ext10s_base33", "dgppo_5x", cfg33_g10, sd, 400, f"x3_ext10s33/dgppo_5x_s{sd}", "ieee33")
        )

    # X4: Priority 4 — Multi-season & 7-day rolling evaluator (physical baselines + X1 MATD3 ckpts)
    eval_out = os.path.join(run_root, "eval_ms7_wxg_baselines")
    matd3_ckpts = [
        os.path.join(run_root, f"x1_matd3_33/matd3_lag_s{sd}/checkpoint_best.pt")
        for sd in range(42, 47)
    ]
    eval_cmd = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_multiseason_and_7day",
        "--config", cfg33_g10,
        "--n-seeds", "5", "--base-seed", "80000",
        "--output-dir", eval_out,
    ]
    if all(os.path.exists(p) for p in matd3_ckpts):
        eval_cmd += ["--matd3-ckpts"] + matd3_ckpts
    jobs.append(
        {
            "id": "x4_eval_ms7_baselines",
            "phase": "X4_eval",
            "kind": "eval",
            "tier": "ieee33",
            "est_vram_mib": 700,
            "target_eps": 0,
            "out_dir": eval_out,
            "log_path": os.path.join(log_dir, "x4_eval_ms7_baselines.log"),
            "cmd": eval_cmd,
            "attempts": 0,
        }
    )

    # X5: Priority 5 — Wave 2 Extreme Stress & Noise Baseline Completion (18 runs, zero overlap)
    for sd in (42, 43, 44):
        jobs.append(
            _baseline_job(run_root, log_dir, f"x5_stress125_dgppo5x_s{sd}", "X5_extra_stress33", "dgppo_5x", cfg33_st125, sd, 400, f"x5_stress125/dgppo_5x_s{sd}", "ieee33")
        )
    for alg in ("safety_layer", "mappo_lag", "dgppo"):
        for sd in (45, 46):
            jobs.append(
                _baseline_job(run_root, log_dir, f"x5_stress125_{alg}_s{sd}", "X5_extra_stress33", alg, cfg33_st125, sd, 400, f"x5_stress125/{alg}_s{sd}", "ieee33")
            )
    cfg33_st140 = os.path.join(V5_CFG_DIR, "ieee33_stress140.yaml")
    for alg in ("dgppo", "mappo_lag"):
        for sd in (42, 43, 44):
            jobs.append(
                _baseline_job(run_root, log_dir, f"x5_stress140_{alg}_s{sd}", "X5_extra_stress33", alg, cfg33_st140, sd, 400, f"x5_stress140/{alg}_s{sd}", "ieee33")
            )
    cfg33_zn15 = os.path.join(V4_CFG_DIR, "ieee33_znoise15.yaml")
    for sd in (42, 43, 44):
        jobs.append(
            _baseline_job(run_root, log_dir, f"x5_znoise15_matd3_s{sd}", "X5_extra_stress33", "matd3_lag", cfg33_zn15, sd, 400, f"x5_znoise15/matd3_lag_s{sd}", "ieee33")
        )
    return jobs


def _build_wansen_v6_queue(run_root: str, log_dir: str) -> List[Dict[str, Any]]:
    """Wave 2 on wansen (strictly VRAM-safe alongside co-located jobs)."""
    jobs: List[Dict[str, Any]] = []
    cfg123_g10 = os.path.join(V4_CFG_DIR, "ieee123_g10.yaml")

    # W5: IEEE 123-Bus 10-Seed Baseline Extension (s47..s51, 20 runs)
    for sd in (47, 48, 49, 50, 51):
        jobs.append(
            _baseline_job(run_root, log_dir, f"w5_i123_matd3_s{sd}", "W5_i123_ext10s", "matd3_lag", cfg123_g10, sd, 800, f"w5_ext10s123/matd3_lag_s{sd}", "ieee123")
        )
    for alg in ("safety_layer", "mappo_lag", "dgppo"):
        for sd in (47, 48, 49, 50, 51):
            jobs.append(
                _baseline_job(run_root, log_dir, f"w5_i123_{alg}_s{sd}", "W5_i123_ext10s", alg, cfg123_g10, sd, 400, f"w5_ext10s123/{alg}_s{sd}", "ieee123")
            )

    # W6: IEEE 123-Bus Hyperparameter Sensitivity (8 configs x 3 seeds x 400 ep = 24 runs)
    sens_123 = [
        "ieee123_sens_dc08", "ieee123_sens_dc12", "ieee123_sens_dc26",
        "ieee123_sens_cvar80", "ieee123_sens_cvar90", "ieee123_sens_cvar99",
        "ieee123_sens_khop1", "ieee123_sens_khop3",
    ]
    for sn in sens_123:
        cpath = os.path.join(V5_CFG_DIR, f"{sn}.yaml")
        for sd in (42, 43, 44):
            jobs.append(
                _pg_job(run_root, log_dir, f"w6_{sn}_s{sd}", "W6_i123_sens", cpath, sd, 400, f"w6_sens123/{sn}_s{sd}", "ieee123", True)
            )
    return jobs


def _build_wxg_v6_queue(run_root: str, log_dir: str) -> List[Dict[str, Any]]:
    """Wave 2/3 synchronized IEEE 33-bus queue on wxg (109 jobs, ~14-16h across 3x P100)."""
    jobs: List[Dict[str, Any]] = []
    v5_wxg = os.path.join(OUT_ROOT, "campaign_v5_wxg")
    cfg33_g10 = os.path.join(V4_CFG_DIR, "ieee33_g10.yaml")

    # Y1: Eval jobs for completed campaign_v5_wxg (queued FIRST)
    eval_10s_out = os.path.join(run_root, "eval_i33_10seed_baselines")
    matd3_10 = [os.path.join(v5_wxg, f"x1_matd3_33/matd3_lag_s{s}/checkpoint_best.pt") for s in range(42, 52)]
    dg_s47 = [os.path.join(v5_wxg, f"x3_ext10s33/dgppo_s{s}/checkpoint_best.pt") for s in range(47, 52)]
    dg5_s47 = [os.path.join(v5_wxg, f"x3_ext10s33/dgppo_5x_s{s}/checkpoint_best.pt") for s in range(47, 52)]
    mp_s47 = [os.path.join(v5_wxg, f"x3_ext10s33/mappo_lag_s{s}/checkpoint_best.pt") for s in range(47, 52)]
    sl_s47 = [os.path.join(v5_wxg, f"x3_ext10s33/safety_layer_s{s}/checkpoint_best.pt") for s in range(47, 52)]
    cmd_e1 = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_and_latex",
        "--config", cfg33_g10, "--n-seeds", "5", "--base-seed", "80000",
        "--output-dir", eval_10s_out,
    ]
    for flag, plist in (
        ("--matd3-ckpts", matd3_10),
        ("--dgppo-ckpts", dg_s47),
        ("--dgppo5x-ckpts", dg5_s47),
        ("--mappo-ckpts", mp_s47),
        ("--sl-ckpts", sl_s47),
    ):
        ok = [p for p in plist if os.path.exists(p)]
        if ok:
            cmd_e1 += [flag] + ok
    jobs.append({
        "id": "y1_eval_i33_10seed_baselines", "phase": "Y1_eval_v5_wxg", "kind": "eval",
        "tier": "ieee33", "est_vram_mib": 700, "target_eps": 0, "out_dir": eval_10s_out,
        "log_path": os.path.join(log_dir, "y1_eval_i33_10seed_baselines.log"), "cmd": cmd_e1, "attempts": 0,
    })

    eval_ms_out = os.path.join(run_root, "eval_i33_ms_7day_baselines")
    cmd_e2 = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_multiseason_and_7day",
        "--config", cfg33_g10, "--n-seeds", "5", "--base-seed", "80000", "--skip-opf",
        "--output-dir", eval_ms_out,
    ]
    for flag, plist in (
        ("--matd3-ckpts", matd3_10[:5]),
        ("--dgppo-ckpts", dg_s47),
        ("--mappo-ckpts", mp_s47),
        ("--sl-ckpts", sl_s47),
    ):
        ok = [p for p in plist if os.path.exists(p)]
        if ok:
            cmd_e2 += [flag] + ok
    jobs.append({
        "id": "y1_eval_i33_ms_baselines", "phase": "Y1_eval_v5_wxg", "kind": "eval",
        "tier": "ieee33", "est_vram_mib": 700, "target_eps": 0, "out_dir": eval_ms_out,
        "log_path": os.path.join(log_dir, "y1_eval_i33_ms_baselines.log"), "cmd": cmd_e2, "attempts": 0,
    })

    # Y2: Cyber 50% blackout & 100% zero-comm on IEEE 33-bus (34 runs)
    c50 = os.path.join(V7_CFG_DIR, "ieee33_cyber_drop50_g10.yaml")
    c50_m = os.path.join(V7_CFG_DIR, "ieee33_cyber_drop50_mean_critic.yaml")
    for sd in range(42, 47):
        jobs.append(_pg_job(run_root, log_dir, f"y2_d50_pg_s{sd}", "Y2_i33_cyber_blackout", c50, sd, 600, f"y2_cyber50/pg_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"y2_d50_matd3_s{sd}", "Y2_i33_cyber_blackout", "matd3_lag", c50, sd, 600, f"y2_cyber50/matd3_lag_s{sd}", "ieee33"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"y2_d50_mean_s{sd}", "Y2_i33_cyber_blackout", c50_m, sd, 600, f"y2_cyber50/mean_critic_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"y2_d50_mappo_s{sd}", "Y2_i33_cyber_blackout", "mappo_lag", c50, sd, 400, f"y2_cyber50/mappo_lag_s{sd}", "ieee33"))
        jobs.append(_baseline_job(run_root, log_dir, f"y2_d50_dgppo_s{sd}", "Y2_i33_cyber_blackout", "dgppo", c50, sd, 400, f"y2_cyber50/dgppo_s{sd}", "ieee33"))

    c100 = os.path.join(V7_CFG_DIR, "ieee33_cyber_drop100_g10.yaml")
    c100_m = os.path.join(V7_CFG_DIR, "ieee33_cyber_drop100_mean_critic.yaml")
    for sd in (42, 43, 44, 45):
        jobs.append(_pg_job(run_root, log_dir, f"y2_d100_pg_s{sd}", "Y2_i33_cyber_blackout", c100, sd, 600, f"y2_cyber100/pg_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"y2_d100_matd3_s{sd}", "Y2_i33_cyber_blackout", "matd3_lag", c100, sd, 600, f"y2_cyber100/matd3_lag_s{sd}", "ieee33"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"y2_d100_mean_s{sd}", "Y2_i33_cyber_blackout", c100_m, sd, 600, f"y2_cyber100/mean_critic_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"y2_d100_mappo_s{sd}", "Y2_i33_cyber_blackout", "mappo_lag", c100, sd, 400, f"y2_cyber100/mappo_lag_s{sd}", "ieee33"))

    # Y3: High AMI Sensor Noise (0.008 p.u. + 15% drop) on IEEE 33-bus (20 runs)
    cn8 = os.path.join(V7_CFG_DIR, "ieee33_ami_noise008_g10.yaml")
    cn8_m = os.path.join(V7_CFG_DIR, "ieee33_ami_noise008_mean_critic.yaml")
    cn8_ns = os.path.join(V7_CFG_DIR, "ieee33_ami_noise008_no_shield_res.yaml")
    for sd in range(42, 47):
        jobs.append(_pg_job(run_root, log_dir, f"y3_ami008_pg_s{sd}", "Y3_i33_ami_noise008", cn8, sd, 600, f"y3_ami008/pg_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"y3_ami008_matd3_s{sd}", "Y3_i33_ami_noise008", "matd3_lag", cn8, sd, 600, f"y3_ami008/matd3_lag_s{sd}", "ieee33"))
    for sd in (42, 43, 44, 45):
        jobs.append(_pg_job(run_root, log_dir, f"y3_ami008_mean_s{sd}", "Y3_i33_ami_noise008", cn8_m, sd, 600, f"y3_ami008/mean_critic_s{sd}", "ieee33", False))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"y3_ami008_nosh_s{sd}", "Y3_i33_ami_noise008", cn8_ns, sd, 600, f"y3_ami008/no_shield_res_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"y3_ami008_mappo_s{sd}", "Y3_i33_ami_noise008", "mappo_lag", cn8, sd, 400, f"y3_ami008/mappo_lag_s{sd}", "ieee33"))

    # Y4: IEEE 33-bus 10-seed ablation extension s47..s51 (25 runs)
    ab33_cfgs = [
        ("ab_mean_critic", os.path.join(V5_CFG_DIR, "ieee33_ab_mean_critic.yaml")),
        ("ab_no_trunc", os.path.join(V4_CFG_DIR, "ieee33_ab_no_trunc.yaml")),
        ("ab_single_step_bp", os.path.join(V4_CFG_DIR, "ieee33_ab_single_step_bp.yaml")),
        ("ab_plain_gat", os.path.join(V4_CFG_DIR, "ieee33_ab_plain_gat.yaml")),
        ("ab_no_shield_res", os.path.join(V4_CFG_DIR, "ieee33_ab_no_shield_res.yaml")),
    ]
    for name, cpath in ab33_cfgs:
        for sd in range(47, 52):
            jobs.append(_pg_job(run_root, log_dir, f"y4_i33_{name}_s{sd}", "Y4_i33_ablation_10s", cpath, sd, 600, f"y4_ab33_ext/{name}_s{sd}", "ieee33", False))

    # Y5: BESS duration curve (0.5h, 1.5h) & shield weight c_sh curve (0.1, 0.6) (28 runs)
    b05 = os.path.join(V7_CFG_DIR, "ieee33_bess05h_g10.yaml")
    b05_m = os.path.join(V7_CFG_DIR, "ieee33_bess05h_mean_critic.yaml")
    b15 = os.path.join(V7_CFG_DIR, "ieee33_bess15h_g10.yaml")
    for sd in (42, 43, 44, 45):
        jobs.append(_pg_job(run_root, log_dir, f"y5_b05_pg_s{sd}", "Y5_i33_bess_and_csh", b05, sd, 600, f"y5_bess05h/pg_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"y5_b05_matd3_s{sd}", "Y5_i33_bess_and_csh", "matd3_lag", b05, sd, 600, f"y5_bess05h/matd3_lag_s{sd}", "ieee33"))
        jobs.append(_pg_job(run_root, log_dir, f"y5_b15_pg_s{sd}", "Y5_i33_bess_and_csh", b15, sd, 600, f"y5_bess15h/pg_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"y5_b15_matd3_s{sd}", "Y5_i33_bess_and_csh", "matd3_lag", b15, sd, 600, f"y5_bess15h/matd3_lag_s{sd}", "ieee33"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"y5_b05_mean_s{sd}", "Y5_i33_bess_and_csh", b05_m, sd, 600, f"y5_bess05h/mean_critic_s{sd}", "ieee33", False))
        jobs.append(_baseline_job(run_root, log_dir, f"y5_b05_sl_s{sd}", "Y5_i33_bess_and_csh", "safety_layer", b05, sd, 400, f"y5_bess05h/safety_layer_s{sd}", "ieee33"))
    for cn in ("ieee33_csh01", "ieee33_csh06"):
        cp = os.path.join(V7_CFG_DIR, f"{cn}.yaml")
        for sd in (42, 43, 44):
            jobs.append(_pg_job(run_root, log_dir, f"y5_{cn}_s{sd}", "Y5_i33_bess_and_csh", cp, sd, 500, f"y5_csh/{cn}_s{sd}", "ieee33", False))

    return jobs


def _build_wansen_v7_queue(run_root: str, log_dir: str) -> List[Dict[str, Any]]:
    """Wave 3 heavy IEEE 123-bus queue on wansen GPUs 2 & 3 (119 jobs, ~15-16h)."""
    jobs: List[Dict[str, Any]] = []
    v5_wan = os.path.join(OUT_ROOT, "campaign_v5_wansen")
    v6_wan = os.path.join(OUT_ROOT, "campaign_v6_wansen")
    cfg123_g10 = os.path.join(V4_CFG_DIR, "ieee123_g10.yaml")

    # W7: Eval job for completed campaign_v6_wansen 10-seed s47..s51 IEEE 123-bus
    eval_123_out = os.path.join(run_root, "eval_i123_10seed_s47_51")
    cmd_e = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_and_latex",
        "--config", cfg123_g10, "--n-seeds", "5", "--base-seed", "80000",
        "--output-dir", eval_123_out,
    ]
    for flag, plist in (
        ("--pg-ckpts", [os.path.join(v5_wan, f"w3_deep123_ext/ieee123_g10_s{s}/checkpoint_best.pt") for s in range(47, 52)]),
        ("--matd3-ckpts", [os.path.join(v6_wan, f"w5_ext10s123/matd3_lag_s{s}/checkpoint_best.pt") for s in range(47, 52)]),
        ("--sl-ckpts", [os.path.join(v6_wan, f"w5_ext10s123/safety_layer_s{s}/checkpoint_best.pt") for s in range(47, 52)]),
        ("--mappo-ckpts", [os.path.join(v6_wan, f"w5_ext10s123/mappo_lag_s{s}/checkpoint_best.pt") for s in range(47, 52)]),
        ("--dgppo-ckpts", [os.path.join(v6_wan, f"w5_ext10s123/dgppo_s{s}/checkpoint_best.pt") for s in range(47, 52)]),
    ):
        ok = [p for p in plist if os.path.exists(p)]
        if ok:
            cmd_e += [flag] + ok
    jobs.append({
        "id": "w7_eval_i123_s47_51", "phase": "W7_eval_v6_wansen", "kind": "eval",
        "tier": "ieee123", "est_vram_mib": 1000, "target_eps": 0, "out_dir": eval_123_out,
        "log_path": os.path.join(log_dir, "w7_eval_i123_s47_51.log"), "cmd": cmd_e, "attempts": 0,
    })

    # W8: IEEE 123-bus 10-seed ablation extension s47..s51 (25 runs)
    ab123_cfgs = [
        ("ab_mean_critic", os.path.join(V5_CFG_DIR, "ieee123_ab_mean_critic.yaml")),
        ("ab_no_trunc", os.path.join(V4_CFG_DIR, "ieee123_ab_no_trunc.yaml")),
        ("ab_single_step_bp", os.path.join(V4_CFG_DIR, "ieee123_ab_single_step_bp.yaml")),
        ("ab_plain_gat", os.path.join(V4_CFG_DIR, "ieee123_ab_plain_gat.yaml")),
        ("ab_no_shield_res", os.path.join(V4_CFG_DIR, "ieee123_ab_no_shield_res.yaml")),
    ]
    for name, cpath in ab123_cfgs:
        for sd in range(47, 52):
            jobs.append(_pg_job(run_root, log_dir, f"w8_i123_{name}_s{sd}", "W8_i123_ablation_10s", cpath, sd, 800, f"w8_ab123_ext/{name}_s{sd}", "ieee123", True))

    # W9: Severe 25% impedance ledger error + ultra-shallow 0.5h BESS & 85% derated transformer (32 runs)
    zn25 = os.path.join(V7_CFG_DIR, "ieee123_znoise25_g10.yaml")
    zn25_pg = os.path.join(V7_CFG_DIR, "ieee123_znoise25_plain_gat.yaml")
    for sd in range(42, 47):
        jobs.append(_pg_job(run_root, log_dir, f"w9_zn25_pg_s{sd}", "W9_i123_znoise25_and_bess05h", zn25, sd, 800, f"w9_znoise25/pg_s{sd}", "ieee123", True))
        jobs.append(_pg_job(run_root, log_dir, f"w9_zn25_plaingat_s{sd}", "W9_i123_znoise25_and_bess05h", zn25_pg, sd, 800, f"w9_znoise25/plain_gat_s{sd}", "ieee123", True))
        jobs.append(_baseline_job(run_root, log_dir, f"w9_zn25_matd3_s{sd}", "W9_i123_znoise25_and_bess05h", "matd3_lag", zn25, sd, 800, f"w9_znoise25/matd3_lag_s{sd}", "ieee123"))

    b05_123 = os.path.join(V7_CFG_DIR, "ieee123_bess05h_tr85_g10.yaml")
    b05_123_m = os.path.join(V7_CFG_DIR, "ieee123_bess05h_tr85_mean_critic.yaml")
    for sd in range(42, 47):
        jobs.append(_pg_job(run_root, log_dir, f"w9_b05_pg_s{sd}", "W9_i123_znoise25_and_bess05h", b05_123, sd, 800, f"w9_bess05h123/pg_s{sd}", "ieee123", True))
    for sd in (42, 43, 44, 45):
        jobs.append(_pg_job(run_root, log_dir, f"w9_b05_mean_s{sd}", "W9_i123_znoise25_and_bess05h", b05_123_m, sd, 800, f"w9_bess05h123/mean_critic_s{sd}", "ieee123", True))
        jobs.append(_baseline_job(run_root, log_dir, f"w9_b05_matd3_s{sd}", "W9_i123_znoise25_and_bess05h", "matd3_lag", b05_123, sd, 800, f"w9_bess05h123/matd3_lag_s{sd}", "ieee123"))
        jobs.append(_baseline_job(run_root, log_dir, f"w9_b05_sl_s{sd}", "W9_i123_znoise25_and_bess05h", "safety_layer", b05_123, sd, 400, f"w9_bess05h123/safety_layer_s{sd}", "ieee123"))

    # W10: Cyber 50% blackout & 100% zero-comm on IEEE 123-bus (26 runs)
    c50_123 = os.path.join(V7_CFG_DIR, "ieee123_cyber_drop50_g10.yaml")
    c50_123_m = os.path.join(V7_CFG_DIR, "ieee123_cyber_drop50_mean_critic.yaml")
    for sd in range(42, 47):
        jobs.append(_pg_job(run_root, log_dir, f"w10_d50_pg_s{sd}", "W10_i123_cyber_blackout", c50_123, sd, 800, f"w10_cyber50_123/pg_s{sd}", "ieee123", True))
    for sd in (42, 43, 44, 45):
        jobs.append(_baseline_job(run_root, log_dir, f"w10_d50_matd3_s{sd}", "W10_i123_cyber_blackout", "matd3_lag", c50_123, sd, 800, f"w10_cyber50_123/matd3_lag_s{sd}", "ieee123"))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"w10_d50_mean_s{sd}", "W10_i123_cyber_blackout", c50_123_m, sd, 800, f"w10_cyber50_123/mean_critic_s{sd}", "ieee123", True))
        jobs.append(_baseline_job(run_root, log_dir, f"w10_d50_mappo_s{sd}", "W10_i123_cyber_blackout", "mappo_lag", c50_123, sd, 400, f"w10_cyber50_123/mappo_lag_s{sd}", "ieee123"))

    c100_123 = os.path.join(V7_CFG_DIR, "ieee123_cyber_drop100_g10.yaml")
    c100_123_m = os.path.join(V7_CFG_DIR, "ieee123_cyber_drop100_mean_critic.yaml")
    for sd in range(42, 47):
        jobs.append(_pg_job(run_root, log_dir, f"w10_d100_pg_s{sd}", "W10_i123_cyber_blackout", c100_123, sd, 800, f"w10_cyber100_123/pg_s{sd}", "ieee123", True))
    for sd in (42, 43, 44):
        jobs.append(_pg_job(run_root, log_dir, f"w10_d100_mean_s{sd}", "W10_i123_cyber_blackout", c100_123_m, sd, 800, f"w10_cyber100_123/mean_critic_s{sd}", "ieee123", True))
        jobs.append(_baseline_job(run_root, log_dir, f"w10_d100_matd3_s{sd}", "W10_i123_cyber_blackout", "matd3_lag", c100_123, sd, 800, f"w10_cyber100_123/matd3_lag_s{sd}", "ieee123"))

    # W11: IEEE 123-bus mechanism (M, K_M) + 15-seed flagship + dgppo_5x 10s + multitopo s47..51 (35 runs)
    for mn in ("ieee123_quant16", "ieee123_quant32", "ieee123_quant128", "ieee123_km1", "ieee123_km5"):
        cp = os.path.join(V7_CFG_DIR, f"{mn}.yaml")
        for sd in (42, 43, 44, 45):
            jobs.append(_pg_job(run_root, log_dir, f"w11_{mn}_s{sd}", "W11_i123_mechanism_and_flagship", cp, sd, 600, f"w11_mech123/{mn}_s{sd}", "ieee123", True))
    for sd in range(52, 57):
        jobs.append(_pg_job(run_root, log_dir, f"w11_i123_g10_s{sd}", "W11_i123_mechanism_and_flagship", cfg123_g10, sd, 800, f"w11_flagship15s/ieee123_g10_s{sd}", "ieee123", True))
    for sd in range(47, 52):
        jobs.append(_baseline_job(run_root, log_dir, f"w11_i123_dgppo5x_s{sd}", "W11_i123_mechanism_and_flagship", "dgppo_5x", cfg123_g10, sd, 400, f"w11_dgppo5x_ext/dgppo_5x_s{sd}", "ieee123"))
    c123_mt = os.path.join(V6_CFG_DIR, "ieee123_multitopo_g10.yaml")
    for sd in range(47, 52):
        jobs.append(_pg_job(run_root, log_dir, f"w11_i123_mt_pg_s{sd}", "W11_i123_mechanism_and_flagship", c123_mt, sd, 800, f"w11_multitopo_ext/pg_s{sd}", "ieee123", True))

    return jobs


def _build_wxg_v7_queue(run_root: str, log_dir: str) -> List[Dict[str, Any]]:
    """Wave 4 on wxg: 28 offloaded U5b mechanism runs + 25 deferred Y4 10-seed ablations = 53 runs."""
    jobs: List[Dict[str, Any]] = []
    # Z1: Offload U5b IEEE 33-bus quantile granularity M & E-M steps K_M from wuxi (28 runs)
    for name in ("ieee33_quant8", "ieee33_quant16", "ieee33_quant32", "ieee33_quant128", "ieee33_km1", "ieee33_km2", "ieee33_km5"):
        cp = os.path.join(V6_CFG_DIR, f"{name}.yaml")
        for sd in (42, 43, 44, 45):
            jobs.append(
                _pg_job(run_root, log_dir, f"z1_u5b_{name}_s{sd}", "Z1_offload_u5b_mech33", cp, sd, 500, f"z1_mech33/{name}_s{sd}", "ieee33", False)
            )
    # Z2: Finish deferred Y4 10-seed s47..s51 IEEE 33-bus ablations (writing into campaign_v6_wxg/y4_ab33_ext)
    v6_wxg_root = os.path.join(OUT_ROOT, "campaign_v6_wxg")
    ab33_cfgs = [
        ("ab_mean_critic", os.path.join(V5_CFG_DIR, "ieee33_ab_mean_critic.yaml")),
        ("ab_no_trunc", os.path.join(V4_CFG_DIR, "ieee33_ab_no_trunc.yaml")),
        ("ab_single_step_bp", os.path.join(V4_CFG_DIR, "ieee33_ab_single_step_bp.yaml")),
        ("ab_plain_gat", os.path.join(V4_CFG_DIR, "ieee33_ab_plain_gat.yaml")),
        ("ab_no_shield_res", os.path.join(V4_CFG_DIR, "ieee33_ab_no_shield_res.yaml")),
    ]
    for name, cpath in ab33_cfgs:
        for sd in range(47, 52):
            jobs.append(
                _pg_job(v6_wxg_root, log_dir, f"z2_i33_{name}_s{sd}", "Z2_finish_y4_ab33_10s", cpath, sd, 600, f"y4_ab33_ext/{name}_s{sd}", "ieee33", False)
            )
    return jobs


def _prewarm_compile(cfg_path: str, label: str, gpu_id: str = "0") -> None:
    _log(f"Pre-warming Triton/Inductor cache for {label} ({cfg_path}) on GPU {gpu_id}...")
    code = r"""
import sys, yaml, torch
from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv
from pg_dvmarl_grid.algos.pg_dvmarl import PGDVMARLAgent
from pg_dvmarl_grid.algos.replay_buffer import GraphReplayBuffer
with open(sys.argv[1], "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
cfg["use_compile"] = True
env = ActiveDistributionNetworkEnv(cfg)
ag = PGDVMARLAgent(env.n_act, env.n_u, env.act_idx, env.mon_idx, cfg, device="cuda:0")
buf = GraphReplayBuffer(300, env.n_act, env.n_u, env.n_mon, topo_caches=env.topo_caches, device="cuda:0")
obs = env.reset(seed=1)
for _ in range(260):
    a = ag.select_action(obs)
    no, r, h, te, tr, _ = env.step(a)
    buf.add(obs, a, r, h, no, te)
    obs = env.reset(seed=2) if (te or tr) else no
for _ in range(4):
    ag.update(buf.sample(int(cfg.get("batch_size", 256))))
torch.cuda.synchronize()
print("[Prewarm OK]", sys.argv[1])
"""
    env = dict(BASE_ENV)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    subprocess.run([ENV_PY, "-u", "-c", code, cfg_path], env=env, check=True)


def _max_slots(profile: str, gpu_id: int, tier: str, free_mib: int, elapsed_s: float = 99999.0) -> int:
    if profile == "wansen":
        if tier == "ieee123":
            cap = {0: 2, 1: 2, 2: 3, 3: 3}.get(gpu_id, 2)
            return cap if free_mib >= 6500 else max(1, cap - 1)
        cap = {0: 3, 1: 3, 2: 5, 3: 5}.get(gpu_id, 3)
        if free_mib < 6000:
            return max(1, cap - 2)
        return cap
    if profile == "wansen_v6":
        # Strictly coexist with co-located jobs: never touch busy GPUs with < 18 GiB free
        if free_mib < 18000:
            return 0
        if free_mib >= 38000:
            return 4
        if free_mib >= 26000:
            return 2
        return 1
    if profile == "wansen_v7":
        # Strictly avoid GPUs 0 & 1 occupied by other users (< 18 GiB free)
        if free_mib < 18000:
            return 0
        if free_mib >= 40000:
            return 5
        if free_mib >= 32000:
            return 4
        if free_mib >= 24000:
            return 2
        return 1
    if profile == "wxg_v6":
        # Keep GPU 0 at 2 extra jobs for first 25 min while pg_dvmarl_wxg drains its last 2 jobs
        if gpu_id == 0 and elapsed_s < 1500.0:
            return 2 if free_mib >= 3200 else 1
        return 4 if free_mib >= 3200 else (2 if free_mib >= 2400 else 1)
    if profile == "wxg_v7":
        # GPU 1 is 100% idle; keep GPUs 0 & 2 at 2 new jobs while pg_dvmarl_wxg_v6 drains its last 3 jobs
        if gpu_id in (0, 2) and elapsed_s < 2400.0:
            return 2 if free_mib >= 3200 else 1
        return 4 if free_mib >= 3200 else (2 if free_mib >= 2400 else 1)
    # wxg: 3x Tesla P100-16GB @ 125W
    return 4 if free_mib >= 3200 else (2 if free_mib >= 2400 else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Coordinated tri-server scheduler (wansen / wansen_v6 / wansen_v7 / wxg / wxg_v6 / wxg_v7)")
    parser.add_argument("--profile", type=str, required=True, choices=["wansen", "wansen_v6", "wansen_v7", "wxg", "wxg_v6", "wxg_v7"])
    parser.add_argument("--max-new-launch-hours", type=float, default=0.0)
    args = parser.parse_args()

    profile = args.profile
    root_map = {
        "wansen_v6": "campaign_v6_wansen",
        "wansen_v7": "campaign_v7_wansen",
        "wxg_v6": "campaign_v6_wxg",
        "wxg_v7": "campaign_v7_wxg",
    }
    run_root_name = root_map.get(profile, f"campaign_v5_{profile}")
    run_root = os.path.join(OUT_ROOT, run_root_name)
    log_dir = os.path.join(run_root, "logs")
    status_path = os.path.join(run_root, "scheduler_status.json")
    extra_jobs_path = os.path.join(run_root, "extra_jobs.json")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(INDUCTOR_CACHE, exist_ok=True)

    vram_margin = 16000 if profile in ("wansen_v6", "wansen_v7") else (4000 if profile == "wansen" else 2000)
    max_launch_h = (
        args.max_new_launch_hours
        if args.max_new_launch_hours > 0
        else (18.0 if profile == "wxg_v7" else (16.5 if profile == "wxg_v6" else (14.5 if profile == "wxg" else 999.0)))
    )
    cooldown_s = 15.0 if profile == "wansen_v7" else (20.0 if profile.startswith("wansen") else (10.0 if profile in ("wxg_v6", "wxg_v7") else 15.0))

    if profile == "wansen":
        _prewarm_compile(os.path.join(V4_CFG_DIR, "ieee33_g10.yaml"), "ieee33_g10")
        _prewarm_compile(os.path.join(V5_CFG_DIR, "ieee33_ab_mean_critic.yaml"), "ieee33_ab_mean_critic")
        _prewarm_compile(os.path.join(V4_CFG_DIR, "ieee123_g10.yaml"), "ieee123_g10")
        _prewarm_compile(os.path.join(V5_CFG_DIR, "ieee123_ab_mean_critic.yaml"), "ieee123_ab_mean_critic")
        all_jobs = _build_wansen_queue(run_root, log_dir)
    elif profile == "wansen_v6":
        all_jobs = _build_wansen_v6_queue(run_root, log_dir)
    elif profile == "wansen_v7":
        all_jobs = _build_wansen_v7_queue(run_root, log_dir)
    elif profile == "wxg_v6":
        all_jobs = _build_wxg_v6_queue(run_root, log_dir)
    elif profile == "wxg_v7":
        all_jobs = _build_wxg_v7_queue(run_root, log_dir)
    else:
        all_jobs = _build_wxg_queue(run_root, log_dir)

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

    running: Dict[str, Tuple[Dict[str, Any], subprocess.Popen, int, float, Any]] = {}
    last_launch_ts: Dict[int, float] = {}
    retry_after: Dict[str, float] = {}
    t_start = time.time()
    soft_stopped = False

    _log(
        f"Scheduler [{profile}] started: total={len(all_jobs)}, pending={len(pending)}, "
        f"skipped_done={len(skipped_done)}, max_new_launch_h={max_launch_h}"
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
            "profile": profile,
            "updated_at": _ts(),
            "elapsed_h": round((time.time() - t_start) / 3600.0, 3),
            "free_disk_gib": round(_free_disk_gib(run_root), 2),
            "soft_stopped": soft_stopped,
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
                else:
                    if j["attempts"] < 2 and not soft_stopped:
                        retry_after[jid] = now + 30.0
                        pending.insert(0, j)
                        _log(f"RETRY  [{j['phase']}] {jid} rc={rc} on GPU {gid} ({dur_m:.1f}m)")
                    else:
                        failed_ids.append(jid)
                        _log(f"FAILED [{j['phase']}] {jid} rc={rc} on GPU {gid} ({dur_m:.1f}m)")
        for jid in fin:
            running.pop(jid, None)

        # 2. Hot-append extra jobs
        if os.path.exists(extra_jobs_path):
            try:
                with open(extra_jobs_path, "r", encoding="utf-8") as f:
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
                os.replace(extra_jobs_path, extra_jobs_path + f".loaded_{int(now)}")
                if added:
                    _log(f"Hot-appended {added} extra jobs")
            except Exception as exc:
                _log(f"WARN: failed loading {extra_jobs_path}: {exc}")

        # 3. Soft time cap (keeps wxg synchronized with peer servers)
        if not soft_stopped and elapsed_h >= max_launch_h and pending:
            # Allow X4_eval to run even past soft cap if no training jobs left
            remaining_non_eval = [j for j in pending if j["kind"] != "eval"]
            if remaining_non_eval:
                soft_stopped = True
                _log(f"SOFT CAP reached ({elapsed_h:.2f}h >= {max_launch_h:.2f}h): draining {len(running)} active jobs, deferring {len(pending)} pending")

        # 4. Dispatch new jobs respecting VRAM, slots, and disk safety
        free_map = _gpu_free_mib()
        disk_free = _free_disk_gib(run_root)
        if not soft_stopped and disk_free >= 2.0:
            for gid in sorted(free_map.keys()):
                if not pending:
                    break
                if (now - last_launch_ts.get(gid, 0.0)) < cooldown_s:
                    continue
                free_m = free_map[gid]
                active_g = sum(1 for info in running.values() if info[2] == gid)
                active_123 = sum(1 for info in running.values() if info[2] == gid and info[0]["tier"] == "ieee123")

                chosen_idx: Optional[int] = None
                for idx, cand in enumerate(pending):
                    if retry_after.get(cand["id"], 0.0) > now:
                        continue
                    if free_m < cand["est_vram_mib"] + vram_margin:
                        continue
                    slots = _max_slots(profile, gid, cand["tier"], free_m, elapsed_s=(now - t_start))
                    if cand["tier"] == "ieee123":
                        if active_123 >= slots or active_g >= slots + 1:
                            continue
                    else:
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
                        f"(attempt {j['attempts']}, gpu_free={free_m}MiB, disk_free={disk_free:.1f}GiB, active_on_gpu={active_g+1})"
                    )
        elif disk_free < 2.0 and pending:
            _log(f"WARN: low disk ({disk_free:.2f} GiB free); pausing new dispatches")

        _write_status(free_map)
        if (pending and not soft_stopped) or running:
            time.sleep(15.0)

    _write_status(_gpu_free_mib())
    _log(f"=== SCHEDULER [{profile}] COMPLETE === done={len(done_ids)}, deferred={len(pending)}, failed={len(failed_ids)}")


if __name__ == "__main__":
    main()
