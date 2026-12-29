"""Non-Stop 3-GPU Dynamic-Queue Experiment Scheduler for IEEE TSG Campaign v4 (Marathon).

Features:
  - 154+ queued training jobs (~32-40 hours continuous across GPU 0, GPU 1, GPU 2 with zero idle gaps)
  - Live per-GPU free-VRAM polling via `nvidia-smi` (preserves >= 1,100 MiB safety margin for other users)
  - Dynamic GPU slot scaling (e.g., GPU 2 starts capped safely for ~2.5 GiB free and scales up automatically if freed)
  - Resume-safe: skips jobs already completed with `checkpoint_best.pt` and `episode >= target_episodes`
  - Auto-retry once on transient failure; records permanent failure without stalling the queue
  - Automatic Milestone Eval 1 (IEEE 33-bus full 5-seed + ablations) & Eval 2 (IEEE 123-bus full 5-seed + ablations)
  - Hot-append support via `outputs/campaign_v4/extra_jobs.json`
  - Live telemetry written to `outputs/campaign_v4/scheduler_status.json` every 15 seconds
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
CFG_DIR = os.path.join(PROJ_DIR, "configs", "v4_marathon")
V5_CFG_DIR = os.path.join(PROJ_DIR, "configs", "v5_tri_server")
OUT_ROOT = os.path.join(PROJ_DIR, "outputs")
V4_DIR = os.path.join(OUT_ROOT, "campaign_v4")
LOG_DIR = os.path.join(V4_DIR, "logs")
STATUS_PATH = os.path.join(V4_DIR, "scheduler_status.json")
EXTRA_JOBS_PATH = os.path.join(V4_DIR, "extra_jobs.json")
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

VRAM_SAFETY_MARGIN_MIB = 1800
PER_GPU_COOLDOWN_S = 12.0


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
        if not mh:
            return False
        return int(mh[-1].get("episode", 0)) >= int(target_eps)
    except Exception:
        return False


def _pg_job(
    job_id: str,
    phase: str,
    cfg_name: str,
    seed: int,
    episodes: int,
    out_subdir: str,
    tier: str = "ieee33",
    cfg_dir: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir = os.path.join(V4_DIR, out_subdir)
    cfg_path = os.path.join(cfg_dir or CFG_DIR, f"{cfg_name}.yaml")
    cmd = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.train",
        "--config", cfg_path,
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--eval-interval", "20",
        "--buffer-capacity", "80000",
        "--compile",
        "--output-dir", out_dir,
    ]
    return {
        "id": job_id,
        "phase": phase,
        "kind": "pg",
        "tier": tier,
        "est_vram_mib": 1150 if tier == "ieee123" else 750,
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
    cfg_name: str,
    seed: int,
    episodes: int,
    out_subdir: str,
    tier: str = "ieee33",
    cfg_dir: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir = os.path.join(V4_DIR, out_subdir)
    cfg_path = os.path.join(cfg_dir or CFG_DIR, f"{cfg_name}.yaml")
    target_eps = episodes * (5 if algo == "dgppo_5x" else 1)
    cmd = [
        ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.train_baselines",
        "--algo", algo,
        "--config", cfg_path,
        "--episodes", str(episodes),
        "--seed", str(seed),
        "--buffer-capacity", "80000",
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


def build_queue() -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []

    # Phase 1: Deep Convergence 1,000 eps Top-3 Pareto x 5 Seeds (IEEE 33-bus, 15 runs)
    for cfg in ("ieee33_g10", "ieee33_g09", "ieee33_g11"):
        for sd in (42, 43, 44, 45, 46):
            jobs.append(
                _pg_job(f"p1_{cfg}_1000ep_s{sd}", "P1_deep33", cfg, sd, 1000, f"p1_deep33/{cfg}_s{sd}", "ieee33")
            )

    # Phase 2: Full 5-Seed Ablations (600 eps) & Full 5-Seed Baselines (IEEE 33-bus, 36 runs)
    for ab in ("ab_no_trunc", "ab_single_step_bp", "ab_plain_gat", "ab_no_shield_res"):
        for sd in (42, 43, 44, 45, 46):
            jobs.append(
                _pg_job(
                    f"p2_ieee33_{ab}_s{sd}",
                    "P2_ab_base33",
                    f"ieee33_{ab}",
                    sd,
                    600,
                    f"p2_ablations33/{ab}_s{sd}",
                    "ieee33",
                )
            )
    for alg in ("dgppo", "dgppo_5x", "mappo_lag", "safety_layer"):
        for sd in (43, 44, 45, 46):
            jobs.append(
                _baseline_job(
                    f"p2_ieee33_base_{alg}_s{sd}",
                    "P2_ab_base33",
                    alg,
                    "ieee33_g10",
                    sd,
                    400,
                    f"p2_baselines33/{alg}_s{sd}",
                    "ieee33",
                )
            )

    # Phase 3: IEEE TSG Hyperparameter Sensitivity Curves (3 seeds s42..s44 x 400 eps, 39 runs)
    sens_names = [
        "sens_dc04", "sens_dc08", "sens_dc12", "sens_dc26", "sens_dc35",
        "sens_cvar80", "sens_cvar90", "sens_cvar99",
        "sens_km1", "sens_km2", "sens_km5",
        "sens_khop1", "sens_khop3",
    ]
    for sn in sens_names:
        for sd in (42, 43, 44):
            jobs.append(
                _pg_job(f"p3_{sn}_s{sd}", "P3_sens33", sn, sd, 400, f"p3_sensitivity33/{sn}_s{sd}", "ieee33")
            )

    # Phase 4: Extreme Stress & Noisy Impedance Robustness (IEEE 33-bus, 20 runs x 400 eps)
    for sd in (42, 43, 44, 45, 46):
        jobs.append(
            _pg_job(
                f"p4_stress125_pg_s{sd}",
                "P4_stress33",
                "ieee33_stress125",
                sd,
                400,
                f"p4_stress33/pg_s{sd}",
                "ieee33",
            )
        )
    for alg in ("safety_layer", "mappo_lag", "dgppo"):
        for sd in (42, 43, 44):
            jobs.append(
                _baseline_job(
                    f"p4_stress125_{alg}_s{sd}",
                    "P4_stress33",
                    alg,
                    "ieee33_stress125",
                    sd,
                    400,
                    f"p4_stress33/{alg}_s{sd}",
                    "ieee33",
                )
            )
    for sd in (42, 43, 44):
        jobs.append(
            _pg_job(
                f"p4_znoise15_pg_s{sd}",
                "P4_stress33",
                "ieee33_znoise15",
                sd,
                400,
                f"p4_znoise33/pg_s{sd}",
                "ieee33",
            )
        )
        jobs.append(
            _pg_job(
                f"p4_znoise15_plain_s{sd}",
                "P4_stress33",
                "ieee33_znoise15_plain_gat",
                sd,
                400,
                f"p4_znoise33/plain_gat_s{sd}",
                "ieee33",
            )
        )

    # Phase 5: IEEE 123-Bus Full 5-Seed Deep Convergence (800 eps) + Ablations (3s) + Baselines (34 runs)
    for cfg in ("ieee123_g10", "ieee123_g09"):
        for sd in (42, 43, 44, 45, 46):
            jobs.append(
                _pg_job(
                    f"p5_{cfg}_800ep_s{sd}",
                    "P5_full123",
                    cfg,
                    sd,
                    800,
                    f"p5_deep123/{cfg}_s{sd}",
                    "ieee123",
                )
            )
    for ab in ("ab_no_trunc", "ab_single_step_bp", "ab_plain_gat", "ab_no_shield_res"):
        for sd in (42, 43, 44):
            jobs.append(
                _pg_job(
                    f"p5_ieee123_{ab}_s{sd}",
                    "P5_full123",
                    f"ieee123_{ab}",
                    sd,
                    400,
                    f"p5_ablations123/{ab}_s{sd}",
                    "ieee123",
                )
            )
    for sd in (44, 45, 46):
        jobs.append(
            _baseline_job(f"p5_ieee123_dgppo_s{sd}", "P5_full123", "dgppo", "ieee123_g10", sd, 400, f"p5_baselines123/dgppo_s{sd}", "ieee123")
        )
        jobs.append(
            _baseline_job(f"p5_ieee123_mappo_lag_s{sd}", "P5_full123", "mappo_lag", "ieee123_g10", sd, 400, f"p5_baselines123/mappo_lag_s{sd}", "ieee123")
        )
    for sd in (43, 44, 45, 46):
        jobs.append(
            _baseline_job(f"p5_ieee123_safety_layer_s{sd}", "P5_full123", "safety_layer", "ieee123_g10", sd, 400, f"p5_baselines123/safety_layer_s{sd}", "ieee123")
        )
    for sd in (42, 43):
        jobs.append(
            _baseline_job(f"p5_ieee123_dgppo_5x_s{sd}", "P5_full123", "dgppo_5x", "ieee123_g10", sd, 400, f"p5_baselines123/dgppo_5x_s{sd}", "ieee123")
        )

    # Phase 6: 10-Seed Flagship Confidence (s47..s51, 1000 ep IEEE 33) + IEEE 123 High-Stress (s42..s46, 400 ep)
    for sd in (47, 48, 49, 50, 51):
        jobs.append(
            _pg_job(
                f"p6_ieee33_g10_1000ep_s{sd}",
                "P6_flagship10s",
                "ieee33_g10",
                sd,
                1000,
                f"p1_deep33/ieee33_g10_s{sd}",
                "ieee33",
            )
        )
    for sd in (42, 43, 44, 45, 46):
        jobs.append(
            _pg_job(
                f"p6_ieee123_stress120_s{sd}",
                "P6_flagship10s",
                "ieee123_stress120",
                sd,
                400,
                f"p6_stress123/pg_s{sd}",
                "ieee123",
            )
        )

    # Phase 7: Zero-Duplication TSG Extra Experiments (~59 runs -> keeps all 3 RTX 3090s saturated)
    # P7a: IEEE 123-Bus 1.20x Stress Baselines (12 runs x 400 ep)
    for alg in ("safety_layer", "mappo_lag", "dgppo", "matd3_lag"):
        for sd in (42, 43, 44):
            jobs.append(
                _baseline_job(
                    f"p7_i123_stress120_{alg}_s{sd}",
                    "P7_tsg_extras",
                    alg,
                    "ieee123_stress120",
                    sd,
                    400,
                    f"p7_stress123/{alg}_s{sd}",
                    "ieee123",
                )
            )
    # P7b: IEEE 123-Bus +/-15% Impedance Noise (6 runs x 400 ep)
    for sd in (42, 43, 44):
        jobs.append(
            _pg_job(
                f"p7_i123_znoise15_pg_s{sd}",
                "P7_tsg_extras",
                "ieee123_znoise15",
                sd,
                400,
                f"p7_znoise123/pg_s{sd}",
                "ieee123",
                cfg_dir=V5_CFG_DIR,
            )
        )
        jobs.append(
            _pg_job(
                f"p7_i123_znoise15_plain_s{sd}",
                "P7_tsg_extras",
                "ieee123_znoise15_plain_gat",
                sd,
                400,
                f"p7_znoise123/plain_gat_s{sd}",
                "ieee123",
                cfg_dir=V5_CFG_DIR,
            )
        )
    # P7c: IEEE 123-Bus Multi-Season PG-DVMARL (15 runs x 600 ep)
    for season in ("summer_overvoltage", "cloudy_volatile", "winter_duck_ev"):
        for sd in (42, 43, 44, 45, 46):
            jobs.append(
                _pg_job(
                    f"p7_i123_ms_{season}_pg_s{sd}",
                    "P7_tsg_extras",
                    f"ieee123_{season}",
                    sd,
                    600,
                    f"p7_multiseason123/{season}_pg_s{sd}",
                    "ieee123",
                    cfg_dir=V5_CFG_DIR,
                )
            )
    # P7d: IEEE 33-Bus Ultra-High 1.40x PV+EV Stress (9 runs x 400 ep)
    for sd in (42, 43, 44):
        jobs.append(
            _pg_job(
                f"p7_i33_stress140_pg_s{sd}",
                "P7_tsg_extras",
                "ieee33_stress140",
                sd,
                400,
                f"p7_stress140_33/pg_s{sd}",
                "ieee33",
                cfg_dir=V5_CFG_DIR,
            )
        )
        jobs.append(
            _baseline_job(
                f"p7_i33_stress140_sl_s{sd}",
                "P7_tsg_extras",
                "safety_layer",
                "ieee33_stress140",
                sd,
                400,
                f"p7_stress140_33/safety_layer_s{sd}",
                "ieee33",
                cfg_dir=V5_CFG_DIR,
            )
        )
        jobs.append(
            _baseline_job(
                f"p7_i33_stress140_matd3_s{sd}",
                "P7_tsg_extras",
                "matd3_lag",
                "ieee33_stress140",
                sd,
                400,
                f"p7_stress140_33/matd3_lag_s{sd}",
                "ieee33",
                cfg_dir=V5_CFG_DIR,
            )
        )
    # P7e: IEEE 33-Bus 2D Sensitivity Grid (delta_band & gamma, 12 runs x 400 ep)
    for sn in ("sens_db05", "sens_db12", "sens_gm95", "sens_gm99"):
        for sd in (42, 43, 44):
            jobs.append(
                _pg_job(
                    f"p7_{sn}_s{sd}",
                    "P7_tsg_extras",
                    sn,
                    sd,
                    400,
                    f"p7_sens2d_33/{sn}_s{sd}",
                    "ieee33",
                    cfg_dir=V5_CFG_DIR,
                )
            )
    # P7f: IEEE 33-Bus 15-Seed Flagship Extension (5 runs x 1,000 ep)
    for sd in (52, 53, 54, 55, 56):
        jobs.append(
            _pg_job(
                f"p7_i33_g10_1000ep_s{sd}",
                "P7_tsg_extras",
                "ieee33_g10",
                sd,
                1000,
                f"p1_deep33/ieee33_g10_s{sd}",
                "ieee33",
            )
        )

    return jobs


def _max_slots(gpu_id: int, tier: str, free_mib: int) -> int:
    if tier == "ieee123":
        if gpu_id in (0, 1):
            if free_mib >= 10000:
                return 4
            if free_mib >= 6000:
                return 3
            if free_mib >= 3000:
                return 2
            return 1
        # GPU 2
        if free_mib >= 9000:
            return 3
        if free_mib >= 4500:
            return 2
        return 1
    # ieee33
    if gpu_id in (0, 1):
        if free_mib >= 8000:
            return 5
        if free_mib >= 4000:
            return 4
        return 2
    if free_mib >= 8000:
        return 4
    if free_mib >= 4000:
        return 3
    return 2


def _prewarm(cfg_path: str, label: str) -> None:
    _log(f"Pre-warming Triton/Inductor cache for {label} ({cfg_path})...")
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
    env["CUDA_VISIBLE_DEVICES"] = "0"
    subprocess.run([ENV_PY, "-u", "-c", code, cfg_path], env=env, check=True)


def _existing_ckpt(path: str) -> List[str]:
    return [path] if os.path.exists(path) else []


def _make_milestone_eval_jobs(milestone_id: str) -> List[Dict[str, Any]]:
    if milestone_id == "eval_ieee33_full5seed":
        out_dir = os.path.join(V4_DIR, "eval_ieee33_full5seed")
        os.makedirs(out_dir, exist_ok=True)
        pg_ckpts = [os.path.join(V4_DIR, f"p1_deep33/ieee33_g10_s{s}/checkpoint_best.pt") for s in range(42, 47)]
        dg_ckpts = [os.path.join(OUT_ROOT, "sweep_ieee33/baseline_dgppo_s42/checkpoint_best.pt")] + [
            os.path.join(V4_DIR, f"p2_baselines33/dgppo_s{s}/checkpoint_best.pt") for s in range(43, 47)
        ]
        dg5_ckpt = os.path.join(OUT_ROOT, "campaign_v3/ieee33/baseline_dgppo_5x_s42/checkpoint_best.pt")
        mp_ckpts = [os.path.join(OUT_ROOT, "sweep_v2_ieee33/baseline_mappo_lag_s42/checkpoint_best.pt")] + [
            os.path.join(V4_DIR, f"p2_baselines33/mappo_lag_s{s}/checkpoint_best.pt") for s in range(43, 47)
        ]
        sl_ckpts = [os.path.join(OUT_ROOT, "sweep_v2_ieee33/baseline_safety_layer_s42/checkpoint_best.pt")] + [
            os.path.join(V4_DIR, f"p2_baselines33/safety_layer_s{s}/checkpoint_best.pt") for s in range(43, 47)
        ]
        cmd_main = (
            [ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_and_latex",
             "--config", os.path.join(CFG_DIR, "ieee33_g10.yaml"),
             "--n-seeds", "5", "--base-seed", "80000", "--output-dir", out_dir,
             "--pg-ckpts"] + [p for p in pg_ckpts if os.path.exists(p)]
            + ["--dgppo-ckpts"] + [p for p in dg_ckpts if os.path.exists(p)]
            + (["--dgppo5x-ckpt", dg5_ckpt] if os.path.exists(dg5_ckpt) else [])
            + ["--mappo-ckpts"] + [p for p in mp_ckpts if os.path.exists(p)]
            + ["--sl-ckpts"] + [p for p in sl_ckpts if os.path.exists(p)]
        )
        cmd_ab = (
            [ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_ablations",
             "--config", os.path.join(CFG_DIR, "ieee33_g10.yaml"),
             "--n-seeds", "5", "--base-seed", "80000", "--output-dir", os.path.join(out_dir, "ablations"),
             "--full-ckpts"] + [p for p in pg_ckpts if os.path.exists(p)]
            + ["--no-trunc-ckpts"] + [os.path.join(V4_DIR, f"p2_ablations33/ab_no_trunc_s{s}/checkpoint_best.pt") for s in range(42, 47)]
            + ["--single-step-ckpts"] + [os.path.join(V4_DIR, f"p2_ablations33/ab_single_step_bp_s{s}/checkpoint_best.pt") for s in range(42, 47)]
            + ["--plain-gat-ckpts"] + [os.path.join(V4_DIR, f"p2_ablations33/ab_plain_gat_s{s}/checkpoint_best.pt") for s in range(42, 47)]
            + ["--no-shield-ckpts"] + [os.path.join(V4_DIR, f"p2_ablations33/ab_no_shield_res_s{s}/checkpoint_best.pt") for s in range(42, 47)]
        )
        return [
            {
                "id": "milestone_eval33_main", "phase": "EVAL", "kind": "eval", "tier": "ieee33",
                "est_vram_mib": 700, "target_eps": 0, "out_dir": out_dir,
                "log_path": os.path.join(LOG_DIR, "milestone_eval33_main.log"), "cmd": cmd_main, "attempts": 0,
            },
            {
                "id": "milestone_eval33_ablations", "phase": "EVAL", "kind": "eval", "tier": "ieee33",
                "est_vram_mib": 700, "target_eps": 0, "out_dir": os.path.join(out_dir, "ablations"),
                "log_path": os.path.join(LOG_DIR, "milestone_eval33_ablations.log"), "cmd": cmd_ab, "attempts": 0,
            },
        ]

    if milestone_id == "eval_ieee123_full5seed":
        out_dir = os.path.join(V4_DIR, "eval_ieee123_full5seed")
        os.makedirs(out_dir, exist_ok=True)
        pg_ckpts = [os.path.join(V4_DIR, f"p5_deep123/ieee123_g10_s{s}/checkpoint_best.pt") for s in range(42, 47)]
        dg_ckpts = (
            _existing_ckpt(os.path.join(OUT_ROOT, "campaign_main/ieee123/baseline_dgppo_s42/checkpoint_best.pt"))
            + _existing_ckpt(os.path.join(OUT_ROOT, "campaign_v3/ieee123/baseline_dgppo_s43/checkpoint_best.pt"))
            + [os.path.join(V4_DIR, f"p5_baselines123/dgppo_s{s}/checkpoint_best.pt") for s in (44, 45, 46)]
        )
        mp_ckpts = (
            _existing_ckpt(os.path.join(OUT_ROOT, "campaign_main/ieee123/baseline_mappo_lag_s42/checkpoint_best.pt"))
            + _existing_ckpt(os.path.join(OUT_ROOT, "campaign_v3/ieee123/baseline_mappo_lag_s43/checkpoint_best.pt"))
            + [os.path.join(V4_DIR, f"p5_baselines123/mappo_lag_s{s}/checkpoint_best.pt") for s in (44, 45, 46)]
        )
        sl_ckpts = (
            _existing_ckpt(os.path.join(OUT_ROOT, "campaign_v3/ieee123/baseline_safety_layer_s42/checkpoint_best.pt"))
            + [os.path.join(V4_DIR, f"p5_baselines123/safety_layer_s{s}/checkpoint_best.pt") for s in (43, 44, 45, 46)]
        )
        dg5_ckpt = os.path.join(V4_DIR, "p5_baselines123/dgppo_5x_s42/checkpoint_best.pt")
        cmd_main = (
            [ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_and_latex",
             "--config", os.path.join(CFG_DIR, "ieee123_g10.yaml"),
             "--n-seeds", "5", "--base-seed", "80000", "--output-dir", out_dir,
             "--pg-ckpts"] + [p for p in pg_ckpts if os.path.exists(p)]
            + ["--dgppo-ckpts"] + [p for p in dg_ckpts if os.path.exists(p)]
            + (["--dgppo5x-ckpt", dg5_ckpt] if os.path.exists(dg5_ckpt) else [])
            + ["--mappo-ckpts"] + [p for p in mp_ckpts if os.path.exists(p)]
            + ["--sl-ckpts"] + [p for p in sl_ckpts if os.path.exists(p)]
        )
        cmd_ab = (
            [ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_ablations",
             "--config", os.path.join(CFG_DIR, "ieee123_g10.yaml"),
             "--n-seeds", "5", "--base-seed", "80000", "--output-dir", os.path.join(out_dir, "ablations"),
             "--full-ckpts"] + [p for p in pg_ckpts if os.path.exists(p)]
            + ["--no-trunc-ckpts"] + [os.path.join(V4_DIR, f"p5_ablations123/ab_no_trunc_s{s}/checkpoint_best.pt") for s in (42, 43, 44)]
            + ["--single-step-ckpts"] + [os.path.join(V4_DIR, f"p5_ablations123/ab_single_step_bp_s{s}/checkpoint_best.pt") for s in (42, 43, 44)]
            + ["--plain-gat-ckpts"] + [os.path.join(V4_DIR, f"p5_ablations123/ab_plain_gat_s{s}/checkpoint_best.pt") for s in (42, 43, 44)]
            + ["--no-shield-ckpts"] + [os.path.join(V4_DIR, f"p5_ablations123/ab_no_shield_res_s{s}/checkpoint_best.pt") for s in (42, 43, 44)]
        )
        return [
            {
                "id": "milestone_eval123_main", "phase": "EVAL", "kind": "eval", "tier": "ieee123",
                "est_vram_mib": 1000, "target_eps": 0, "out_dir": out_dir,
                "log_path": os.path.join(LOG_DIR, "milestone_eval123_main.log"), "cmd": cmd_main, "attempts": 0,
            },
            {
                "id": "milestone_eval123_ablations", "phase": "EVAL", "kind": "eval", "tier": "ieee123",
                "est_vram_mib": 1000, "target_eps": 0, "out_dir": os.path.join(out_dir, "ablations"),
                "log_path": os.path.join(LOG_DIR, "milestone_eval123_ablations.log"), "cmd": cmd_ab, "attempts": 0,
            },
        ]
    if milestone_id == "eval_ieee123_multiseason_7day":
        out_dir = os.path.join(V4_DIR, "eval_ieee123_multiseason_7day")
        os.makedirs(out_dir, exist_ok=True)
        pg_ckpts = [os.path.join(V4_DIR, f"p5_deep123/ieee123_g10_s{s}/checkpoint_best.pt") for s in range(42, 47)]
        dg_ckpts = (
            _existing_ckpt(os.path.join(OUT_ROOT, "campaign_main/ieee123/baseline_dgppo_s42/checkpoint_best.pt"))
            + _existing_ckpt(os.path.join(OUT_ROOT, "campaign_v3/ieee123/baseline_dgppo_s43/checkpoint_best.pt"))
            + [os.path.join(V4_DIR, f"p5_baselines123/dgppo_s{s}/checkpoint_best.pt") for s in (44, 45, 46)]
        )
        mp_ckpts = (
            _existing_ckpt(os.path.join(OUT_ROOT, "campaign_main/ieee123/baseline_mappo_lag_s42/checkpoint_best.pt"))
            + _existing_ckpt(os.path.join(OUT_ROOT, "campaign_v3/ieee123/baseline_mappo_lag_s43/checkpoint_best.pt"))
            + [os.path.join(V4_DIR, f"p5_baselines123/mappo_lag_s{s}/checkpoint_best.pt") for s in (44, 45, 46)]
        )
        sl_ckpts = (
            _existing_ckpt(os.path.join(OUT_ROOT, "campaign_v3/ieee123/baseline_safety_layer_s42/checkpoint_best.pt"))
            + [os.path.join(V4_DIR, f"p5_baselines123/safety_layer_s{s}/checkpoint_best.pt") for s in (43, 44, 45, 46)]
        )
        cmd_ms = (
            [ENV_PY, "-u", "-m", "pg_dvmarl_grid.scripts.eval_multiseason_and_7day",
             "--config", os.path.join(CFG_DIR, "ieee123_g10.yaml"),
             "--n-seeds", "5", "--base-seed", "80000", "--output-dir", out_dir,
             "--pg-ckpts"] + [p for p in pg_ckpts if os.path.exists(p)]
            + ["--dgppo-ckpts"] + [p for p in dg_ckpts if os.path.exists(p)]
            + ["--mappo-ckpts"] + [p for p in mp_ckpts if os.path.exists(p)]
            + ["--sl-ckpts"] + [p for p in sl_ckpts if os.path.exists(p)]
        )
        return [
            {
                "id": "milestone_eval123_ms7", "phase": "EVAL", "kind": "eval", "tier": "ieee123",
                "est_vram_mib": 900, "target_eps": 0, "out_dir": out_dir,
                "log_path": os.path.join(LOG_DIR, "milestone_eval123_ms7.log"), "cmd": cmd_ms, "attempts": 0,
            }
        ]
    return []


def main() -> None:
    os.makedirs(INDUCTOR_CACHE, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    _prewarm(os.path.join(CFG_DIR, "ieee33_g10.yaml"), "ieee33_unbalanced")
    _prewarm(os.path.join(CFG_DIR, "ieee123_g10.yaml"), "ieee123")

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

    p12_ids = {j["id"] for j in all_jobs if j["phase"] in ("P1_deep33", "P2_ab_base33")}
    p5_ids = {j["id"] for j in all_jobs if j["phase"] == "P5_full123"}
    triggered_milestones: Set[str] = set()
    # Preserve already-completed milestone evaluations (including the 6-variant ablation table)
    if os.path.exists(os.path.join(V4_DIR, "eval_ieee33_full5seed", "ablations", "ablation_summary.json")):
        triggered_milestones.add("eval_ieee33_full5seed")
    if os.path.exists(os.path.join(V4_DIR, "eval_ieee123_full5seed", "eval_summary.json")):
        triggered_milestones.add("eval_ieee123_full5seed")
    if os.path.exists(os.path.join(V4_DIR, "eval_ieee123_multiseason_7day", "multiseason_7day_summary.json")):
        triggered_milestones.add("eval_ieee123_multiseason_7day")

    # running: job_id -> (job_dict, Popen, gpu_id, start_ts, log_fh)
    running: Dict[str, Tuple[Dict[str, Any], subprocess.Popen, int, float, Any]] = {}
    last_launch_ts: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0}
    retry_after: Dict[str, float] = {}
    t_start = time.time()

    _log(
        f"Marathon v4 scheduler started: total={len(all_jobs)}, pending={len(pending)}, "
        f"skipped_done={len(skipped_done)}"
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
            "milestones_triggered": sorted(triggered_milestones),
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
                        _log(f"RETRY  [{j['phase']}] {jid} rc={rc} on GPU {gid} ({dur_m:.1f}m); queued retry")
                    else:
                        failed_ids.append(jid)
                        _log(f"FAILED [{j['phase']}] {jid} rc={rc} on GPU {gid} ({dur_m:.1f}m); skipping")
        for jid in finished_ids:
            running.pop(jid, None)

        # 2. Check automatic milestone eval triggers
        if "eval_ieee33_full5seed" not in triggered_milestones and p12_ids and p12_ids.issubset(done_ids | set(failed_ids)):
            triggered_milestones.add("eval_ieee33_full5seed")
            for mj in _make_milestone_eval_jobs("eval_ieee33_full5seed"):
                all_jobs.append(mj)
                known_ids.add(mj["id"])
                pending.insert(0, mj)
            _log("MILESTONE triggered: eval_ieee33_full5seed queued at front")

        if "eval_ieee123_full5seed" not in triggered_milestones and p5_ids and p5_ids.issubset(done_ids | set(failed_ids)):
            triggered_milestones.add("eval_ieee123_full5seed")
            for mj in _make_milestone_eval_jobs("eval_ieee123_full5seed"):
                all_jobs.append(mj)
                known_ids.add(mj["id"])
                pending.insert(0, mj)
            _log("MILESTONE triggered: eval_ieee123_full5seed queued at front")
            if "eval_ieee123_multiseason_7day" not in triggered_milestones:
                triggered_milestones.add("eval_ieee123_multiseason_7day")
                for mj in _make_milestone_eval_jobs("eval_ieee123_multiseason_7day"):
                    all_jobs.append(mj)
                    known_ids.add(mj["id"])
                    pending.insert(0, mj)
                _log("MILESTONE triggered: eval_ieee123_multiseason_7day queued at front")

        # 3. Hot-append extra jobs if user drops `extra_jobs.json`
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
                    _log(f"Hot-appended {added} extra jobs from {EXTRA_JOBS_PATH}")
            except Exception as exc:
                _log(f"WARN: failed loading {EXTRA_JOBS_PATH}: {exc}")

        # 4. Dispatch new jobs respecting live VRAM & per-GPU cooldown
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
                slots = _max_slots(gid, cand["tier"], free_m)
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
                    f"(attempt {j['attempts']}, gpu_free={free_m}MiB, active_on_gpu={active_g+1})"
                )

        _write_status(free_map)
        if pending or running:
            time.sleep(15.0)

    _write_status(_gpu_free_mib())
    _log(f"=== MARATHON v4 COMPLETE === done={len(done_ids)}, failed={len(failed_ids)}")
    if failed_ids:
        _log(f"Failed jobs: {failed_ids}")


if __name__ == "__main__":
    main()
