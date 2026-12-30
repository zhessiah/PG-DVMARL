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


def _prewarm_compile(cfg_path: str, label: str) -> None:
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


def _max_slots(profile: str, gpu_id: int, tier: str, free_mib: int) -> int:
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
    # wxg: 3x Tesla P100-16GB @ 125W
    return 4 if free_mib >= 3200 else (2 if free_mib >= 2400 else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Coordinated tri-server scheduler (wansen / wansen_v6 / wxg)")
    parser.add_argument("--profile", type=str, required=True, choices=["wansen", "wansen_v6", "wxg"])
    parser.add_argument("--max-new-launch-hours", type=float, default=0.0)
    args = parser.parse_args()

    profile = args.profile
    run_root_name = "campaign_v6_wansen" if profile == "wansen_v6" else f"campaign_v5_{profile}"
    run_root = os.path.join(OUT_ROOT, run_root_name)
    log_dir = os.path.join(run_root, "logs")
    status_path = os.path.join(run_root, "scheduler_status.json")
    extra_jobs_path = os.path.join(run_root, "extra_jobs.json")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(INDUCTOR_CACHE, exist_ok=True)

    vram_margin = 16000 if profile == "wansen_v6" else (4000 if profile == "wansen" else 2000)
    max_launch_h = args.max_new_launch_hours if args.max_new_launch_hours > 0 else (14.5 if profile == "wxg" else 999.0)
    cooldown_s = 20.0 if profile.startswith("wansen") else 15.0

    if profile == "wansen":
        _prewarm_compile(os.path.join(V4_CFG_DIR, "ieee33_g10.yaml"), "ieee33_g10")
        _prewarm_compile(os.path.join(V5_CFG_DIR, "ieee33_ab_mean_critic.yaml"), "ieee33_ab_mean_critic")
        _prewarm_compile(os.path.join(V4_CFG_DIR, "ieee123_g10.yaml"), "ieee123_g10")
        _prewarm_compile(os.path.join(V5_CFG_DIR, "ieee123_ab_mean_critic.yaml"), "ieee123_ab_mean_critic")
        all_jobs = _build_wansen_queue(run_root, log_dir)
    elif profile == "wansen_v6":
        all_jobs = _build_wansen_v6_queue(run_root, log_dir)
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
                    slots = _max_slots(profile, gid, cand["tier"], free_m)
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
