"""One-command live campaign progress dashboard for `pg_dvmarl_grid`."""

from __future__ import annotations

import glob
import json
import os
import subprocess
from typing import Any, Dict, List


def _sh(cmd: str) -> str:
    try:
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15)
        return res.stdout.strip()
    except Exception as exc:
        return f"<error: {exc}>"


def _scan_group(title: str, pattern: str) -> None:
    dirs = sorted(p for p in glob.glob(pattern) if os.path.isdir(p))
    if not dirs:
        return
    print(f"\n=== {title} ===")
    print(
        f"{'Run':<32} {'Ep':>4} {'BestVVR%':>9} {'MaxDV':>7} {'MaxHS':>7} "
        f"{'Cost$':>8} {'N1_VVR%':>8} {'loss_zh':>8} {'loss_act':>9} {'b_cvar':>8}"
    )
    for d in dirs:
        rname = os.path.basename(d)
        if rname == "logs":
            continue
        mh_p = os.path.join(d, "metrics_history.json")
        if not os.path.exists(mh_p):
            log_p = os.path.join(os.path.dirname(d), "logs", f"{rname}.log")
            ep_hint = "init"
            if os.path.exists(log_p):
                tail = _sh(f"tail -n 2 '{log_p}'")
                if '"episode":' in tail:
                    ep_hint = tail.splitlines()[-1][:60]
            print(f"{rname:<32} {ep_hint}")
            continue
        try:
            with open(mh_p, "r", encoding="utf-8") as f:
                mh: List[Dict[str, Any]] = json.load(f)
        except Exception:
            print(f"{rname:<32} <json busy>")
            continue
        if not mh:
            print(f"{rname:<32} empty")
            continue
        last = mh[-1]
        ep = int(last.get("episode", 0))
        eval_rows = [r for r in mh if "eval_daily_cost_usd" in r]
        if eval_rows:
            best = min(
                eval_rows,
                key=lambda r: (
                    round(float(r.get("eval_vvr", 1.0)), 4),
                    int(float(r.get("eval_max_theta_hs_c", 999.0)) > 110.0),
                    float(r.get("eval_daily_cost_usd", 1e9)),
                ),
            )
            b_vvr = f"{float(best['eval_vvr'])*100:8.2f}%"
            b_dv = f"{float(best.get('eval_max_v_viol_pu', 0.0)):7.4f}"
            b_hs = f"{float(best.get('eval_max_theta_hs_c', 0.0)):6.1f}C"
            b_cost = f"{float(best['eval_daily_cost_usd']):8.1f}"
            b_n1 = f"{float(best.get('n1_eval_vvr', 0.0))*100:7.2f}%"
        else:
            b_vvr = f"{float(last.get('ep_viol_steps', 0))/96.0*100:8.2f}%"
            b_dv = "   --  "
            b_hs = "   --  "
            b_cost = f"{float(last.get('ep_cost_usd', 0.0)):8.1f}"
            b_n1 = "   --   "

        l_zh = f"{float(last['loss_zh']):8.4f}" if "loss_zh" in last else "    --  "
        l_act = f"{float(last['loss_actor']):9.4f}" if "loss_actor" in last else "     --  "
        b_cv = f"{float(last['b_cvar_max']):8.3f}" if "b_cvar_max" in last else "    --  "
        print(f"{rname:<32} {ep:>4d} {b_vvr} {b_dv} {b_hs} {b_cost} {b_n1} {l_zh} {l_act} {b_cv}")


def main() -> None:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root = os.path.join(repo_root, "outputs")
    print("=== GPU & Memory ===")
    print(_sh("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv"))
    print(_sh("free -h | head -n 2"))

    print("\n=== tmux & Active pg_dvmarl Processes ===")
    print(_sh("tmux ls 2>/dev/null || echo 'no tmux sessions'"))
    procs = _sh("ps -eo pid,pcpu,pmem,rss,etime,cmd | grep 'pg_dvmarl_grid.scripts' | grep -v grep")
    print(procs if procs else "(none running)")

    v4_status_p = os.path.join(root, "campaign_v4", "scheduler_status.json")
    if os.path.exists(v4_status_p):
        try:
            with open(v4_status_p, "r", encoding="utf-8") as f:
                st = json.load(f)
            print(
                f"\n=== Active v4 Marathon Scheduler ({st.get('updated_at')}, elapsed {st.get('elapsed_h')}h) ==="
            )
            print(
                f"Total: {st.get('total')} | Done: {st.get('done')} (skipped {st.get('skipped_done')}) "
                f"| Running: {st.get('running_count')} | Pending: {st.get('pending_count')} | Failed: {st.get('failed_count')}"
            )
            print(f"GPU Free MiB: {st.get('gpu_free_mib')} | Milestones: {st.get('milestones_triggered')}")
            for ph, c in st.get("by_phase", {}).items():
                print(
                    f"  {ph:<16} done={c['done']:>3d} run={c['running']:>2d} pend={c['pending']:>3d} fail={c['failed']:>2d}"
                )
            if st.get("running"):
                print("  Running workers:")
                for r in st["running"]:
                    ep_info = "?"
                    mh_p = os.path.join(r["out_dir"], "metrics_history.json")
                    if os.path.exists(mh_p):
                        try:
                            with open(mh_p, "r", encoding="utf-8") as mf:
                                mh = json.load(mf)
                            if mh:
                                ep_info = f"ep={mh[-1].get('episode')}"
                        except Exception:
                            ep_info = "busy"
                    print(
                        f"    GPU{r['gpu']} pid={r['pid']} {r['id']:<34} {r['elapsed_m']:>5.1f}m {ep_info}"
                    )
        except Exception as exc:
            print(f"\n[WARN] failed reading v4 status: {exc}")

    _scan_group("Stage 1 (Active v3): IEEE 33-Bus 18-Config Golden-Regime Sweep", f"{root}/sweep_v3_ieee33/*")
    _scan_group("Stage 2 (Active v3): IEEE 33-Bus Best-Config Multi-Seed, Ablations & DGPPO-5x", f"{root}/campaign_v3/ieee33/*")
    _scan_group("Stage 3 (Active v3): IEEE 123-Bus Main & Baselines", f"{root}/campaign_v3/ieee123/*")
    _scan_group("Stage 1 (Archived v2): IEEE 33-Bus 20-Config Sweep & Baselines", f"{root}/sweep_v2_ieee33/*")
    _scan_group("Stage 1 (Archived v1): IEEE 33-Bus 7-Config Sweep & DGPPO", f"{root}/sweep_ieee33/*")
    _scan_group("Stage 2 (Archived v2): IEEE 33-Bus Best-Config Multi-Seed & Ablations", f"{root}/campaign_main/ieee33/*")
    _scan_group("Stage 3 (Archived v2): IEEE 123-Bus Main & Baselines", f"{root}/campaign_main/ieee123/*")

    sel_v3_p = os.path.join(root, "sweep_v3_ieee33", "best_config_selection.json")
    if os.path.exists(sel_v3_p):
        with open(sel_v3_p, "r", encoding="utf-8") as f:
            s = json.load(f)
        print(f"\n[Stage 1 v3 Winner] {s.get('best_run')} -> {s.get('best_config_path')}")

    sel_p = os.path.join(root, "sweep_v2_ieee33", "best_config_selection.json")
    if os.path.exists(sel_p):
        with open(sel_p, "r", encoding="utf-8") as f:
            s = json.load(f)
        print(f"[Stage 1 v2 Winner] {s.get('best_run')} -> {s.get('best_config_path')}")

    master_v3_log = os.path.join(root, "campaign_v3_master.log")
    if os.path.exists(master_v3_log):
        print("\n=== v3 Master Log (last 10 lines) ===")
        print(_sh(f"tail -n 10 '{master_v3_log}'"))

    master_log = os.path.join(root, "campaign_master.log")
    if os.path.exists(master_log):
        print("\n=== Archived v2 Master Log (last 5 lines) ===")
        print(_sh(f"tail -n 5 '{master_log}'"))


if __name__ == "__main__":
    main()
