"""Multi-seed Training & Periodic Stress Evaluation Script for PG-DVMARL.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.. \
        python -m pg_dvmarl_grid.scripts.train \
        --config configs/v4_marathon/ieee33_g10.yaml \
        --episodes 1000 --seed 42 --compile
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict
import numpy as np
import torch
import yaml

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None  # type: ignore

from pg_dvmarl_grid.algos.pg_dvmarl import PGDVMARLAgent
from pg_dvmarl_grid.algos.replay_buffer import GraphReplayBuffer
from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv


def evaluate_policy(
    env: ActiveDistributionNetworkEnv,
    agent: PGDVMARLAgent,
    n_eval_episodes: int = 3,
    base_seed: int = 10000,
    topo_id: int = 0,
) -> Dict[str, float]:
    """Deterministic online decentralized evaluation (zero Critic, zero exploration noise)."""
    costs, vvr_list, max_v_viols, max_vufs, max_hs_list, shield_rates, infer_ms_list = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )

    for ep in range(n_eval_episodes):
        obs = env.reset(seed=base_seed + ep, topo_id=topo_id)
        ep_cost = 0.0
        ep_v_viol_steps = 0
        ep_max_v_viol = 0.0
        ep_max_vuf = 0.0
        ep_max_hs = 0.0
        ep_shield_rates = []

        for _ in range(env.horizon):
            t0 = time.perf_counter()
            act = agent.select_action(obs, explore_noise=0.0)
            # Per-DER decentralized online execution latency (parallel across DERs in real deployment)
            infer_ms_list.append(((time.perf_counter() - t0) * 1000.0) / float(max(1, env.n_act)))

            obs, _, _, term, trunc, info = env.step(act)
            ep_cost += info["step_cost_usd"]
            ep_v_viol_steps += int(info["v_violated"])
            ep_max_v_viol = max(ep_max_v_viol, info["max_v_viol_pu"])
            ep_max_vuf = max(ep_max_vuf, info["max_vuf"])
            ep_max_hs = max(ep_max_hs, info["theta_hs_c"])
            ep_shield_rates.append(info["shield_trigger_rate"])
            if term or trunc:
                break

        costs.append(ep_cost)
        vvr_list.append(ep_v_viol_steps / float(env.horizon))
        max_v_viols.append(ep_max_v_viol)
        max_vufs.append(ep_max_vuf)
        max_hs_list.append(ep_max_hs)
        shield_rates.append(float(np.mean(ep_shield_rates)))

    return {
        "eval_daily_cost_usd": float(np.mean(costs)),
        "eval_vvr": float(np.mean(vvr_list)),
        "eval_max_v_viol_pu": float(np.max(max_v_viols)),
        "eval_max_vuf": float(np.max(max_vufs)),
        "eval_max_theta_hs_c": float(np.max(max_hs_list)),
        "eval_shield_trigger_rate": float(np.mean(shield_rates)),
        "online_actor_infer_ms": float(np.mean(infer_ms_list)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PG-DVMARL on 3-phase unbalanced ADN")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # Optional CLI overrides for fast smoke testing or ablations
    parser.add_argument("--warmup-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=-1)
    parser.add_argument("--buffer-capacity", type=int, default=-1)
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile Triton kernel fusion")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint_latest.pt if present")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    if args.warmup_steps > 0:
        cfg["warmup_steps"] = args.warmup_steps
    if args.batch_size > 0:
        cfg["batch_size"] = args.batch_size
    if args.buffer_capacity > 0:
        cfg["buffer_capacity"] = args.buffer_capacity
    if args.compile:
        cfg["use_compile"] = True

    seed = int(args.seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    grid_name = cfg.get("grid_name", "ieee33_unbalanced")
    run_name = args.run_name or f"pg_dvmarl_{grid_name}_s{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "outputs", run_name
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb")) if SummaryWriter is not None else None

    env = ActiveDistributionNetworkEnv(cfg)
    device = torch.device(args.device)

    agent = PGDVMARLAgent(
        n_act=env.n_act,
        n_u=env.n_u,
        act_idx=env.act_idx,
        mon_idx=env.mon_idx,
        cfg=cfg,
        device=device,
    )

    train_topo_ids = [int(x) for x in cfg.get("train_topo_ids", [0])]
    store_dyn_adj = bool(float(cfg.get("comm_drop_prob", 0.0)) > 0.0)

    buffer = GraphReplayBuffer(
        capacity=int(cfg.get("buffer_capacity", 200000)),
        n_act=env.n_act,
        n_u=env.n_u,
        n_mon=env.n_mon,
        topo_caches=env.topo_caches,
        device=device,
        store_dynamic_adj=store_dyn_adj,
    )

    warmup_steps = int(cfg.get("warmup_steps", 1024))
    batch_size = int(cfg.get("batch_size", 256))
    update_freq = int(cfg.get("update_freq", 1))
    noise_init = float(cfg.get("explore_noise_init", 0.15))
    noise_final = float(cfg.get("explore_noise_final", 0.03))

    total_steps = 0
    cum_train_violations = 0
    history_log = []
    best_eval_score = (float("inf"), 1, float("inf"))
    start_ep = 1
    resumed = False

    if args.resume:
        latest_ckpt = os.path.join(out_dir, "checkpoint_latest.pt")
        mh_path = os.path.join(out_dir, "metrics_history.json")
        if os.path.exists(latest_ckpt) and os.path.exists(mh_path):
            with open(mh_path, "r", encoding="utf-8") as f:
                loaded_hist = json.load(f)
            if isinstance(loaded_hist, list) and len(loaded_hist) > 0:
                history_log = loaded_hist
                start_ep = int(history_log[-1].get("episode", 0)) + 1
                if start_ep > args.episodes:
                    print(f"[PG-DVMARL] Already completed ({start_ep - 1}/{args.episodes}): {out_dir}", flush=True)
                    if writer is not None:
                        writer.close()
                    return
                total_steps = int(history_log[-1].get("total_steps", 0))
                cum_train_violations = int(history_log[-1].get("cum_train_violations", 0))
                for r in history_log:
                    if "eval_vvr" in r and "eval_daily_cost_usd" in r:
                        sc = (
                            round(float(r["eval_vvr"]), 4),
                            int(float(r.get("eval_max_theta_hs_c", 0.0)) > 110.0),
                            float(r["eval_daily_cost_usd"]),
                        )
                        if sc < best_eval_score:
                            best_eval_score = sc
                agent.load_state_dict(torch.load(latest_ckpt, map_location=device, weights_only=False))
                resumed = True
                print(
                    f"[PG-DVMARL] Resuming from episode {start_ep}/{args.episodes} "
                    f"(loaded checkpoint_latest.pt, best_eval_score={best_eval_score})",
                    flush=True,
                )

    eff_warmup = min(warmup_steps, 512) if resumed else warmup_steps

    print(
        f"[PG-DVMARL] Grid={grid_name} | N_act={env.n_act}, N_U={env.n_u} | "
        f"Device={device} | Output={out_dir}",
        flush=True,
    )

    for ep in range(start_ep, args.episodes + 1):
        frac = min(1.0, float(ep - 1) / max(1.0, float(args.episodes)))
        eps_noise = noise_init + frac * (noise_final - noise_init)

        ep_topo = train_topo_ids[(ep - 1) % len(train_topo_ids)] if len(train_topo_ids) > 1 else train_topo_ids[0]
        obs = env.reset(seed=seed * 10000 + ep, topo_id=ep_topo)
        ep_reward = 0.0
        ep_cost = 0.0
        ep_v_viols = 0
        ep_shield_trig = []
        last_update_metrics: Dict[str, float] = {}

        t_ep0 = time.perf_counter()
        for _ in range(env.horizon):
            a_pi = agent.select_action(obs, explore_noise=eps_noise, rng=rng)
            next_obs, r_t, h_t, term, trunc, info = env.step(a_pi)

            # CRITICAL: Strictly store raw `a_pi` (never `a_safe`) and `term` (not `trunc`)!
            buffer.add(obs, a_pi, r_t, h_t, next_obs, term)
            obs = next_obs
            total_steps += 1

            ep_reward += r_t
            ep_cost += info["step_cost_usd"]
            if info["v_violated"] or info["theta_hs_c"] > 110.0 or info["max_vuf"] > 0.02:
                ep_v_viols += 1
                cum_train_violations += 1
            ep_shield_trig.append(info["shield_trigger_rate"])

            if len(buffer) >= max(eff_warmup, batch_size) and (total_steps % update_freq == 0):
                batch = buffer.sample(batch_size, rng=rng)
                last_update_metrics.update(agent.update(batch))

            if term or trunc:
                break

        ep_sec = time.perf_counter() - t_ep0
        row: Dict[str, Any] = {
            "episode": ep,
            "total_steps": total_steps,
            "ep_reward": round(ep_reward, 4),
            "ep_cost_usd": round(ep_cost, 2),
            "ep_viol_steps": ep_v_viols,
            "cum_train_violations": cum_train_violations,
            "shield_rate": round(float(np.mean(ep_shield_trig)), 4),
            "ep_time_s": round(ep_sec, 2),
            **{k: round(v, 5) for k, v in last_update_metrics.items()},
        }

        if writer is not None:
            writer.add_scalar("train/daily_cost_usd", ep_cost, ep)
            writer.add_scalar("train/ep_reward", ep_reward, ep)
            writer.add_scalar("train/cum_violations", cum_train_violations, ep)
            writer.add_scalar("train/shield_trigger_rate", float(np.mean(ep_shield_trig)), ep)
            for k, v in last_update_metrics.items():
                writer.add_scalar(f"loss/{k}", v, ep)

        if ep == 1 or ep % args.eval_interval == 0 or ep == args.episodes:
            prev_split = env.real_data_split
            if env.real_data_path and prev_split == "train":
                env.real_data_split = "test"
            try:
                eval_nom = evaluate_policy(env, agent, n_eval_episodes=3, base_seed=90000, topo_id=0)
                eval_n1 = (
                    evaluate_policy(env, agent, n_eval_episodes=1, base_seed=95000, topo_id=1)
                    if 1 in env.topo_caches
                    else eval_nom
                )
            finally:
                env.real_data_split = prev_split
            row.update(eval_nom)
            row["n1_eval_vvr"] = eval_n1["eval_vvr"]
            row["n1_eval_cost_usd"] = eval_n1["eval_daily_cost_usd"]
            if len(train_topo_ids) > 1 and 3 in env.topo_caches:
                eval_holdout3 = evaluate_policy(env, agent, n_eval_episodes=2, base_seed=97000, topo_id=3)
                row["holdout_topo3_vvr"] = eval_holdout3["eval_vvr"]
                row["holdout_topo3_cost_usd"] = eval_holdout3["eval_daily_cost_usd"]

            if writer is not None:
                for k, v in eval_nom.items():
                    writer.add_scalar(f"eval/{k}", v, ep)
                writer.add_scalar("eval_n1/vvr", eval_n1["eval_vvr"], ep)

            torch.save(agent.state_dict(), os.path.join(out_dir, "checkpoint_latest.pt"))
            cur_score = (
                round(eval_nom["eval_vvr"], 4),
                int(eval_nom["eval_max_theta_hs_c"] > 110.0),
                float(eval_nom["eval_daily_cost_usd"]),
            )
            if cur_score < best_eval_score:
                best_eval_score = cur_score
                torch.save(agent.state_dict(), os.path.join(out_dir, "checkpoint_best.pt"))

        history_log.append(row)
        if ep == 1 or ep % args.eval_interval == 0 or ep == args.episodes:
            with open(os.path.join(out_dir, "metrics_history.json"), "w", encoding="utf-8") as f:
                json.dump(history_log, f, indent=2)
        print(json.dumps(row), flush=True)

    with open(os.path.join(out_dir, "metrics_history.json"), "w", encoding="utf-8") as f:
        json.dump(history_log, f, indent=2)
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
