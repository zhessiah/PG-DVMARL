"""Unified Multi-Seed Training Script for Learning Baselines:
  - `dgppo`:        Original DGPPO (ICLR 2025, 1x equal step budget)
  - `dgppo_5x`:     Original DGPPO (ICLR 2025, 5x step budget)
  - `mappo_lag`:    MAPPO-Lagrangian
  - `matd3_lag`:    Off-Policy MATD3-Lagrangian (matched replay buffer & graph critics)
  - `safety_layer`: Economic TD3 + Single-Step Exact Global Z_red SOCP Safety Layer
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

from pg_dvmarl_grid.algos.replay_buffer import GraphReplayBuffer
from pg_dvmarl_grid.baselines.dgppo_baseline import DGPPOAgent
from pg_dvmarl_grid.baselines.mappo_lagrangian import MAPPOLagrangianAgent
from pg_dvmarl_grid.baselines.matd3_lagrangian import MATD3LagrangianAgent
from pg_dvmarl_grid.baselines.safety_layer_marl import (
    SingleStepGlobalZRedShield,
    SingleStepSafetyLayerAgent,
)
from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv


def _maybe_resume_baseline(
    algo: str,
    out_dir: str,
    target_episodes: int,
    agent: Any,
    device: torch.device,
) -> tuple[int, int, int, list[Dict[str, Any]], tuple[float, float], bool]:
    """Resume baseline agent state & history from checkpoint_latest.pt if present."""
    latest_ckpt = os.path.join(out_dir, "checkpoint_latest.pt")
    mh_path = os.path.join(out_dir, "metrics_history.json")
    if not (os.path.exists(latest_ckpt) and os.path.exists(mh_path)):
        return 1, 0, 0, [], (float("inf"), float("inf")), False
    with open(mh_path, "r", encoding="utf-8") as f:
        loaded_hist = json.load(f)
    if not isinstance(loaded_hist, list) or len(loaded_hist) == 0:
        return 1, 0, 0, [], (float("inf"), float("inf")), False
    start_ep = int(loaded_hist[-1].get("episode", 0)) + 1
    total_steps = int(loaded_hist[-1].get("total_steps", 0))
    cum_viols = int(loaded_hist[-1].get("cum_train_violations", 0))
    best_sc = (float("inf"), float("inf"))
    for r in loaded_hist:
        if "ep_viol_steps" in r and "ep_cost_usd" in r:
            sc = (float(r["ep_viol_steps"]), float(r["ep_cost_usd"]))
            if sc < best_sc:
                best_sc = sc
    if start_ep <= target_episodes:
        agent.load_state_dict(torch.load(latest_ckpt, map_location=device, weights_only=False))
        print(
            f"[RESUME] algo={algo} start_ep={start_ep}/{target_episodes} "
            f"(loaded checkpoint_latest.pt, best_ep_score={best_sc})",
            flush=True,
        )
    else:
        print(f"[RESUME] algo={algo} already complete ({start_ep - 1}/{target_episodes})", flush=True)
    return start_ep, total_steps, cum_viols, loaded_hist, best_sc, True


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MARL baselines on 3-phase ADN")
    parser.add_argument(
        "--algo",
        type=str,
        required=True,
        choices=["dgppo", "dgppo_5x", "mappo_lag", "matd3_lag", "safety_layer"],
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warmup-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=-1)
    parser.add_argument("--buffer-capacity", type=int, default=-1)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint_latest.pt if present")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    # Baselines operate without PG-DVMARL's local 2D shield (Safety Layer uses its own global Z_red SOCP)
    cfg["enable_shield"] = False
    if args.warmup_steps > 0:
        cfg["warmup_steps"] = args.warmup_steps
    if args.batch_size > 0:
        cfg["batch_size"] = args.batch_size
    if args.buffer_capacity > 0:
        cfg["buffer_capacity"] = args.buffer_capacity

    episodes = int(args.episodes) * (5 if args.algo == "dgppo_5x" else 1)
    seed = int(args.seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    grid_name = cfg.get("grid_name", "ieee33_unbalanced")
    run_name = f"{args.algo}_{grid_name}_s{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "outputs", run_name
    )
    os.makedirs(out_dir, exist_ok=True)
    cfg_save = dict(cfg, algo=args.algo, total_episodes=episodes, seed=seed)
    with open(os.path.join(out_dir, "config_resolved.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_save, f, sort_keys=False)

    env = ActiveDistributionNetworkEnv(cfg)
    device = torch.device(args.device)
    train_topo_ids = [int(x) for x in cfg.get("train_topo_ids", [0])]
    store_dyn_adj = bool(float(cfg.get("comm_drop_prob", 0.0)) > 0.0)

    cum_train_violations = 0
    total_steps = 0
    history_log = []
    best_ep_score = (float("inf"), float("inf"))

    if args.algo in ("dgppo", "dgppo_5x"):
        agent = DGPPOAgent(
            n_act=env.n_act,
            cfg=cfg,
            total_train_episodes=episodes,
            device=device,
        )
        start_ep = 1
        if args.resume:
            start_ep, total_steps, cum_train_violations, history_log, best_ep_score, _ = _maybe_resume_baseline(
                args.algo, out_dir, episodes, agent, device
            )
            if start_ep > episodes:
                return
        for ep in range(start_ep, episodes + 1):
            ep_topo = train_topo_ids[(ep - 1) % len(train_topo_ids)] if len(train_topo_ids) > 1 else train_topo_ids[0]
            obs = env.reset(seed=seed * 10000 + ep, topo_id=ep_topo)
            traj = []
            ep_cost = 0.0
            ep_viols = 0
            t0 = time.perf_counter()

            for _ in range(env.horizon):
                act, logp_a, vl, vh = agent.sample_rollout_step(obs)
                next_obs, r_t, h_t, term, trunc, info = env.step(act)
                total_steps += 1
                ep_cost += info["step_cost_usd"]
                if info["v_violated"] or info["theta_hs_c"] > 110.0 or info["max_vuf"] > 0.02:
                    ep_viols += 1
                    cum_train_violations += 1

                # Per-agent coupled hazard: max(local h_i, substation transformer h_{0_tr})
                h_agent = np.maximum(h_t[: env.n_act], h_t[env.tr_u_idx])
                traj.append(
                    {
                        "obs_actor": obs["obs_actor"],
                        "local_adj": obs["local_adj"],
                        "state_critic": obs["state_critic"],
                        "z_edge": obs["z_edge"],
                        "node_mask": obs["node_mask"],
                        "action": act,
                        "logp_a": logp_a,
                        "reward": r_t,
                        "h_agent": h_agent,
                        "vl": vl,
                        "vh": vh,
                        "d_term": 1.0 if term else 0.0,
                    }
                )
                obs = next_obs
                if term or trunc:
                    break

            upd = agent.update_from_episode(traj, obs)
            row = {
                "episode": ep,
                "total_steps": total_steps,
                "ep_cost_usd": round(ep_cost, 2),
                "ep_viol_steps": ep_viols,
                "cum_train_violations": cum_train_violations,
                "ep_time_s": round(time.perf_counter() - t0, 2),
                **{k: round(v, 5) for k, v in upd.items()},
            }
            history_log.append(row)
            cur_score = (float(ep_viols), float(ep_cost))
            if cur_score < best_ep_score:
                best_ep_score = cur_score
                torch.save(agent.state_dict(), os.path.join(out_dir, "checkpoint_best.pt"))
            if ep == 1 or ep % 20 == 0 or ep == episodes:
                torch.save(agent.state_dict(), os.path.join(out_dir, "checkpoint_latest.pt"))
                with open(os.path.join(out_dir, "metrics_history.json"), "w", encoding="utf-8") as f:
                    json.dump(history_log, f, indent=2)
                print(json.dumps(row), flush=True)

    elif args.algo == "mappo_lag":
        agent_lag = MAPPOLagrangianAgent(n_act=env.n_act, cfg=cfg, device=device)
        start_ep = 1
        if args.resume:
            start_ep, total_steps, cum_train_violations, history_log, best_ep_score, _ = _maybe_resume_baseline(
                args.algo, out_dir, episodes, agent_lag, device
            )
            if start_ep > episodes:
                return
        for ep in range(start_ep, episodes + 1):
            ep_topo = train_topo_ids[(ep - 1) % len(train_topo_ids)] if len(train_topo_ids) > 1 else train_topo_ids[0]
            obs = env.reset(seed=seed * 10000 + ep, topo_id=ep_topo)
            traj = []
            ep_cost = 0.0
            ep_viols = 0
            t0 = time.perf_counter()

            for _ in range(env.horizon):
                act, logp, vr, vc = agent_lag.sample_rollout_step(obs)
                next_obs, r_t, h_t, term, trunc, info = env.step(act)
                total_steps += 1
                ep_cost += info["step_cost_usd"]
                if info["v_violated"] or info["theta_hs_c"] > 110.0 or info["max_vuf"] > 0.02:
                    ep_viols += 1
                    cum_train_violations += 1

                cost_t = float(max(0.0, np.max(h_t)))
                traj.append(
                    {
                        "obs_actor": obs["obs_actor"],
                        "local_adj": obs["local_adj"],
                        "actor_edge": obs["actor_edge"],
                        "state_critic": obs["state_critic"],
                        "z_edge": obs["z_edge"],
                        "node_mask": obs["node_mask"],
                        "action": act,
                        "logp": logp,
                        "reward": r_t,
                        "cost": cost_t,
                        "vr": vr,
                        "vc": vc,
                        "d_term": 1.0 if term else 0.0,
                    }
                )
                obs = next_obs
                if term or trunc:
                    break

            upd = agent_lag.update_from_episode(traj, obs)
            row = {
                "episode": ep,
                "total_steps": total_steps,
                "ep_cost_usd": round(ep_cost, 2),
                "ep_viol_steps": ep_viols,
                "cum_train_violations": cum_train_violations,
                "ep_time_s": round(time.perf_counter() - t0, 2),
                **{k: round(v, 5) for k, v in upd.items()},
            }
            history_log.append(row)
            cur_score = (float(ep_viols), float(ep_cost))
            if cur_score < best_ep_score:
                best_ep_score = cur_score
                torch.save(agent_lag.state_dict(), os.path.join(out_dir, "checkpoint_best.pt"))
            if ep == 1 or ep % 20 == 0 or ep == episodes:
                torch.save(agent_lag.state_dict(), os.path.join(out_dir, "checkpoint_latest.pt"))
                with open(os.path.join(out_dir, "metrics_history.json"), "w", encoding="utf-8") as f:
                    json.dump(history_log, f, indent=2)
                print(json.dumps(row), flush=True)

    elif args.algo == "matd3_lag":
        agent_mt = MATD3LagrangianAgent(
            n_act=env.n_act,
            n_u=env.n_u,
            act_idx=env.act_idx,
            cfg=cfg,
            device=device,
        )
        buffer = GraphReplayBuffer(
            capacity=int(cfg.get("buffer_capacity", 80000)),
            n_act=env.n_act,
            n_u=env.n_u,
            n_mon=env.n_mon,
            topo_caches=env.topo_caches,
            device=device,
            store_dynamic_adj=store_dyn_adj,
        )
        warmup = int(cfg.get("warmup_steps", 1024))
        bsz = int(cfg.get("batch_size", 256))
        update_freq = max(1, int(cfg.get("update_freq", 1)))
        noise_init = float(cfg.get("explore_noise_init", 0.15))
        noise_final = float(cfg.get("explore_noise_final", 0.03))

        start_ep = 1
        resumed = False
        if args.resume:
            start_ep, total_steps, cum_train_violations, history_log, best_ep_score, resumed = _maybe_resume_baseline(
                args.algo, out_dir, episodes, agent_mt, device
            )
            if start_ep > episodes:
                return
        eff_warmup = min(warmup, 512) if resumed else warmup

        for ep in range(start_ep, episodes + 1):
            frac = min(1.0, float(ep - 1) / float(max(1, episodes - 1)))
            exp_noise = noise_init + frac * (noise_final - noise_init)
            ep_topo = train_topo_ids[(ep - 1) % len(train_topo_ids)] if len(train_topo_ids) > 1 else train_topo_ids[0]
            obs = env.reset(seed=seed * 10000 + ep, topo_id=ep_topo)
            ep_cost = 0.0
            ep_viols = 0
            upd: Dict[str, float] = {}
            t0 = time.perf_counter()

            for _ in range(env.horizon):
                act = agent_mt.select_action(obs, explore_noise=exp_noise, rng=rng)
                next_obs, r_t, h_t, term, trunc, info = env.step(act)
                total_steps += 1
                ep_cost += info["step_cost_usd"]
                if info["v_violated"] or info["theta_hs_c"] > 110.0 or info["max_vuf"] > 0.02:
                    ep_viols += 1
                    cum_train_violations += 1

                buffer.add(obs, act, r_t, h_t, next_obs, term)
                obs = next_obs
                if len(buffer) >= max(eff_warmup, bsz) and (total_steps % update_freq == 0):
                    upd.update(agent_mt.update(buffer.sample(bsz, rng=rng)))
                if term or trunc:
                    break

            row = {
                "episode": ep,
                "total_steps": total_steps,
                "ep_cost_usd": round(ep_cost, 2),
                "ep_viol_steps": ep_viols,
                "cum_train_violations": cum_train_violations,
                "ep_time_s": round(time.perf_counter() - t0, 2),
                **{k: round(v, 5) for k, v in upd.items()},
            }
            history_log.append(row)
            cur_score = (float(ep_viols), float(ep_cost))
            if cur_score < best_ep_score:
                best_ep_score = cur_score
                torch.save(agent_mt.state_dict(), os.path.join(out_dir, "checkpoint_best.pt"))
            if ep == 400 and episodes > 400:
                torch.save(agent_mt.state_dict(), os.path.join(out_dir, "checkpoint_ep400.pt"))
            if ep == 1 or ep % 20 == 0 or ep == episodes:
                torch.save(agent_mt.state_dict(), os.path.join(out_dir, "checkpoint_latest.pt"))
                with open(os.path.join(out_dir, "metrics_history.json"), "w", encoding="utf-8") as f:
                    json.dump(history_log, f, indent=2)
                print(json.dumps(row), flush=True)

    elif args.algo == "safety_layer":
        agent_sl = SingleStepSafetyLayerAgent(
            n_act=env.n_act,
            n_u=env.n_u,
            act_idx=env.act_idx,
            cfg=cfg,
            device=device,
        )
        sl_shield = SingleStepGlobalZRedShield(env)
        buffer = GraphReplayBuffer(
            capacity=int(cfg.get("buffer_capacity", 200000)),
            n_act=env.n_act,
            n_u=env.n_u,
            n_mon=env.n_mon,
            topo_caches=env.topo_caches,
            device=device,
            store_dynamic_adj=store_dyn_adj,
        )
        warmup = int(cfg.get("warmup_steps", 512))
        bsz = int(cfg.get("batch_size", 128))

        start_ep = 1
        resumed = False
        if args.resume:
            start_ep, total_steps, cum_train_violations, history_log, best_ep_score, resumed = _maybe_resume_baseline(
                args.algo, out_dir, episodes, agent_sl, device
            )
            if start_ep > episodes:
                return
        eff_warmup = min(warmup, 512) if resumed else warmup

        for ep in range(start_ep, episodes + 1):
            ep_topo = train_topo_ids[(ep - 1) % len(train_topo_ids)] if len(train_topo_ids) > 1 else train_topo_ids[0]
            obs = env.reset(seed=seed * 10000 + ep, topo_id=ep_topo)
            ep_cost = 0.0
            ep_viols = 0
            upd: Dict[str, float] = {}
            t0 = time.perf_counter()

            for _ in range(env.horizon):
                a_raw = agent_sl.select_raw_action(obs, explore_noise=0.10, rng=rng)
                a_proj = sl_shield.project_single_step(env, a_raw)
                next_obs, r_t, h_t, term, trunc, info = env.step(a_proj)
                total_steps += 1
                ep_cost += info["step_cost_usd"]
                if info["v_violated"] or info["theta_hs_c"] > 110.0 or info["max_vuf"] > 0.02:
                    ep_viols += 1
                    cum_train_violations += 1

                buffer.add(obs, a_proj, r_t, h_t, next_obs, term)
                obs = next_obs
                if len(buffer) >= max(eff_warmup, bsz):
                    upd = agent_sl.update(buffer.sample(bsz, rng=rng))
                if term or trunc:
                    break

            row = {
                "episode": ep,
                "total_steps": total_steps,
                "ep_cost_usd": round(ep_cost, 2),
                "ep_viol_steps": ep_viols,
                "cum_train_violations": cum_train_violations,
                "ep_time_s": round(time.perf_counter() - t0, 2),
                **{k: round(v, 5) for k, v in upd.items()},
            }
            history_log.append(row)
            cur_score = (float(ep_viols), float(ep_cost))
            if cur_score < best_ep_score:
                best_ep_score = cur_score
                torch.save(agent_sl.state_dict(), os.path.join(out_dir, "checkpoint_best.pt"))
            if ep == 1 or ep % 20 == 0 or ep == episodes:
                torch.save(agent_sl.state_dict(), os.path.join(out_dir, "checkpoint_latest.pt"))
                with open(os.path.join(out_dir, "metrics_history.json"), "w", encoding="utf-8") as f:
                    json.dump(history_log, f, indent=2)
                print(json.dumps(row), flush=True)

    with open(os.path.join(out_dir, "metrics_history.json"), "w", encoding="utf-8") as f:
        json.dump(history_log, f, indent=2)


if __name__ == "__main__":
    main()
