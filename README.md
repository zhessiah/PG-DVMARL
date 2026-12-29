# PG-DVMARL (`pg_dvmarl_grid`)

**Physics-Guided Distributional Viability Multi-Agent Reinforcement Learning** for Three-Phase Unbalanced Active Distribution Networks (*Target Venue: IEEE Transactions on Smart Grid*).

See [`AGENTS.md`](AGENTS.md) for scientific discipline, locked hyperparameters, Git hygiene, and engineering guardrails.

## Repository Architecture

```text
pg_dvmarl_grid/
├── AGENTS.md                             # Project rules (IEEE TSG discipline, Git & physics guardrails)
├── .gitignore                            # Excludes outputs, checkpoints, logs, caches, generated .dss
├── configs/
│   ├── ieee33_unbalanced.yaml            # 3-phase unbalanced IEEE 33-bus base configuration
│   ├── ieee123.yaml                      # Multi-voltage (4.16/0.48 kV) IEEE 123-bus base configuration
│   ├── ablations/                        # Base ablation overrides
│   ├── sweep_v2/                         # Stage-2 hyperparameter sweep configs
│   ├── sweep_v3/                         # Golden-regime (delta_cap > delta_band) sweep configs
│   └── v4_marathon/                      # Validated optimal configs (ieee33_g10.yaml, ieee123_g10.yaml),
│                                         # ablations, sensitivity sweeps, and extreme stress configs
├── docs/
│   └── pg_dvmarl.md                      # Mathematical & implementation specification
├── envs/
│   ├── circuits/circuit_builder.py       # Deterministic 3-phase unbalanced OpenDSS `.dss` builders
│   ├── dss_wrapper.py                    # Single-compile opendssdirect.py wrapper + phase alignment
│   ├── kron_physics.py                   # Sparse-LU 3-phase Z_red, rotated sensitivities & DER graph
│   ├── profiles.py                       # 15-min PV / Load / EV / TOU / Cloud-transient profiles
│   ├── thermal_bess.py                   # IEEE Std C57.91 1-min substep transformer hot-spot & BESS
│   └── adn_marl_env.py                   # Unified MARL environment (shield residual & AC-OPF reward)
├── shields/
│   └── local_vvw_shield.py               # Exact 2D KKT-enumerated Volt-VAR-Watt shield
├── models/
│   ├── local_actor.py                    # 6-D neighbor packet K-hop Edge-Conditioned GAT Actor
│   └── impedance_gat.py                  # Dense [B, N_U, N_U] Impedance-Biased GAT Twin Critics
├── algos/
│   ├── replay_buffer.py                  # Graph replay buffer storing raw `a_pi` & GPU `topo_id` lookup
│   └── pg_dvmarl.py                      # Truncated HJI Quantile Huber backup + C^1 Smooth E-M projection
├── baselines/
│   ├── ac_opf_oracle.py                  # Centralized 96-step 3-phase AC-SCA-OPF Oracle & Distributed ADMM
│   ├── droop_1547.py                     # IEEE Std 1547-2018 Autonomous Volt-VAR-Watt Droop
│   ├── safety_layer_marl.py              # Myopic TD3 + Exact Global Z_red Single-Step SOCP Safety Layer
│   ├── mappo_lagrangian.py               # CTDE On-Policy MAPPO-Lagrangian
│   └── dgppo_baseline.py                 # DGPPO (ICLR 2025) baseline port (1x & 5x step budgets)
├── scripts/
│   ├── train.py                          # PG-DVMARL & ablation training + N-1 periodic evaluation
│   ├── train_baselines.py                # Unified training entry for DGPPO / MAPPO-Lag / Safety Layer
│   ├── eval_and_latex.py                 # 4-Scenario stress evaluator + Mann-Whitney U + LaTeX tables
│   ├── eval_ablations.py                 # Multi-seed ablation evaluator & LaTeX table exporter
│   ├── select_best_config.py             # Safety-first hyperparameter sweep ranking & config derivation
│   ├── check_campaign_progress.py        # Live multi-GPU scheduler & run-history progress dashboard
│   ├── run_v4_marathon_scheduler.py      # Dynamic VRAM-aware 3-GPU continuous experiment scheduler
│   └── run_*.sh                          # Stage campaign launcher scripts
└── tests/
    ├── test_pg_dvmarl_mandatory.py       # Mandatory physics & algorithm unit tests
    └── test_baselines_and_eval.py        # Baseline, ablation, topology, and evaluation tests
```

## Quick Start

Run commands from the parent directory of `pg_dvmarl_grid` (or set `PYTHONPATH=..` from inside the repo):

```bash
# 1. Run all unit & integration tests
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.. pytest -v -s pg_dvmarl_grid/tests/

# 2. Train PG-DVMARL with validated optimal hyperparameters (g10)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.. \
    python -m pg_dvmarl_grid.scripts.train \
    --config pg_dvmarl_grid/configs/v4_marathon/ieee33_g10.yaml \
    --episodes 1000 --seed 42 --eval-interval 20 --buffer-capacity 80000 --compile

# 3. Train Learning Baselines (dgppo, dgppo_5x, mappo_lag, safety_layer)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=.. \
    python -m pg_dvmarl_grid.scripts.train_baselines \
    --algo dgppo \
    --config pg_dvmarl_grid/configs/v4_marathon/ieee33_g10.yaml \
    --episodes 400 --seed 42 --buffer-capacity 80000

# 4. Run 4-Scenario Stress Evaluation + Mann-Whitney U Test + Export IEEE TSG LaTeX Tables
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.. \
    python -m pg_dvmarl_grid.scripts.eval_and_latex \
    --config pg_dvmarl_grid/configs/v4_marathon/ieee33_g10.yaml \
    --n-seeds 5 --base-seed 80000 \
    --pg-ckpts pg_dvmarl_grid/outputs/<run_s42>/checkpoint_best.pt ... \
    --output-dir pg_dvmarl_grid/outputs/eval_ieee33

# 5. Evaluate Multi-Seed Ablations & Export LaTeX Table
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.. \
    python -m pg_dvmarl_grid.scripts.eval_ablations \
    --config pg_dvmarl_grid/configs/v4_marathon/ieee33_g10.yaml \
    --n-seeds 5 --base-seed 80000 \
    --full-ckpts ... --no-trunc-ckpts ... --single-step-ckpts ... \
    --plain-gat-ckpts ... --no-shield-ckpts ... \
    --output-dir pg_dvmarl_grid/outputs/eval_ieee33/ablations

# 6. Launch Dynamic Multi-GPU Scheduler & Monitor Progress
# Optional env vars: PG_DVMARL_PY=/path/to/python PG_DVMARL_ROOT=/path/to/pg_dvmarl_grid
PYTHONPATH=.. python -u -m pg_dvmarl_grid.scripts.run_v4_marathon_scheduler
PYTHONPATH=.. python -m pg_dvmarl_grid.scripts.check_campaign_progress
```

## Validated Optimal Hyperparameters (`g10`)

Configured in `configs/v4_marathon/ieee33_g10.yaml` and `configs/v4_marathon/ieee123_g10.yaml`:
- Distributional viability & truncation: `gamma=0.98`, `delta_cap=0.18`, `delta_band=0.08`, `alpha_cvar=0.95`, `num_quantiles=64`, `kappa_huber=0.05`
- E-M projection & graph coupling: `k_m=3`, `alpha_a=0.08`, `w_act=3.0`, `k_hop=2`, `tau_z=0.05`
- Shield residual & optimization: `c_sh=0.30`, `c_inf=2.0`, `eps_sh=0.002`, `lr_critic=5e-4`, `lr_actor=3e-4`, `tau_polyak=8e-3`, `update_freq=1`, `policy_delay=2`, `batch_size=256`
