#!/usr/bin/env bash
# Persistent Multi-Stage IEEE TSG Experiment Campaign v2 (GPUs 0 & 1, torch.compile + TF32 + fused AdamW)
# Runs inside detached tmux session `pg_dvmarl_exp` so it survives client disconnects.
set -euo pipefail

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="${PG_DVMARL_ROOT:-$(dirname "$SCRIPT_DIR")}"
ENV_PY="${PG_DVMARL_PY:-python}"
export PYTHONPATH="$(dirname "$PROJ_DIR")${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_CACHE_DIR="$PROJ_DIR/.inductor_cache"
OUT_ROOT="$PROJ_DIR/outputs"
SWEEP_DIR="$OUT_ROOT/sweep_v2_ieee33"
MAIN_DIR="$OUT_ROOT/campaign_main"
DERIVED_CFG_DIR="$PROJ_DIR/configs/derived_best"
EPISODES="${EPISODES:-400}"
BUF_CAP="${BUF_CAP:-80000}"

mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$SWEEP_DIR/logs" "$MAIN_DIR/ieee33/logs" "$MAIN_DIR/ieee123/logs" "$DERIVED_CFG_DIR"

prewarm_compile() {
  local cfg_path="$1"
  local label="$2"
  echo "[$(date '+%F %T')] Pre-warming Triton/Inductor cache for $label ($cfg_path)..."
  CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u - "$cfg_path" << 'PYEOF'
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
PYEOF
}

prewarm_compile "$PROJ_DIR/configs/sweep_v2/hp01_g99_tight.yaml" "ieee33_unbalanced"

echo "[$(date '+%F %T')] === STAGE 1 (v2 compiled): IEEE 33-Bus 12-Config Sweep + mappo_lag/safety_layer (seed=42, ep=$EPISODES, buf=$BUF_CAP) ==="

# GPU 0: 6 parallel compiled PG-DVMARL sweep workers (hp01..hp06)
PIDS=()
for cfg_name in hp01_g99_tight hp02_g98_tight_hybrid hp03_g98_balanced hp04_g97_agile hp05_g99_low_csh hp06_g98_low_csh; do
  CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v2/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  PIDS+=($!)
done

# GPU 1: 6 parallel compiled PG-DVMARL sweep workers (hp07..hp12)
for cfg_name in hp07_g99_fast_lr hp08_g98_fast_lr hp09_g99_utd2 hp10_g98_utd2 hp11_g99_alpha04_km4 hp12_g98_strong_thermal; do
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v2/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  PIDS+=($!)
done

# GPU 1: sequential remaining baselines (dgppo_s42 already finished 400/400 in outputs/sweep_ieee33/baseline_dgppo_s42)
(
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train_baselines \
    --algo mappo_lag --config "$PROJ_DIR/configs/sweep_v2/hp01_g99_tight.yaml" \
    --episodes "$EPISODES" --seed 42 --buffer-capacity "$BUF_CAP" \
    --output-dir "$SWEEP_DIR/baseline_mappo_lag_s42" \
    > "$SWEEP_DIR/logs/baseline_mappo_lag_s42.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train_baselines \
    --algo safety_layer --config "$PROJ_DIR/configs/sweep_v2/hp01_g99_tight.yaml" \
    --episodes "$EPISODES" --seed 42 --buffer-capacity "$BUF_CAP" \
    --output-dir "$SWEEP_DIR/baseline_safety_layer_s42" \
    > "$SWEEP_DIR/logs/baseline_safety_layer_s42.log" 2>&1
) &
PIDS+=($!)

echo "[$(date '+%F %T')] Stage 1 v2 PIDs launched (${#PIDS[@]} workers): ${PIDS[*]}"
wait "${PIDS[@]}"
echo "[$(date '+%F %T')] === STAGE 1 (v2) COMPLETE ==="

# Rank Stage 1 v2 configs and generate derived ablation & IEEE 123-bus configs
"$ENV_PY" -u -m pg_dvmarl_grid.scripts.select_best_config \
  --sweep-dir "$SWEEP_DIR" \
  --make-derived-configs "$DERIVED_CFG_DIR" \
  --base-123 "$PROJ_DIR/configs/ieee123.yaml"

BEST_CFG=$("$ENV_PY" -m pg_dvmarl_grid.scripts.select_best_config \
  --sweep-dir "$SWEEP_DIR" --print-best-cfg)
echo "[$(date '+%F %T')] Selected BEST_CFG=$BEST_CFG"

echo "[$(date '+%F %T')] === STAGE 2: IEEE 33-Bus Winning Multi-Seed (s43-s46) + 4 Ablations (s42) ==="
QIDS=()
for sd in 43 44 45 46; do
  CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$BEST_CFG" --episodes "$EPISODES" --seed "$sd" --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$MAIN_DIR/ieee33/pg_best_s${sd}" \
    > "$MAIN_DIR/ieee33/logs/pg_best_s${sd}.log" 2>&1 &
  QIDS+=($!)
done

for ab in no_trunc single_step_bp plain_gat no_shield_res; do
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$DERIVED_CFG_DIR/ieee33_best_${ab}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$MAIN_DIR/ieee33/ab_${ab}_s42" \
    > "$MAIN_DIR/ieee33/logs/ab_${ab}_s42.log" 2>&1 &
  QIDS+=($!)
done

echo "[$(date '+%F %T')] Stage 2 PIDs launched: ${QIDS[*]}"
wait "${QIDS[@]}"
echo "[$(date '+%F %T')] === STAGE 2 COMPLETE ==="

echo "[$(date '+%F %T')] === STAGE 3: IEEE 123-Bus Main (s42-s44) + Baselines (<= 3 workers/GPU) ==="
CFG123="$DERIVED_CFG_DIR/ieee123_best.yaml"
prewarm_compile "$CFG123" "ieee123"
RIDS=()
for sd in 42 43 44; do
  CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$CFG123" --episodes "$EPISODES" --seed "$sd" --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$MAIN_DIR/ieee123/pg_best_s${sd}" \
    > "$MAIN_DIR/ieee123/logs/pg_best_s${sd}.log" 2>&1 &
  RIDS+=($!)
done

for alg in dgppo mappo_lag safety_layer; do
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train_baselines \
    --algo "$alg" --config "$CFG123" --episodes "$EPISODES" --seed 42 --buffer-capacity "$BUF_CAP" \
    --output-dir "$MAIN_DIR/ieee123/baseline_${alg}_s42" \
    > "$MAIN_DIR/ieee123/logs/baseline_${alg}_s42.log" 2>&1 &
  RIDS+=($!)
done

echo "[$(date '+%F %T')] Stage 3 PIDs launched: ${RIDS[*]}"
wait "${RIDS[@]}"
echo "[$(date '+%F %T')] === ALL STAGES (1, 2, 3) COMPLETE ==="
