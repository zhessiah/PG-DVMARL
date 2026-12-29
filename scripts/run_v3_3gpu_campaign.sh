#!/usr/bin/env bash
# Persistent 3-GPU IEEE TSG v3 Experiment Campaign (delta_cap > delta_band Golden Regime)
# Runs inside detached tmux session `pg_dvmarl_v3` so it survives client disconnects.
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
SWEEP_DIR="$OUT_ROOT/sweep_v3_ieee33"
MAIN_DIR="$OUT_ROOT/campaign_v3"
DERIVED_CFG_DIR="$PROJ_DIR/configs/derived_best_v3"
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

prewarm_compile "$PROJ_DIR/configs/sweep_v3/g01_g97_dc12_db08_utd2.yaml" "ieee33_unbalanced"

echo "[$(date '+%F %T')] === STAGE 1 WAVE 1 (v3): 12 Parallel Workers (4/GPU across GPU 0, 1, 2; ep=$EPISODES, buf=$BUF_CAP) ==="
PIDS=()

# GPU 0: g01..g04
for cfg_name in g01_g97_dc12_db08_utd2 g02_g97_dc16_db08_utd2 g03_g97_dc22_db08_utd2 g04_g98_dc16_db08_utd2; do
  CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v3/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  PIDS+=($!)
  sleep 3
done

# GPU 1: g05..g08
for cfg_name in g05_g98_dc22_db08_utd2 g06_g98_dc14_db06_utd2 g07_g99_dc20_db08_utd2 g08_g99_dc28_db08_utd2; do
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v3/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  PIDS+=($!)
  sleep 3
done

# GPU 2: g09..g12
for cfg_name in g09_g97_dc16_db08_utd1 g10_g98_dc18_db08_utd1 g11_g97_dc18_db08_csh20 g12_g98_dc20_db08_csh45; do
  CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v3/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  PIDS+=($!)
  sleep 3
done

echo "[$(date '+%F %T')] Wave 1 PIDs launched (${#PIDS[@]} workers): ${PIDS[*]}"
wait "${PIDS[@]}"
echo "[$(date '+%F %T')] === STAGE 1 WAVE 1 COMPLETE ==="

echo "[$(date '+%F %T')] === STAGE 1 WAVE 2 (v3): 6 Remaining Sweep Configs + IEEE 123 safety_layer Rerun ==="
W2_PIDS=()

# GPU 0: g13, g14
for cfg_name in g13_g97_dc14_db06_utd1 g14_g98_dc26_db10_utd2; do
  CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v3/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  W2_PIDS+=($!)
  sleep 3
done

# GPU 1: g15, g16
for cfg_name in g15_g97_dc20_db08_wact2 g16_g98_dc16_db08_pdelay3; do
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v3/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  W2_PIDS+=($!)
  sleep 3
done

# GPU 2: g17, g18 + IEEE 123-bus safety_layer rerun
for cfg_name in g17_g98_dc20_db08_stdlr g18_g99_dc24_db10_utd1; do
  CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v3/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  W2_PIDS+=($!)
  sleep 3
done

CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train_baselines \
  --algo safety_layer --config "$PROJ_DIR/configs/ieee123.yaml" \
  --episodes "$EPISODES" --seed 42 --buffer-capacity "$BUF_CAP" \
  --output-dir "$MAIN_DIR/ieee123/baseline_safety_layer_s42" \
  > "$MAIN_DIR/ieee123/logs/baseline_safety_layer_s42.log" 2>&1 &
W2_PIDS+=($!)

echo "[$(date '+%F %T')] Wave 2 PIDs launched (${#W2_PIDS[@]} workers): ${W2_PIDS[*]}"
wait "${W2_PIDS[@]}"
echo "[$(date '+%F %T')] === STAGE 1 WAVE 2 COMPLETE ==="

# Rank Stage 1 v3 configs and generate derived ablation & IEEE 123-bus configs
"$ENV_PY" -u -m pg_dvmarl_grid.scripts.select_best_config \
  --sweep-dir "$SWEEP_DIR" \
  --make-derived-configs "$DERIVED_CFG_DIR" \
  --base-123 "$PROJ_DIR/configs/ieee123.yaml"

BEST_CFG=$("$ENV_PY" -m pg_dvmarl_grid.scripts.select_best_config \
  --sweep-dir "$SWEEP_DIR" --print-best-cfg)
BEST_RUN_DIR=$(dirname "$BEST_CFG")
echo "[$(date '+%F %T')] Selected BEST_V3_CFG=$BEST_CFG (run dir: $BEST_RUN_DIR)"

rm -rf "$MAIN_DIR/ieee33/pg_best_s42"
cp -a "$BEST_RUN_DIR" "$MAIN_DIR/ieee33/pg_best_s42"

echo "[$(date '+%F %T')] === STAGE 2 (v3): IEEE 33-Bus Multi-Seed (s43-s46) + 4 Ablations + DGPPO-5x ==="
QIDS=()

# GPU 0: pg_best_s43..s45
for sd in 43 44 45; do
  CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$BEST_CFG" --episodes "$EPISODES" --seed "$sd" --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$MAIN_DIR/ieee33/pg_best_s${sd}" \
    > "$MAIN_DIR/ieee33/logs/pg_best_s${sd}.log" 2>&1 &
  QIDS+=($!)
  sleep 3
done

# GPU 1: pg_best_s46 + ab_no_trunc_s42 + ab_single_step_bp_s42
CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
  --config "$BEST_CFG" --episodes "$EPISODES" --seed 46 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
  --output-dir "$MAIN_DIR/ieee33/pg_best_s46" \
  > "$MAIN_DIR/ieee33/logs/pg_best_s46.log" 2>&1 &
QIDS+=($!)
sleep 3
for ab in no_trunc single_step_bp; do
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$DERIVED_CFG_DIR/ieee33_best_${ab}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$MAIN_DIR/ieee33/ab_${ab}_s42" \
    > "$MAIN_DIR/ieee33/logs/ab_${ab}_s42.log" 2>&1 &
  QIDS+=($!)
  sleep 3
done

# GPU 2: ab_plain_gat_s42 + ab_no_shield_res_s42 + dgppo_5x_s42
for ab in plain_gat no_shield_res; do
  CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$DERIVED_CFG_DIR/ieee33_best_${ab}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$MAIN_DIR/ieee33/ab_${ab}_s42" \
    > "$MAIN_DIR/ieee33/logs/ab_${ab}_s42.log" 2>&1 &
  QIDS+=($!)
  sleep 3
done

CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train_baselines \
  --algo dgppo_5x --config "$BEST_CFG" \
  --episodes "$EPISODES" --seed 42 --buffer-capacity "$BUF_CAP" \
  --output-dir "$MAIN_DIR/ieee33/baseline_dgppo_5x_s42" \
  > "$MAIN_DIR/ieee33/logs/baseline_dgppo_5x_s42.log" 2>&1 &
QIDS+=($!)

echo "[$(date '+%F %T')] Stage 2 PIDs launched (${#QIDS[@]} workers): ${QIDS[*]}"
wait "${QIDS[@]}"
echo "[$(date '+%F %T')] === STAGE 2 COMPLETE ==="

echo "[$(date '+%F %T')] === STAGE 3 (v3): IEEE 123-Bus Main (s42-s46) + Baseline Seed 43 (<= 2 workers/GPU) ==="
CFG123="$DERIVED_CFG_DIR/ieee123_best.yaml"
prewarm_compile "$CFG123" "ieee123"
RIDS=()

# GPU 0: pg_best_s42, s43
for sd in 42 43; do
  CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$CFG123" --episodes "$EPISODES" --seed "$sd" --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$MAIN_DIR/ieee123/pg_best_s${sd}" \
    > "$MAIN_DIR/ieee123/logs/pg_best_s${sd}.log" 2>&1 &
  RIDS+=($!)
  sleep 3
done

# GPU 1: pg_best_s44, s45
for sd in 44 45; do
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$CFG123" --episodes "$EPISODES" --seed "$sd" --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$MAIN_DIR/ieee123/pg_best_s${sd}" \
    > "$MAIN_DIR/ieee123/logs/pg_best_s${sd}.log" 2>&1 &
  RIDS+=($!)
  sleep 3
done

# GPU 2: pg_best_s46 + sequential (dgppo_s43 -> mappo_lag_s43)
CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
  --config "$CFG123" --episodes "$EPISODES" --seed 46 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
  --output-dir "$MAIN_DIR/ieee123/pg_best_s46" \
  > "$MAIN_DIR/ieee123/logs/pg_best_s46.log" 2>&1 &
RIDS+=($!)
sleep 3

(
  CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train_baselines \
    --algo dgppo --config "$CFG123" --episodes "$EPISODES" --seed 43 --buffer-capacity "$BUF_CAP" \
    --output-dir "$MAIN_DIR/ieee123/baseline_dgppo_s43" \
    > "$MAIN_DIR/ieee123/logs/baseline_dgppo_s43.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train_baselines \
    --algo mappo_lag --config "$CFG123" --episodes "$EPISODES" --seed 43 --buffer-capacity "$BUF_CAP" \
    --output-dir "$MAIN_DIR/ieee123/baseline_mappo_lag_s43" \
    > "$MAIN_DIR/ieee123/logs/baseline_mappo_lag_s43.log" 2>&1
) &
RIDS+=($!)

echo "[$(date '+%F %T')] Stage 3 PIDs launched (${#RIDS[@]} lanes): ${RIDS[*]}"
wait "${RIDS[@]}"
echo "[$(date '+%F %T')] === STAGE 3 COMPLETE ==="

echo "[$(date '+%F %T')] === STAGE 4 (v3): Final 4-Scenario Evaluation & IEEE TSG LaTeX Export ==="
mkdir -p "$MAIN_DIR/final_eval_ieee33" "$MAIN_DIR/final_eval_ieee123"

CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.eval_and_latex \
  --config "$BEST_CFG" --n-seeds 5 --base-seed 80000 \
  --pg-ckpts \
    "$MAIN_DIR/ieee33/pg_best_s42/checkpoint_best.pt" \
    "$MAIN_DIR/ieee33/pg_best_s43/checkpoint_best.pt" \
    "$MAIN_DIR/ieee33/pg_best_s44/checkpoint_best.pt" \
    "$MAIN_DIR/ieee33/pg_best_s45/checkpoint_best.pt" \
    "$MAIN_DIR/ieee33/pg_best_s46/checkpoint_best.pt" \
  --dgppo-ckpt "$OUT_ROOT/sweep_ieee33/baseline_dgppo_s42/checkpoint_best.pt" \
  --dgppo5x-ckpt "$MAIN_DIR/ieee33/baseline_dgppo_5x_s42/checkpoint_best.pt" \
  --mappo-ckpt "$OUT_ROOT/sweep_v2_ieee33/baseline_mappo_lag_s42/checkpoint_best.pt" \
  --sl-ckpt "$OUT_ROOT/sweep_v2_ieee33/baseline_safety_layer_s42/checkpoint_best.pt" \
  --output-dir "$MAIN_DIR/final_eval_ieee33" \
  > "$MAIN_DIR/final_eval_ieee33/eval.log" 2>&1

CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.eval_and_latex \
  --config "$CFG123" --n-seeds 5 --base-seed 80000 \
  --pg-ckpts \
    "$MAIN_DIR/ieee123/pg_best_s42/checkpoint_best.pt" \
    "$MAIN_DIR/ieee123/pg_best_s43/checkpoint_best.pt" \
    "$MAIN_DIR/ieee123/pg_best_s44/checkpoint_best.pt" \
    "$MAIN_DIR/ieee123/pg_best_s45/checkpoint_best.pt" \
    "$MAIN_DIR/ieee123/pg_best_s46/checkpoint_best.pt" \
  --dgppo-ckpts \
    "$OUT_ROOT/campaign_main/ieee123/baseline_dgppo_s42/checkpoint_best.pt" \
    "$MAIN_DIR/ieee123/baseline_dgppo_s43/checkpoint_best.pt" \
  --mappo-ckpts \
    "$OUT_ROOT/campaign_main/ieee123/baseline_mappo_lag_s42/checkpoint_best.pt" \
    "$MAIN_DIR/ieee123/baseline_mappo_lag_s43/checkpoint_best.pt" \
  --sl-ckpt "$MAIN_DIR/ieee123/baseline_safety_layer_s42/checkpoint_best.pt" \
  --output-dir "$MAIN_DIR/final_eval_ieee123" \
  > "$MAIN_DIR/final_eval_ieee123/eval.log" 2>&1

echo "[$(date '+%F %T')] === ALL STAGES (1, 2, 3, 4) COMPLETE ==="
