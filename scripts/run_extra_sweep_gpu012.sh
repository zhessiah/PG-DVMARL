#!/usr/bin/env bash
# Companion Extra Sweep Launcher across GPU 0 (+2), GPU 1 (+2), and GPU 2 (2 lean lanes x 2 waves = 4 configs)
# Runs alongside `pg_dvmarl_exp` inside detached tmux session `pg_dvmarl_extra`, writing into outputs/sweep_v2_ieee33.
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
SWEEP_DIR="$PROJ_DIR/outputs/sweep_v2_ieee33"
EPISODES="${EPISODES:-400}"
BUF_CAP="${BUF_CAP:-80000}"

mkdir -p "$SWEEP_DIR/logs"

echo "[$(date '+%F %T')] === EXTRA SWEEP (hp13..hp20) across GPU 0 (+2), GPU 1 (+2), GPU 2 (2 lanes x 2 waves) ==="

PIDS=()

# GPU 0 (+2 compiled B=256 workers: hp15, hp16)
for cfg_name in hp15_g97_fastlr_lowcsh hp16_g99_fastlr_lowcsh; do
  CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v2/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  PIDS+=($!)
done

# GPU 1 (+2 compiled B=256 workers: hp17, hp18)
for cfg_name in hp17_g98_pdelay3_fastlr hp18_g99_km2_alpha10_fastlr; do
  CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v2/${cfg_name}.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/${cfg_name}_s42" \
    > "$SWEEP_DIR/logs/${cfg_name}_s42.log" 2>&1 &
  PIDS+=($!)
done

# GPU 2 Lane A (compiled B=256, ~2.1 GiB VRAM): hp13 -> hp19
(
  CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v2/hp13_g99_fastlr_utd2.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/hp13_g99_fastlr_utd2_s42" \
    > "$SWEEP_DIR/logs/hp13_g99_fastlr_utd2_s42.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v2/hp19_g97_utd2_lowcsh.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" --compile \
    --output-dir "$SWEEP_DIR/hp19_g97_utd2_lowcsh_s42" \
    > "$SWEEP_DIR/logs/hp19_g97_utd2_lowcsh_s42.log" 2>&1
) &
PIDS+=($!)

# GPU 2 Lane B (eager TF32+fused B=128, ~1.5 GiB VRAM, no B=128 Triton compile wait): hp14 -> hp20
(
  CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v2/hp14_g98_fastlr_utd2_b128.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" \
    --output-dir "$SWEEP_DIR/hp14_g98_fastlr_utd2_b128_s42" \
    > "$SWEEP_DIR/logs/hp14_g98_fastlr_utd2_b128_s42.log" 2>&1
  CUDA_VISIBLE_DEVICES=2 "$ENV_PY" -u -m pg_dvmarl_grid.scripts.train \
    --config "$PROJ_DIR/configs/sweep_v2/hp20_g98_wact5_b128_utd2.yaml" \
    --episodes "$EPISODES" --seed 42 --eval-interval 20 --buffer-capacity "$BUF_CAP" \
    --output-dir "$SWEEP_DIR/hp20_g98_wact5_b128_utd2_s42" \
    > "$SWEEP_DIR/logs/hp20_g98_wact5_b128_utd2_s42.log" 2>&1
) &
PIDS+=($!)

echo "[$(date '+%F %T')] Extra sweep PIDs launched (${#PIDS[@]} lanes): ${PIDS[*]}"
wait "${PIDS[@]}"
echo "[$(date '+%F %T')] === EXTRA SWEEP (hp13..hp20) COMPLETE ==="
