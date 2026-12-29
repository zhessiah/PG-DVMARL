#!/usr/bin/env bash
# Parallel Multi-Seed Campaign Launcher for IEEE TSG Experiments (GPUs 0 & 1)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_DIR="${PG_DVMARL_ROOT:-$(dirname "$SCRIPT_DIR")}"
ENV_PY="${PG_DVMARL_PY:-python}"
export PYTHONPATH="$(dirname "$PROJ_DIR")${PYTHONPATH:+:$PYTHONPATH}"

GRID_CFG="${1:-$PROJ_DIR/configs/ieee33_unbalanced.yaml}"
EPISODES="${2:-300}"
SEEDS=(42 43 44 45 46)

echo "[Campaign] Config=$GRID_CFG | Episodes=$EPISODES | Seeds=${SEEDS[*]}"

for sd in "${SEEDS[@]}"; do
    echo ">>> Seed $sd: Launching PG-DVMARL & Safety-Layer on GPU 0, DGPPO & MAPPO-Lag on GPU 1..."
    CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -m pg_dvmarl_grid.scripts.train \
        --config "$GRID_CFG" --episodes "$EPISODES" --seed "$sd" \
        --output-dir "$PROJ_DIR/outputs/campaign/pg_dvmarl_s${sd}" &
    PID1=$!

    CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -m pg_dvmarl_grid.scripts.train_baselines \
        --algo dgppo --config "$GRID_CFG" --episodes "$EPISODES" --seed "$sd" \
        --output-dir "$PROJ_DIR/outputs/campaign/dgppo_1x_s${sd}" &
    PID2=$!

    wait $PID1 $PID2

    CUDA_VISIBLE_DEVICES=0 "$ENV_PY" -m pg_dvmarl_grid.scripts.train_baselines \
        --algo safety_layer --config "$GRID_CFG" --episodes "$EPISODES" --seed "$sd" \
        --output-dir "$PROJ_DIR/outputs/campaign/safety_layer_s${sd}" &
    PID3=$!

    CUDA_VISIBLE_DEVICES=1 "$ENV_PY" -m pg_dvmarl_grid.scripts.train_baselines \
        --algo mappo_lag --config "$GRID_CFG" --episodes "$EPISODES" --seed "$sd" \
        --output-dir "$PROJ_DIR/outputs/campaign/mappo_lag_s${sd}" &
    PID4=$!

    wait $PID3 $PID4
done

echo "[Campaign] All seeds completed."
