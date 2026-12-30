"""In-memory cached real-world OPSD 15-minute profile loader (chronological train/test split).

Preserves:
  - True co-located spatial PV correlation across DERs on the same calendar day
  - True household/commercial load asynchrony & 3-phase unbalance
  - Real EV charger spikes (with evening load-weighted fallback if EV meters are idle)
  - Zero disk I/O during RL training via LRU cache
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, Optional
import numpy as np

from .profiles import DailyScenarioProfiles


@lru_cache(maxsize=4)
def _load_opsd_npz(resolved_path: str) -> Dict[str, np.ndarray]:
    data = np.load(resolved_path, allow_pickle=False)
    return {
        "pv_days": np.asarray(data["pv_days"], dtype=np.float32),
        "load_days": np.asarray(data["load_days"], dtype=np.float32),
        "ev_days": np.asarray(data["ev_days"], dtype=np.float32),
        "dates": np.asarray(data["dates"]),
        "month": np.asarray(data["month"], dtype=np.int32),
        "train_end_idx": int(data["train_end_idx"]),
    }


def _resolve_path(npz_path: str) -> str:
    if os.path.isabs(npz_path) and os.path.exists(npz_path):
        return npz_path
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cand = os.path.join(proj_root, npz_path)
    if os.path.exists(cand):
        return cand
    if os.path.exists(npz_path):
        return os.path.abspath(npz_path)
    raise FileNotFoundError(f"OPSD real profile dataset not found: {npz_path} (tried {cand})")


def _month_ambient_curve(month: int, t_hr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Realistic Central European seasonal diurnal ambient temperature curve (deg C)."""
    # Monthly mean daily lows (Konstanz, Germany)
    lows = {1: 0, 2: 1, 3: 5, 4: 9, 5: 14, 6: 18, 7: 21, 8: 21, 9: 16, 10: 11, 11: 5, 12: 2}
    base = float(lows.get(int(month), 14)) + float(rng.uniform(-2.0, 2.5))
    amp = 8.5 if month in (5, 6, 7, 8, 9) else 5.0
    return base + amp * np.sin(np.pi * (t_hr - 7.5) / 15.0)


def sample_real_daily_profiles(
    npz_path: str,
    split: str,
    rng: np.random.Generator,
    n_buses: int,
    n_act: int,
    horizon: int = 96,
    pv_scale: float = 1.0,
    ev_scale: float = 1.0,
    load_scale: float = 1.0,
    ev_base_kw: Optional[float] = None,
    day_index: Optional[int] = None,
) -> DailyScenarioProfiles:
    """Sample a real 24-hour (96 x 15-min) scenario from chronological OPSD split."""
    if horizon != 96:
        raise ValueError(f"OPSD 15-min dataset expects horizon=96, got {horizon}")
    ds = _load_opsd_npz(_resolve_path(npz_path))
    n_days = ds["pv_days"].shape[0]
    split_idx = ds["train_end_idx"]

    if split == "train":
        lo, hi = 0, split_idx
    elif split == "test":
        lo, hi = split_idx, n_days
    elif split == "all":
        lo, hi = 0, n_days
    else:
        raise ValueError(f"Unknown real_data_split: {split}")

    if day_index is not None:
        d_idx = int(lo + (int(day_index) % max(1, hi - lo)))
    else:
        d_idx = int(rng.integers(lo, hi))

    pv_d = ds["pv_days"][d_idx]       # [96, N_pv]
    load_d = ds["load_days"][d_idx]   # [96, N_load]
    ev_d = ds["ev_days"][d_idx]       # [96, N_ev]
    month = int(ds["month"][d_idx])

    valid_pv_cols = [j for j in range(pv_d.shape[1]) if np.all(np.isfinite(pv_d[:, j])) and np.max(pv_d[:, j]) > 0.02]
    if not valid_pv_cols:
        valid_pv_cols = [j for j in range(pv_d.shape[1]) if np.all(np.isfinite(pv_d[:, j]))]
    valid_load_cols = [j for j in range(load_d.shape[1]) if np.all(np.isfinite(load_d[:, j]))]

    # 1. Co-located real PV curves (preserves true passing-cloud spatial correlation!)
    pv_irrad = np.zeros((horizon, max(1, n_act)), dtype=np.float64)
    start_shift = int(rng.integers(0, len(valid_pv_cols)))
    for i in range(max(1, n_act)):
        col = valid_pv_cols[(i + start_shift) % len(valid_pv_cols)]
        orient_jit = float(rng.uniform(0.96, 1.04))
        pv_irrad[:, i] = np.clip(pv_d[:, col] * orient_jit * float(pv_scale), 0.0, 1.30)

    # 2. Feeder-cluster aggregated real household/commercial loads (avoids artificial 10:1 phase imbalance)
    n_l = len(valid_load_cols)
    bus_offset = int(rng.integers(0, n_l))
    bus_curves = np.zeros((horizon, n_buses), dtype=np.float64)
    for b in range(n_buses):
        c0 = valid_load_cols[(b + bus_offset) % n_l]
        c1 = valid_load_cols[(b + bus_offset + 3) % n_l]
        c2 = valid_load_cols[(b + bus_offset + 7) % n_l]
        bus_curves[:, b] = 0.50 * load_d[:, c0] + 0.30 * load_d[:, c1] + 0.20 * load_d[:, c2]
    phase_unbal = rng.normal(1.0, 0.07, size=(1, n_buses, 3))
    temp_jit = rng.normal(0.0, 0.015, size=(horizon, n_buses, 3))
    load_mult = np.clip(bus_curves[:, :, None] * phase_unbal * float(load_scale) + temp_jit, 0.25, 1.45)

    # 3. Real EV charger profiles (with realistic evening ramp fallback on zero-EV calendar days)
    t_hr = np.arange(horizon, dtype=np.float64) * 0.25
    size_norm = 0.25 if n_buses > 200 else min(1.0, 36.0 / float(max(1, n_buses)))
    base_ev = float(ev_base_kw) if ev_base_kw is not None else 20.0
    ev_amp = base_ev * size_norm * float(ev_scale) * float(rng.uniform(0.85, 1.15))

    ev_active_cols = [j for j in range(ev_d.shape[1]) if np.max(ev_d[:, j]) > 0.05]
    ev_kw = np.zeros((horizon, n_buses), dtype=np.float64)
    ev_prob = 0.40
    bus_ev_mask = rng.uniform(0.0, 1.0, size=(n_buses,)) < ev_prob
    ev_buses = np.nonzero(bus_ev_mask)[0]

    if ev_active_cols:
        for k_i, b in enumerate(ev_buses):
            col = ev_active_cols[k_i % len(ev_active_cols)]
            ev_kw[:, b] = np.maximum(0.0, ev_d[:, col] * ev_amp * float(rng.uniform(0.75, 1.25)))
    else:
        fallback_curve = np.exp(-0.5 * ((t_hr - 19.75) / 1.45) ** 2)
        for b in ev_buses:
            ev_kw[:, b] = fallback_curve * ev_amp * 0.65 * float(rng.uniform(0.75, 1.25))

    # 4. Seasonal ambient temperature & 3-tier TOU tariff
    theta_amb = _month_ambient_curve(month, t_hr, rng)
    tou_price = np.full(horizon, 0.14, dtype=np.float64)
    tou_price[(t_hr < 8.0) | (t_hr >= 23.0)] = 0.08
    tou_price[(t_hr >= 17.0) & (t_hr < 23.0)] = 0.28

    init_soc = rng.uniform(0.35, 0.65, size=(max(1, n_act),))
    init_theta_oil = float(rng.uniform(50.0, 62.0)) if month in (5, 6, 7, 8, 9) else float(rng.uniform(42.0, 52.0))

    return DailyScenarioProfiles(
        load_mult=load_mult,
        pv_irrad=pv_irrad,
        ev_kw=ev_kw,
        theta_amb=theta_amb,
        tou_price=tou_price,
        init_soc=init_soc,
        init_theta_oil=init_theta_oil,
    )
