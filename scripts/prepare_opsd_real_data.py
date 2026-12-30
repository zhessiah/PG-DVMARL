"""Download and preprocess OPSD Household Data (15-min, CC-BY-4.0) into daily episodes.

Source:
    Open Power System Data (2020). Data Package Household Data.
    https://data.open-power-system-data.org/household_data/2020-04-15/household_data_15min_singleindex.csv
    Real 15-minute cumulative energy meters (kWh) from Konstanz, Southern Germany.

Outputs:
    data/opsd_real_profiles_15min.npz with strict chronological 75% / 25% train/test split:
      - pv_days:       [D, 96, N_pv]   normalized real PV power in [0, 1.15]
      - load_days:     [D, 96, N_load] normalized real household/commercial load multiplier
      - ev_days:       [D, 96, N_ev]   normalized real EV charger power in [0, 1.20]
      - dates:         [D]             ISO calendar date strings (YYYY-MM-DD)
      - month:         [D]             calendar month integers (1..12)
      - train_end_idx: scalar int64    strict chronological split boundary
"""

from __future__ import annotations

import argparse
import csv
import os
import urllib.request
from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np

OPSD_URL = (
    "https://data.open-power-system-data.org/household_data/"
    "2020-04-15/household_data_15min_singleindex.csv"
)


def _download_if_needed(raw_csv: str, proxy: str = "") -> None:
    if os.path.exists(raw_csv) and os.path.getsize(raw_csv) > 10_000_000:
        print(f"[OPSD] Using cached raw CSV: {raw_csv} ({os.path.getsize(raw_csv)/1e6:.1f} MB)")
        return
    os.makedirs(os.path.dirname(raw_csv), exist_ok=True)
    print(f"[OPSD] Downloading {OPSD_URL} ...")
    if proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
    else:
        opener = urllib.request.build_opener()
    with opener.open(OPSD_URL, timeout=180) as resp, open(raw_csv, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    print(f"[OPSD] Downloaded {os.path.getsize(raw_csv)/1e6:.1f} MB -> {raw_csv}")


def _interp_1d(arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate isolated NaN gaps along a 96-step day."""
    valid = np.isfinite(arr)
    if np.all(valid):
        return arr
    if not np.any(valid):
        return np.zeros_like(arr)
    x = np.arange(len(arr), dtype=np.float64)
    return np.interp(x, x[valid], arr[valid])


def _load_and_diff(raw_csv: str) -> Tuple[List[str], List[str], List[str], List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Parse cumulative kWh columns and differentiate to 15-min average power (kW)."""
    with open(raw_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        ts_idx = header.index("cet_cest_timestamp")

        pv_cols = [c for c in header if "_pv" in c]
        load_cols = [c for c in header if c.endswith("_grid_import")]
        ev_cols = [c for c in header if c.endswith("_ev")]

        pv_idx = [header.index(c) for c in pv_cols]
        load_idx = [header.index(c) for c in load_cols]
        ev_idx = [header.index(c) for c in ev_cols]

        timestamps: List[str] = []
        pv_raw: List[List[float]] = []
        load_raw: List[List[float]] = []
        ev_raw: List[List[float]] = []

        def _f(val: str) -> float:
            if not val:
                return float("nan")
            try:
                return float(val)
            except ValueError:
                return float("nan")

        for row in reader:
            if len(row) <= ts_idx:
                continue
            timestamps.append(row[ts_idx])
            pv_raw.append([_f(row[i]) for i in pv_idx])
            load_raw.append([_f(row[i]) for i in load_idx])
            ev_raw.append([_f(row[i]) for i in ev_idx])

    def _to_kw(mat_list: List[List[float]], cap_pct: float) -> np.ndarray:
        mat = np.asarray(mat_list, dtype=np.float64)
        kw = np.full_like(mat, np.nan)
        # diff * 4.0 converts 15-min cumulative kWh -> average kW
        diff = np.diff(mat, axis=0) * 4.0
        # Drop negative meter resets and unrealistic huge jumps
        diff[diff < 0.0] = 0.0
        kw[1:] = diff
        for j in range(kw.shape[1]):
            col = kw[:, j]
            fin = col[np.isfinite(col) & (col > 0.0)]
            if fin.size > 50:
                hi = float(np.percentile(fin, cap_pct))
                col = np.where(np.isfinite(col), np.clip(col, 0.0, hi), np.nan)
                kw[:, j] = col
        return kw

    pv_kw = _to_kw(pv_raw, 99.9)
    load_kw = _to_kw(load_raw, 99.9)
    ev_kw = _to_kw(ev_raw, 99.9)
    return timestamps, pv_cols, load_cols, ev_cols, pv_kw, load_kw, ev_kw


def build_daily_npz(raw_csv: str, out_npz: str, train_frac: float = 0.75) -> None:
    timestamps, pv_cols, load_cols, ev_cols, pv_kw, load_kw, ev_kw = _load_and_diff(raw_csv)

    # Normalize each meter globally over its active readings so relative peaks are realistic
    pv_norm = np.full_like(pv_kw, np.nan)
    for j in range(pv_kw.shape[1]):
        pos = pv_kw[:, j][np.isfinite(pv_kw[:, j]) & (pv_kw[:, j] > 0.05)]
        scale = float(np.percentile(pos, 99.5)) if pos.size > 100 else 1.0
        pv_norm[:, j] = np.clip(pv_kw[:, j] / max(1e-3, scale), 0.0, 1.15)

    load_norm = np.full_like(load_kw, np.nan)
    for j in range(load_kw.shape[1]):
        fin = load_kw[:, j][np.isfinite(load_kw[:, j]) & (load_kw[:, j] > 0.0)]
        scale = float(np.mean(fin)) if fin.size > 100 else 1.0
        load_norm[:, j] = np.clip(load_kw[:, j] / max(1e-3, scale) * 0.85, 0.15, 2.20)

    ev_norm = np.full_like(ev_kw, np.nan)
    for j in range(ev_kw.shape[1]):
        pos = ev_kw[:, j][np.isfinite(ev_kw[:, j]) & (ev_kw[:, j] > 0.05)]
        scale = float(np.percentile(pos, 99.0)) if pos.size > 30 else 1.0
        ev_norm[:, j] = np.clip(ev_kw[:, j] / max(1e-3, scale), 0.0, 1.20)

    # Group rows by local calendar date YYYY-MM-DD (keep complete 96-step days)
    by_day: Dict[str, List[int]] = defaultdict(list)
    for idx, ts in enumerate(timestamps):
        if len(ts) >= 10:
            by_day[ts[:10]].append(idx)

    pv_days_list, load_days_list, ev_days_list = [], [], []
    dates_list, months_list = [], []

    for day in sorted(by_day.keys()):
        idxs = by_day[day]
        if len(idxs) != 96:
            continue
        p_d = pv_norm[idxs]
        l_d = load_norm[idxs]
        e_d = ev_norm[idxs]

        # Require at least 2 valid PV meters and 4 valid load meters with <= 10% missing slots
        good_pv = [j for j in range(p_d.shape[1]) if np.mean(np.isfinite(p_d[:, j])) >= 0.90]
        good_load = [j for j in range(l_d.shape[1]) if np.mean(np.isfinite(l_d[:, j])) >= 0.90]
        if len(good_pv) < 2 or len(good_load) < 4:
            continue

        # Skip days where PV sum is totally zero (corrupted/winter blackout sensor)
        p_filled = np.zeros_like(p_d, dtype=np.float32)
        for j in range(p_d.shape[1]):
            if j in good_pv:
                p_filled[:, j] = _interp_1d(p_d[:, j]).astype(np.float32)
            else:
                p_filled[:, j] = np.nan

        if float(np.nanmax(p_filled)) < 0.05:
            continue

        l_filled = np.zeros_like(l_d, dtype=np.float32)
        for j in range(l_d.shape[1]):
            if j in good_load:
                l_filled[:, j] = _interp_1d(l_d[:, j]).astype(np.float32)
            else:
                l_filled[:, j] = np.nan

        e_filled = np.zeros_like(e_d, dtype=np.float32)
        for j in range(e_d.shape[1]):
            if np.mean(np.isfinite(e_d[:, j])) >= 0.85:
                e_filled[:, j] = _interp_1d(e_d[:, j]).astype(np.float32)

        pv_days_list.append(p_filled)
        load_days_list.append(l_filled)
        ev_days_list.append(e_filled)
        dates_list.append(day)
        months_list.append(int(day[5:7]))

    if len(dates_list) < 100:
        raise RuntimeError(f"Too few valid 96-step days extracted: {len(dates_list)}")

    pv_days = np.stack(pv_days_list, axis=0)
    load_days = np.stack(load_days_list, axis=0)
    ev_days = np.stack(ev_days_list, axis=0)
    dates = np.asarray(dates_list, dtype="U10")
    months = np.asarray(months_list, dtype=np.int32)
    train_end_idx = int(round(train_frac * len(dates_list)))

    # Compute real 15-min PV ramp statistics for reporting
    pv_ramps = np.abs(np.diff(pv_days, axis=1))
    valid_ramps = pv_ramps[np.isfinite(pv_ramps)]
    max_ramp = float(np.max(valid_ramps)) if valid_ramps.size else 0.0
    p99_ramp = float(np.percentile(valid_ramps, 99.0)) if valid_ramps.size else 0.0

    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez_compressed(
        out_npz,
        pv_days=pv_days,
        load_days=load_days,
        ev_days=ev_days,
        dates=dates,
        month=months,
        train_end_idx=np.array(train_end_idx, dtype=np.int64),
        pv_cols=np.asarray(pv_cols),
        load_cols=np.asarray(load_cols),
        ev_cols=np.asarray(ev_cols),
    )
    print(f"[OPSD] Saved {out_npz} ({os.path.getsize(out_npz)/1e6:.2f} MB)")
    print(
        f"[OPSD] Days={len(dates_list)} ({dates[0]} .. {dates[-1]}) | "
        f"Train={train_end_idx} ({dates[0]}..{dates[train_end_idx-1]}) | "
        f"Test={len(dates_list)-train_end_idx} ({dates[train_end_idx]}..{dates[-1]})"
    )
    print(
        f"[OPSD] Meters: PV={len(pv_cols)}, Load={len(load_cols)}, EV={len(ev_cols)} | "
        f"PV 15-min ramp: p99={p99_ramp:.3f}, max={max_ramp:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real OPSD 15-min daily profiles")
    parser.add_argument(
        "--raw-csv",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "opsd_raw", "household_data_15min_singleindex.csv"
        ),
    )
    parser.add_argument(
        "--out-npz",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "opsd_real_profiles_15min.npz"
        ),
    )
    parser.add_argument("--proxy", type=str, default=os.environ.get("HTTPS_PROXY", ""))
    parser.add_argument("--train-frac", type=float, default=0.75)
    args = parser.parse_args()

    _download_if_needed(args.raw_csv, proxy=args.proxy)
    build_daily_npz(args.raw_csv, args.out_npz, train_frac=args.train_frac)


if __name__ == "__main__":
    main()
