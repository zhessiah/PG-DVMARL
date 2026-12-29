"""Realistic 15-minute daily PV, Load, EV, Ambient Temperature, and TOU Tariff profiles (H = 96).

Includes the core 'Inter-temporal Viability Trap' stress profile (Section 4):
  - High PV penetration (80%-100%) with afternoon cloud-transient irradiance drops
  - 18:00-22:00 steep evening EV charging ramp testing BESS SoC depletion & transformer overheating
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np


@dataclass
class DailyScenarioProfiles:
    """96-step (dt = 15 min) exogenous profiles for one 24-hour episode."""

    load_mult: np.ndarray        # [H, N_buses, 3] per-bus per-phase load multiplier
    pv_irrad: np.ndarray         # [H, N_act] normalized PV availability in [0, 1]
    ev_kw: np.ndarray            # [H, N_buses] additional EV charging demand (kW)
    theta_amb: np.ndarray        # [H] ambient temperature (deg C)
    tou_price: np.ndarray        # [H] Time-of-Use electricity tariff ($ / kWh)
    init_soc: np.ndarray         # [N_act] initial BESS SoC in [soc_min, soc_max]
    init_theta_oil: float        # Initial transformer top-oil temperature (deg C)


def generate_daily_profiles(
    rng: np.random.Generator,
    n_buses: int,
    n_act: int,
    horizon: int = 96,
    stress_mode: str = "viability_trap",
    pv_scale: float = 1.0,
    ev_scale: float = 1.0,
    load_scale: float = 1.0,
) -> DailyScenarioProfiles:
    """Deterministically sample a realistic 24-hour (96 x 15-min) operating scenario from `rng`."""
    t_hr = np.arange(horizon, dtype=np.float64) * (24.0 / float(horizon))

    # 1. Base residential/commercial bimodal load curve (morning 08:30 bump + evening 19:30 peak)
    base_load = (
        0.52
        + 0.22 * np.exp(-0.5 * ((t_hr - 8.75) / 2.1) ** 2)
        + 0.42 * np.exp(-0.5 * ((t_hr - 19.5) / 2.4) ** 2)
        + 0.12 * np.exp(-0.5 * ((t_hr - 13.5) / 3.2) ** 2)
    )
    if stress_mode == "summer_overvoltage":
        base_load = base_load * 0.85
    elif stress_mode == "winter_duck_ev":
        base_load = base_load * 1.14
    day_factor = float(rng.uniform(0.90, 1.10)) * float(load_scale)
    # Per-bus & per-phase correlated spatial diversity (+/- 8%)
    spatial_jit = rng.normal(1.0, 0.05, size=(1, n_buses, 3))
    temporal_jit = rng.normal(0.0, 0.02, size=(horizon, n_buses, 3))
    load_mult = np.clip(base_load[:, None, None] * day_factor * spatial_jit + temporal_jit, 0.25, 1.75)

    # 2. Solar PV irradiance curve (sunrise ~06:00, solar noon ~12:30, sunset ~18:45)
    daylight = np.clip(np.sin(np.pi * (t_hr - 6.0) / 12.75), 0.0, None) ** 1.35
    daylight[(t_hr < 6.0) | (t_hr > 18.75)] = 0.0
    cloud_peak = float(rng.uniform(0.85, 1.05)) * float(pv_scale)
    if stress_mode == "summer_overvoltage":
        cloud_peak *= 1.18
    elif stress_mode == "winter_duck_ev":
        cloud_peak *= 0.55
    pv_irrad = np.repeat((daylight * cloud_peak)[:, None], repeats=max(1, n_act), axis=1)

    if stress_mode in ("viability_trap", "cloud_transient"):
        # Afternoon passing cumulus cloud drop(s) between 12:30 and 15:15 (steps 50..61)
        n_drops = int(rng.integers(1, 4))
        for _ in range(n_drops):
            c_step = int(rng.integers(48, 62))
            width = int(rng.integers(2, 5))
            depth = float(rng.uniform(0.35, 0.75))
            lo = max(0, c_step - width // 2)
            hi = min(horizon, lo + width)
            # Spatial propagation delay of 0-1 step across DERs
            for i in range(n_act):
                shift = int(rng.integers(0, 2))
                s_lo = min(horizon, lo + shift)
                s_hi = min(horizon, hi + shift)
                pv_irrad[s_lo:s_hi, i] *= 1.0 - depth
    elif stress_mode == "cloudy_volatile":
        # Six rapid passing cloud drops across midday (steps 36..68) testing transient tracking
        for _ in range(6):
            c_step = int(rng.integers(36, 68))
            width = int(rng.integers(2, 4))
            depth = float(rng.uniform(0.45, 0.85))
            lo = max(0, c_step - width // 2)
            hi = min(horizon, lo + width)
            for i in range(n_act):
                shift = int(rng.integers(0, 2))
                s_lo = min(horizon, lo + shift)
                s_hi = min(horizon, hi + shift)
                pv_irrad[s_lo:s_hi, i] *= 1.0 - depth

    pv_irrad = np.clip(pv_irrad + rng.normal(0.0, 0.015, size=pv_irrad.shape) * (daylight[:, None] > 0), 0.0, 1.30)

    # 3. Evening EV fast/home charging ramp (17:30 - 22:30, peak around 19:45 - 20:30)
    # Normalize per-bus amplitude by (34 / n_buses) so total feeder EV peak stays ~350-450 kW regardless of bus count
    ev_curve = np.exp(-0.5 * ((t_hr - 20.0) / 1.45) ** 2)
    ev_curve[t_hr < 16.0] *= 0.10
    size_norm = min(1.0, 36.0 / float(max(1, n_buses)))
    if stress_mode == "viability_trap":
        ev_base = 22.0
    elif stress_mode == "winter_duck_ev":
        ev_base = 26.0 * 1.35
    elif stress_mode == "summer_overvoltage":
        ev_base = 12.0
    elif stress_mode == "cloudy_volatile":
        ev_base = 18.0
    else:
        ev_base = 10.0
    ev_amp = ev_base * size_norm * float(ev_scale) * float(rng.uniform(0.85, 1.15))
    bus_ev_mask = (rng.uniform(0.0, 1.0, size=(1, n_buses)) < 0.45).astype(np.float64)
    ev_kw = np.maximum(0.0, ev_curve[:, None] * ev_amp * bus_ev_mask * rng.uniform(0.7, 1.3, size=(1, n_buses)))

    # 4. Ambient temperature curve (hot summer day vs cold winter day)
    if stress_mode == "winter_duck_ev":
        t_base = float(rng.uniform(10.0, 14.0))
        theta_amb = t_base + 4.0 * np.sin(np.pi * (t_hr - 7.5) / 15.0)
    elif stress_mode == "summer_overvoltage":
        t_base = float(rng.uniform(29.0, 33.0))
        theta_amb = t_base + 7.5 * np.sin(np.pi * (t_hr - 7.5) / 15.0)
    else:
        t_base = float(rng.uniform(25.0, 29.0))
        theta_amb = t_base + 7.5 * np.sin(np.pi * (t_hr - 7.5) / 15.0)

    # 5. Three-tier Time-of-Use (TOU) tariff ($ / kWh):
    #   Off-peak (00:00-08:00, 23:00-24:00): $0.08/kWh
    #   Shoulder (08:00-17:00):              $0.14/kWh
    #   Peak     (17:00-23:00):              $0.28/kWh
    tou_price = np.full(horizon, 0.14, dtype=np.float64)
    tou_price[(t_hr < 8.0) | (t_hr >= 23.0)] = 0.08
    tou_price[(t_hr >= 17.0) & (t_hr < 23.0)] = 0.28

    # 6. Initial BESS SoC and Transformer top-oil temperature
    init_soc = rng.uniform(0.35, 0.65, size=(max(1, n_act),))
    init_theta_oil = float(rng.uniform(52.0, 62.0))

    return DailyScenarioProfiles(
        load_mult=load_mult,
        pv_irrad=pv_irrad,
        ev_kw=ev_kw,
        theta_amb=theta_amb,
        tou_price=tou_price,
        init_soc=init_soc,
        init_theta_oil=init_theta_oil,
    )
