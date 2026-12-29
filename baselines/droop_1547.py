"""IEEE Std 1547-2018 Autonomous Volt-VAR + Volt-Watt Droop Baseline Controller.

Pure local measurement-driven inverter control (zero communication, zero shield projection):
  - Volt-VAR Category B piecewise linear curve with deadband [0.98, 1.02] p.u. and saturation
    at 0.95 / 1.05 p.u. up to available reactive capacity sqrt(S_max^2 - P^2).
  - Volt-Watt overvoltage curtailment above 1.03 p.u. down to 0 at 1.055 p.u.
  - Rule-based TOU + local voltage BESS charging (midday solar / high V) & discharging (evening peak / low V).
"""

from __future__ import annotations

from typing import Dict
import numpy as np

from ..envs.adn_marl_env import ActiveDistributionNetworkEnv


class IEEE1547DroopController:
    """Standard IEEE 1547-2018 Volt-VAR-Watt local droop baseline."""

    def __init__(
        self,
        v_db_low: float = 0.98,
        v_db_high: float = 1.02,
        v_sat_low: float = 0.95,
        v_sat_high: float = 1.05,
        vw_start: float = 1.03,
        vw_end: float = 1.055,
    ) -> None:
        self.v_db_low = v_db_low
        self.v_db_high = v_db_high
        self.v_sat_low = v_sat_low
        self.v_sat_high = v_sat_high
        self.vw_start = vw_start
        self.vw_end = vw_end

    def select_action(
        self,
        env: ActiveDistributionNetworkEnv,
        obs_dict: Dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Compute normalized [-1, 1]^2 action corresponding to IEEE 1547-2018 droop."""
        n_act = env.n_act
        act_mask = env.node_mask_u[:n_act] > 0.5
        p_pv_av = env._get_current_pv_avail(min(env.t_step, env.horizon - 1))
        p_min, p_max, p_bess_min, p_bess_max = env.der_bank.compute_power_bounds(
            p_pv_av, active_mask=act_mask
        )

        v_prev = env.last_meas["v_mag_u"][:n_act]  # [N_act, 3]
        pm = env.wrapper.phase_mask_u[:n_act] > 0.5
        hour = float(env.t_step) * env.dt_hours

        a_norm = np.zeros((n_act, 2), dtype=np.float32)
        for i in range(n_act):
            if not act_mask[i]:
                continue
            v_ph = v_prev[i, pm[i]]
            # Worst-deviating local phase voltage governs IEEE 1547 droop response
            idx_ext = int(np.argmax(np.abs(v_ph - 1.0)))
            v_loc = float(v_ph[idx_ext])

            # 1. Volt-Watt PV target
            if v_loc <= self.vw_start:
                vw_factor = 1.0
            elif v_loc >= self.vw_end:
                vw_factor = 0.0
            else:
                vw_factor = 1.0 - (v_loc - self.vw_start) / (self.vw_end - self.vw_start)
            p_pv_tgt = vw_factor * float(p_pv_av[i])

            # 2. Local TOU + voltage BESS rule
            p_bess_tgt = 0.0
            if env.der_bank.has_bess[i]:
                if v_loc > 1.035:
                    p_bess_tgt = float(p_bess_min[i])  # Emergency overvoltage charging
                elif v_loc < 0.960:
                    p_bess_tgt = float(p_bess_max[i])  # Emergency undervoltage discharging
                elif 10.0 <= hour < 15.5:
                    p_bess_tgt = 0.65 * float(p_bess_min[i])  # Midday solar charging
                elif 17.5 <= hour < 22.5:
                    p_bess_tgt = 0.75 * float(p_bess_max[i])  # Evening TOU peak discharging

            dtype = int(env.der_bank.der_types[i])
            if dtype == 0:
                p_tgt = p_pv_tgt
            elif dtype == 1:
                p_tgt = p_bess_tgt
            else:
                p_tgt = p_pv_tgt + p_bess_tgt

            p_tgt = float(np.clip(p_tgt, p_min[i], p_max[i]))
            span = float(p_max[i] - p_min[i])
            a_p = (2.0 * (p_tgt - float(p_min[i])) / span - 1.0) if span > 1e-9 else 0.0

            # 3. IEEE 1547 Volt-VAR piecewise curve in [-1, 1] of Q_max(P)
            if self.v_db_low <= v_loc <= self.v_db_high:
                a_q = 0.0
            elif v_loc < self.v_db_low:
                a_q = min(1.0, (self.v_db_low - v_loc) / max(1e-6, self.v_db_low - self.v_sat_low))
            else:
                a_q = -min(1.0, (v_loc - self.v_db_high) / max(1e-6, self.v_sat_high - self.v_db_high))

            a_norm[i, 0] = float(np.clip(a_p, -1.0, 1.0))
            a_norm[i, 1] = float(np.clip(a_q, -1.0, 1.0))

        return a_norm
