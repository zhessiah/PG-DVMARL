"""IEEE Std C57.91 transformer hot-spot thermal dynamics & heterogeneous DER/BESS dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class TransformerThermalConfig:
    """IEEE Std C57.91 ONAN oil-immersed distribution transformer parameters."""

    s_rated_kva: float = 4000.0
    tau_oil_min: float = 120.0
    r_loss_ratio: float = 5.0
    n_exp: float = 0.8
    m_exp: float = 0.8
    dtheta_to_rated: float = 55.0
    dtheta_hs_rated: float = 23.0
    theta_max: float = 110.0
    theta_nom: float = 65.0
    dt_min: float = 15.0
    substeps: int = 15


class TransformerThermalIntegrator:
    """1-minute substep IEEE C57.91 top-oil and hot-spot temperature integrator."""

    def __init__(self, cfg: TransformerThermalConfig) -> None:
        self.cfg = cfg
        self.theta_oil: float = 55.0
        self.theta_hs: float = 65.0
        self.last_k_load: float = 0.5

    def reset(self, theta_oil_init: float = 55.0, k_init: float = 0.5) -> Tuple[float, float]:
        self.theta_oil = float(theta_oil_init)
        self.last_k_load = max(0.0, float(k_init))
        self.theta_hs = self.theta_oil + self.cfg.dtheta_hs_rated * (self.last_k_load ** (2.0 * self.cfg.m_exp))
        return self.theta_oil, self.theta_hs

    def step(self, s_tr_kva: float, theta_amb: float) -> Tuple[float, float, float]:
        """Advance thermal model by dt_min (15 min) using 1-min Euler substeps.

        Returns:
            (theta_oil_next, theta_hs_curr, h_tr_dimensionless)
        """
        c = self.cfg
        k_t = max(0.0, float(s_tr_kva) / max(1e-6, c.s_rated_kva))
        dt_sub = c.dt_min / float(max(1, c.substeps))
        alpha_sub = dt_sub / c.tau_oil_min
        ult_to_rise = c.dtheta_to_rated * (((k_t * k_t * c.r_loss_ratio + 1.0) / (c.r_loss_ratio + 1.0)) ** c.n_exp)

        oil = self.theta_oil
        amb = float(theta_amb)
        for _ in range(max(1, c.substeps)):
            oil = oil + alpha_sub * (ult_to_rise + amb - oil)

        hs = oil + c.dtheta_hs_rated * (k_t ** (2.0 * c.m_exp))
        self.theta_oil = float(oil)
        self.theta_hs = float(hs)
        self.last_k_load = k_t

        h_tr = (self.theta_hs - c.theta_max) / (c.theta_max - c.theta_nom)
        return self.theta_oil, self.theta_hs, float(h_tr)


class HeterogeneousDERBank:
    """State-dependent action mapping and BESS SoC dynamics for PV / BESS / PV+BESS nodes.

    Device types:
        0 -> PV-only
        1 -> BESS-only
        2 -> Co-located PV+BESS (shared inverter with PV-first priority & curtailment freedom)
    """

    def __init__(
        self,
        der_types: np.ndarray,
        s_inv_max_kva: np.ndarray,
        p_pv_peak_kw: np.ndarray,
        e_bess_cap_kwh: np.ndarray,
        p_bess_ch_max_kw: np.ndarray,
        p_bess_dis_max_kw: np.ndarray,
        eta_ch: float = 0.95,
        eta_dis: float = 0.95,
        soc_min: float = 0.10,
        soc_max: float = 0.90,
        dt_hours: float = 0.25,
    ) -> None:
        self.der_types = np.asarray(der_types, dtype=np.int64)
        self.n_act = int(self.der_types.shape[0])
        self.s_max = np.asarray(s_inv_max_kva, dtype=np.float64)
        self.p_pv_peak = np.asarray(p_pv_peak_kw, dtype=np.float64)
        self.e_cap = np.asarray(e_bess_cap_kwh, dtype=np.float64)
        self.p_ch_rat = np.asarray(p_bess_ch_max_kw, dtype=np.float64)
        self.p_dis_rat = np.asarray(p_bess_dis_max_kw, dtype=np.float64)
        self.eta_ch = float(eta_ch)
        self.eta_dis = float(eta_dis)
        self.soc_min = float(soc_min)
        self.soc_max = float(soc_max)
        self.dt_h = float(dt_hours)

        self.has_pv = (self.der_types == 0) | (self.der_types == 2)
        self.has_bess = (self.der_types == 1) | (self.der_types == 2)

        # Type one-hot [N_act, 3]
        self.type_onehot = np.zeros((self.n_act, 3), dtype=np.float32)
        self.type_onehot[np.arange(self.n_act), self.der_types] = 1.0

        self.soc = np.full(self.n_act, 0.50, dtype=np.float64)
        self.soc[~self.has_bess] = 0.0

    def reset(self, soc_init: np.ndarray | float = 0.50) -> np.ndarray:
        if np.ndim(soc_init) == 0:
            self.soc = np.full(self.n_act, float(soc_init), dtype=np.float64)
        else:
            self.soc = np.asarray(soc_init, dtype=np.float64).copy()
        self.soc = np.clip(self.soc, self.soc_min, self.soc_max)
        self.soc[~self.has_bess] = 0.0
        return self.soc.copy()

    def compute_power_bounds(
        self,
        p_pv_avail_kw: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute current-step allowable active power bounds.

        Returns:
            p_min_total: [N_act] min net DER active power (kW)
            p_max_total: [N_act] max net DER active power (kW)
            p_bess_min:  [N_act] min BESS power (charging <= 0, kW)
            p_bess_max:  [N_act] max BESS power (discharging >= 0, kW)
        """
        p_av = np.where(self.has_pv, np.maximum(0.0, np.asarray(p_pv_avail_kw, dtype=np.float64)), 0.0)

        p_bess_min = np.zeros(self.n_act, dtype=np.float64)
        p_bess_max = np.zeros(self.n_act, dtype=np.float64)
        if np.any(self.has_bess):
            idx = self.has_bess
            ch_e_lim = ((self.soc_max - self.soc[idx]) * self.e_cap[idx]) / (self.eta_ch * self.dt_h)
            dis_e_lim = ((self.soc[idx] - self.soc_min) * self.eta_dis * self.e_cap[idx]) / self.dt_h
            p_bess_min[idx] = -np.minimum(self.p_ch_rat[idx], np.maximum(0.0, ch_e_lim))
            p_bess_max[idx] = np.minimum(self.p_dis_rat[idx], np.maximum(0.0, dis_e_lim))

        p_min_total = np.zeros(self.n_act, dtype=np.float64)
        p_max_total = np.zeros(self.n_act, dtype=np.float64)

        # Type 0: PV-only -> [0, min(S_max, P_av)]
        m0 = self.der_types == 0
        p_min_total[m0] = 0.0
        p_max_total[m0] = np.minimum(self.s_max[m0], p_av[m0])

        # Type 1: BESS-only -> [max(-S_max, P_bess_min), min(S_max, P_bess_max)]
        m1 = self.der_types == 1
        p_min_total[m1] = np.maximum(-self.s_max[m1], p_bess_min[m1])
        p_max_total[m1] = np.minimum(self.s_max[m1], p_bess_max[m1])

        # Type 2: PV+BESS -> [max(-S_max, P_bess_min), min(S_max, P_av + P_bess_max)]
        m2 = self.der_types == 2
        p_min_total[m2] = np.maximum(-self.s_max[m2], p_bess_min[m2])
        p_max_total[m2] = np.minimum(self.s_max[m2], p_av[m2] + p_bess_max[m2])

        # Guard against p_min > p_max if S_max < P_bess_min (never happens when S_max >= P_rat, but safe)
        p_min_total = np.minimum(p_min_total, p_max_total)

        if active_mask is not None:
            off = ~np.asarray(active_mask, dtype=bool)
            p_min_total[off] = 0.0
            p_max_total[off] = 0.0
            p_bess_min[off] = 0.0
            p_bess_max[off] = 0.0

        return p_min_total, p_max_total, p_bess_min, p_bess_max

    def map_normalized_action(
        self,
        action_norm: np.ndarray,
        p_min_total: np.ndarray,
        p_max_total: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Deterministically map a_pi in [-1, 1]^2 to physical (P_pi, Q_pi) in C_i."""
        act = np.clip(np.asarray(action_norm, dtype=np.float64), -1.0, 1.0)
        a_p = act[:, 0]
        a_q = act[:, 1]

        p_pi = p_min_total + 0.5 * (1.0 + a_p) * (p_max_total - p_min_total)
        q_max = np.sqrt(np.maximum(0.0, self.s_max * self.s_max - p_pi * p_pi))
        q_pi = a_q * q_max

        if active_mask is not None:
            off = ~np.asarray(active_mask, dtype=bool)
            p_pi[off] = 0.0
            q_pi[off] = 0.0
        return p_pi, q_pi

    def split_and_step_soc(
        self,
        p_safe_total: np.ndarray,
        p_pv_avail_kw: np.ndarray,
        p_bess_min: np.ndarray,
        p_bess_max: np.ndarray,
        active_mask: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split total safe active power into (P_pv, P_bess) and advance SoC_{t+1}.

        Priority rule for PV+BESS:
            Use available PV first; curtail PV only after BESS reaches max allowed charging p_bess_min.
        """
        p_av = np.where(self.has_pv, np.maximum(0.0, np.asarray(p_pv_avail_kw, dtype=np.float64)), 0.0)
        p_tot = np.asarray(p_safe_total, dtype=np.float64)

        p_pv = np.zeros(self.n_act, dtype=np.float64)
        p_bess = np.zeros(self.n_act, dtype=np.float64)

        m0 = self.der_types == 0
        p_pv[m0] = np.clip(p_tot[m0], 0.0, p_av[m0])

        m1 = self.der_types == 1
        p_bess[m1] = np.clip(p_tot[m1], p_bess_min[m1], p_bess_max[m1])

        m2 = self.der_types == 2
        if np.any(m2):
            thresh = p_av[m2] + p_bess_min[m2]
            no_curt = p_tot[m2] >= thresh
            pv_sub = np.where(no_curt, p_av[m2], np.clip(p_tot[m2] - p_bess_min[m2], 0.0, p_av[m2]))
            bess_sub = np.clip(p_tot[m2] - pv_sub, p_bess_min[m2], p_bess_max[m2])
            p_pv[m2] = pv_sub
            p_bess[m2] = bess_sub

        if active_mask is not None:
            off = ~np.asarray(active_mask, dtype=bool)
            p_pv[off] = 0.0
            p_bess[off] = 0.0

        # Advance SoC for BESS-equipped nodes
        if np.any(self.has_bess):
            idx = self.has_bess
            pb = p_bess[idx]
            delta_e = (np.maximum(pb, 0.0) / self.eta_dis + self.eta_ch * np.minimum(pb, 0.0)) * self.dt_h
            self.soc[idx] = np.clip(self.soc[idx] - delta_e / self.e_cap[idx], self.soc_min, self.soc_max)

        return p_pv, p_bess, self.soc.copy()
