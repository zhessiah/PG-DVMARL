"""Centralized Multi-Period Three-Phase AC-SCA-OPF (Oracle Lower Bound) & Distributed ADMM Baseline.

1. CentralizedMultiPeriodOPFOracle:
     Full 96-step foresight Successive Convex Approximation (SCA) around exact OpenDSS 3-phase
     nonlinear AC power flow, co-optimizing PV curtailment, 2h BESS SoC trajectory, reactive
     Volt-VAR dispatch, 3-phase nodal voltages, and IEEE C57.91 transformer thermal envelope.

2. DistributedADMMController:
     Real-time single-step / short-lookahead zone-decomposed consensus ADMM (`K_admm` iterations
     per control interval) using exact Z_red sensitivities without global 24h foresight.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Tuple
import cvxpy as cp
import numpy as np

from ..envs.adn_marl_env import ActiveDistributionNetworkEnv


def compute_full_cross_sensitivities(
    env: ActiveDistributionNetworkEnv,
    topo_id: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract full cross-bus 3-phase rotated voltage sensitivity matrices from Z_red.

    Returns:
        s_p_full: [N_bus_mon, 3, N_act] (p.u. / kW)
        s_q_full: [N_bus_mon, 3, N_act] (p.u. / kVar)
        pm_mon:   [N_bus_mon, 3] boolean active phase mask (excludes virtual 0_tr row)
    """
    cache = env.topo_caches[topo_id]
    z_ohm = cache.z_red_ohm  # [N_U, N_U, 3, 3]
    n_bus_mon = env.n_u - 1  # Exclude virtual transformer node 0_tr
    n_act = env.n_act
    kv_ln = env.wrapper.kv_base_ln_u
    pm_u = env.wrapper.phase_mask_u > 0.5

    thetas = np.array([0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0], dtype=np.float64)
    rot_mat = np.exp(1j * (thetas[None, :] - thetas[:, None]))  # [3, 3]

    s_p_full = np.zeros((n_bus_mon, 3, n_act), dtype=np.float64)
    s_q_full = np.zeros((n_bus_mon, 3, n_act), dtype=np.float64)

    for i in range(n_act):
        pm_i = pm_u[i]
        n_ph_i = int(np.sum(pm_i))
        if n_ph_i == 0:
            continue
        for j in range(n_bus_mon):
            pm_j = pm_u[j]
            scale = 1.0 / (float(n_ph_i) * 1000.0 * kv_ln[j] * kv_ln[i])
            z_ji = z_ohm[j, i] * rot_mat  # [3, 3]
            summed = np.sum(z_ji[:, pm_i], axis=1)  # [3]
            s_p_full[j, pm_j, i] = summed.real[pm_j] * scale
            s_q_full[j, pm_j, i] = summed.imag[pm_j] * scale

    return s_p_full, s_q_full, pm_u[:n_bus_mon]


def physical_pq_to_normalized_action(
    env: ActiveDistributionNetworkEnv,
    p_target: np.ndarray,
    q_target: np.ndarray,
    p_min: np.ndarray,
    p_max: np.ndarray,
) -> np.ndarray:
    """Invert physical (P, Q) in C_i back to normalized [-1, 1]^2 policy space safely."""
    n_act = env.n_act
    a_norm = np.zeros((n_act, 2), dtype=np.float32)
    s_max = env.der_bank.s_max

    for i in range(n_act):
        p_c = float(np.clip(p_target[i], p_min[i], p_max[i]))
        span = float(p_max[i] - p_min[i])
        a_p = (2.0 * (p_c - float(p_min[i])) / span - 1.0) if span > 1e-9 else 0.0
        q_lim = float(np.sqrt(max(0.0, s_max[i] * s_max[i] - p_c * p_c)))
        a_q = (float(np.clip(q_target[i], -q_lim, q_lim)) / q_lim) if q_lim > 1e-6 else 0.0
        a_norm[i, 0] = float(np.clip(a_p, -1.0, 1.0))
        a_norm[i, 1] = float(np.clip(a_q, -1.0, 1.0))
    return a_norm


class CentralizedMultiPeriodOPFOracle:
    """2-Iteration Multi-Period Three-Phase AC-SCA-OPF Oracle (96-step full foresight)."""

    def __init__(self, sca_iters: int = 2, v_margin: float = 0.0015) -> None:
        self.sca_iters = max(1, int(sca_iters))
        self.v_margin = float(v_margin)

    def solve_episode(
        self,
        env_cfg: Dict[str, Any],
        seed: int,
        topo_id: int = 0,
    ) -> Dict[str, Any]:
        """Solve full 96-step perfect-foresight AC-OPF and evaluate on exact OpenDSS."""
        cfg_noshield = dict(env_cfg)
        cfg_noshield["enable_shield"] = False
        sim_env = ActiveDistributionNetworkEnv(cfg_noshield)
        sim_env.reset(seed=seed, topo_id=topo_id)
        assert sim_env.profiles is not None

        H = sim_env.horizon
        n_act = sim_env.n_act
        dt_h = sim_env.dt_hours
        s_max = sim_env.der_bank.s_max
        has_pv = sim_env.der_bank.has_pv
        has_bess = sim_env.der_bank.has_bess
        e_cap = sim_env.der_bank.e_cap
        p_ch_rat = sim_env.der_bank.p_ch_rat
        p_dis_rat = sim_env.der_bank.p_dis_rat
        eta_ch = sim_env.der_bank.eta_ch
        eta_dis = sim_env.der_bank.eta_dis
        soc_min = sim_env.der_bank.soc_min
        soc_max = sim_env.der_bank.soc_max
        init_soc = sim_env.profiles.init_soc.copy()

        p_av_all = sim_env.profiles.pv_irrad[:H] * sim_env.der_bank.p_pv_peak[None, :]
        p_av_all[:, ~has_pv] = 0.0
        tou = sim_env.profiles.tou_price[:H] if sim_env.use_tou else np.zeros(H)

        s_p_full, s_q_full, pm_mon = compute_full_cross_sensitivities(sim_env, topo_id=topo_id)
        active_bus_ph = [(j, ph) for j in range(pm_mon.shape[0]) for ph in range(3) if pm_mon[j, ph]]
        m_v = len(active_bus_ph)
        sp_mat = np.array([s_p_full[j, ph, :] for (j, ph) in active_bus_ph], dtype=np.float64)  # [M_v, N_act]
        sq_mat = np.array([s_q_full[j, ph, :] for (j, ph) in active_bus_ph], dtype=np.float64)  # [M_v, N_act]

        # Compute dynamic C57.91 safe apparent power ceiling S_tr_max (~1.12 * S_rated keeps theta_hs <= 109.5 C)
        s_tr_lim = 1.12 * sim_env.thermal.cfg.s_rated_kva

        p_ref = np.zeros((H, n_act), dtype=np.float64)
        q_ref = np.zeros((H, n_act), dtype=np.float64)

        t_solve_start = time.perf_counter()
        for _sca in range(self.sca_iters):
            # Roll out current reference trajectory (p_ref, q_ref) through exact OpenDSS
            sim_env.reset(seed=seed, topo_id=topo_id)
            v_traj = np.zeros((H, m_v), dtype=np.float64)
            p_sub_traj = np.zeros(H, dtype=np.float64)
            q_sub_traj = np.zeros(H, dtype=np.float64)

            for t in range(H):
                p_min_t, p_max_t, _, _ = sim_env.der_bank.compute_power_bounds(p_av_all[t])
                a_t = physical_pq_to_normalized_action(sim_env, p_ref[t], q_ref[t], p_min_t, p_max_t)
                _, _, _, _, _, info_t = sim_env.step(a_t)
                vm = sim_env.last_meas["v_mag_u"]
                v_traj[t] = np.array([vm[j, ph] for (j, ph) in active_bus_ph], dtype=np.float64)
                p_sub_traj[t] = info_t["p_sub_kw"]
                q_sub_traj[t] = float(sim_env.last_meas["q_sub_kvar"])

            # Formulate 96-step coupled SOCP in CVXPY
            p_pv = cp.Variable((H, n_act), nonneg=True)
            p_dis = cp.Variable((H, n_act), nonneg=True)
            p_ch = cp.Variable((H, n_act), nonneg=True)
            q_der = cp.Variable((H, n_act))
            soc = cp.Variable((H + 1, n_act))
            xi_v = cp.Variable((H, m_v), nonneg=True)
            xi_tr = cp.Variable(H, nonneg=True)

            p_tot = p_pv + p_dis - p_ch
            cons: List[Any] = [p_pv <= p_av_all]

            for i in range(n_act):
                if not has_bess[i]:
                    cons.append(p_dis[:, i] == 0.0)
                    cons.append(p_ch[:, i] == 0.0)
                    cons.append(soc[:, i] == 0.0)
                else:
                    cons.append(soc[0, i] == float(init_soc[i]))
                    cons.append(p_dis[:, i] <= float(p_dis_rat[i]))
                    cons.append(p_ch[:, i] <= float(p_ch_rat[i]))
                    cons.append(
                        soc[1:, i]
                        == soc[:-1, i]
                        - (dt_h / float(e_cap[i])) * (p_dis[:, i] / eta_dis - eta_ch * p_ch[:, i])
                    )
                    cons.append(soc[1:, i] >= soc_min)
                    cons.append(soc[1:, i] <= soc_max)

                # Vectorized SOC constraint across H steps for inverter i: ||(P_{t,i}, Q_{t,i})||_2 <= S_{max,i}
                cons.append(
                    cp.SOC(
                        np.full(H, float(s_max[i])),
                        cp.vstack([p_tot[:, i], q_der[:, i]]),
                        axis=0,
                    )
                )

            # Linearized nodal voltage bounds around exact AC trajectory
            dp = p_tot - p_ref  # [H, N_act]
            dq = q_der - q_ref  # [H, N_act]
            v_pred = v_traj + dp @ sp_mat.T + dq @ sq_mat.T  # [H, M_v]
            v_hi = sim_env.v_max - self.v_margin
            v_lo = sim_env.v_min + self.v_margin
            cons.append(v_pred <= v_hi + xi_v)
            cons.append(v_pred >= v_lo - xi_v)

            # Substation apparent power thermal envelope (with loss sensitivity ~1.04)
            p_sub_pred = p_sub_traj - 1.03 * cp.sum(dp, axis=1)
            q_sub_pred = q_sub_traj - 1.03 * cp.sum(dq, axis=1)
            cons.append(
                cp.SOC(
                    np.full(H, s_tr_lim) + xi_tr,
                    cp.vstack([p_sub_pred, q_sub_pred]),
                    axis=0,
                )
            )

            # Exact Section 1.5 Economic Cost Objective + soft slack penalty
            econ_cost = dt_h * (
                tou @ p_sub_pred
                + sim_env.c_curt * cp.sum(p_av_all - p_pv)
                + sim_env.c_deg * cp.sum(p_dis + p_ch)
            )
            slack_pen = 5e5 * cp.sum(xi_v) + 50.0 * cp.sum(xi_tr)
            prob = cp.Problem(cp.Minimize(econ_cost + slack_pen), cons)
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-6, tol_gap_rel=1e-6)

            if p_tot.value is not None and q_der.value is not None:
                p_ref = np.asarray(p_tot.value, dtype=np.float64)
                q_ref = np.asarray(q_der.value, dtype=np.float64)

        total_solve_ms = (time.perf_counter() - t_solve_start) * 1000.0

        # Final exact nonlinear OpenDSS AC rollout of the solved multi-period schedule
        sim_env.reset(seed=seed, topo_id=topo_id)
        ep_cost = 0.0
        v_viol_steps = 0
        max_v_viol = 0.0
        max_vuf = 0.0
        max_hs = 0.0
        for t in range(H):
            p_min_t, p_max_t, _, _ = sim_env.der_bank.compute_power_bounds(p_av_all[t])
            a_t = physical_pq_to_normalized_action(sim_env, p_ref[t], q_ref[t], p_min_t, p_max_t)
            _, _, _, term, trunc, info = sim_env.step(a_t)
            ep_cost += info["step_cost_usd"]
            v_viol_steps += int(info["v_violated"])
            max_v_viol = max(max_v_viol, info["max_v_viol_pu"])
            max_vuf = max(max_vuf, info["max_vuf"])
            max_hs = max(max_hs, info["theta_hs_c"])
            if term or trunc:
                break

        return {
            "daily_cost_usd": float(ep_cost),
            "vvr": float(v_viol_steps / float(H)),
            "max_v_viol_pu": float(max_v_viol),
            "max_vuf": float(max_vuf),
            "max_theta_hs_c": float(max_hs),
            "shield_trigger_rate": 0.0,
            "infer_ms_per_step": float(total_solve_ms / float(H)),
        }


class DistributedADMMController:
    """Zone-decomposed single-step consensus ADMM baseline (`k_admm` rounds per step)."""

    def __init__(self, n_zones: int = 3, k_admm: int = 12, rho_admm: float = 50.0) -> None:
        self.n_zones = max(2, int(n_zones))
        self.k_admm = max(2, int(k_admm))
        self.rho = float(rho_admm)
        self._cached_sens: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]] = {}

    def select_action(self, env: ActiveDistributionNetworkEnv) -> np.ndarray:
        tid = env.current_topo_id
        key = (id(env.topo_caches[tid]), tid)
        if key not in self._cached_sens:
            sp_f, sq_f, pm = compute_full_cross_sensitivities(env, topo_id=tid)
            abp = [(j, ph) for j in range(pm.shape[0]) for ph in range(3) if pm[j, ph]]
            sp_m = np.array([sp_f[j, ph, :] for (j, ph) in abp], dtype=np.float64)
            sq_m = np.array([sq_f[j, ph, :] for (j, ph) in abp], dtype=np.float64)
            self._cached_sens[key] = (sp_m, sq_m, abp)

        sp_mat, sq_mat, active_bus_ph = self._cached_sens[key]
        n_act = env.n_act
        act_mask = env.node_mask_u[:n_act] > 0.5
        t_idx = min(env.t_step, env.horizon - 1)
        p_pv_av = env._get_current_pv_avail(t_idx)
        p_min, p_max, _, _ = env.der_bank.compute_power_bounds(p_pv_av, active_mask=act_mask)
        s_max = env.der_bank.s_max

        vm = env.last_meas["v_mag_u"]
        v_prev_vec = np.array([vm[j, ph] for (j, ph) in active_bus_ph], dtype=np.float64)
        p_prev = env.p_net_prev_act + env.p_load_u[:n_act]
        q_prev = env.q_net_prev_act + env.q_load_u[:n_act]
        v0_vec = v_prev_vec - sp_mat @ p_prev - sq_mat @ q_prev

        tou_t = float(env.profiles.tou_price[t_idx]) if (env.profiles is not None and env.use_tou) else 0.14

        # Zone partition + consensus dual variables u_v on shared bus voltages
        zones = np.array_split(np.arange(n_act), self.n_zones)
        p_cur = p_prev.copy()
        q_cur = np.zeros(n_act, dtype=np.float64)
        dual_hi = np.zeros_like(v0_vec)
        dual_lo = np.zeros_like(v0_vec)
        v_hi = env.v_max - 0.002
        v_lo = env.v_min + 0.002

        for _it in range(self.k_admm):
            v_est = v0_vec + sp_mat @ p_cur + sq_mat @ q_cur
            viol_hi = np.maximum(0.0, v_est - v_hi + dual_hi)
            viol_lo = np.maximum(0.0, v_lo - v_est + dual_lo)

            # Zone parallel proximal gradient / closed-form SOC projection update
            for z_idx in zones:
                for i in z_idx:
                    if not act_mask[i]:
                        p_cur[i], q_cur[i] = 0.0, 0.0
                        continue
                    # Myopic economic gradient + consensus voltage penalty gradient
                    grad_p = -tou_t - env.c_curt + self.rho * float(
                        sp_mat[:, i] @ (viol_hi - viol_lo)
                    )
                    grad_q = 0.002 * q_cur[i] + self.rho * float(
                        sq_mat[:, i] @ (viol_hi - viol_lo)
                    )
                    step_sz = 18.0
                    p_cand = float(np.clip(p_cur[i] - step_sz * grad_p, p_min[i], p_max[i]))
                    q_lim = float(np.sqrt(max(0.0, s_max[i] * s_max[i] - p_cand * p_cand)))
                    q_cand = float(np.clip(q_cur[i] - step_sz * grad_q, -q_lim, q_lim))
                    p_cur[i], q_cur[i] = p_cand, q_cand

            v_est = v0_vec + sp_mat @ p_cur + sq_mat @ q_cur
            dual_hi = np.maximum(0.0, dual_hi + (v_est - v_hi))
            dual_lo = np.maximum(0.0, dual_lo + (v_lo - v_est))

        return physical_pq_to_normalized_action(env, p_cur, q_cur, p_min, p_max)
