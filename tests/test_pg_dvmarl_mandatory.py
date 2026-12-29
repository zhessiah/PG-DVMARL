"""Mandatory 5-item pytest verification suite (Section 6.4 of PG-DVMARL specification).

Tests:
  1. test_dss_reset_determinism:
       Two reset(seed=42) + identical 96-step actions -> voltage/loss/oil-temp/reward max err < 1e-10.
  2. test_kron_zred_accuracy:
       Inject dP = 1 kW at controllable DER buses -> Z_red linear predicted dV vs OpenDSS nonlinear dV
       relative error < 3% (tested on both IEEE 33-bus unbalanced and IEEE 123-bus).
  3. test_shield_2d_exactness:
       1,000 random feasible / multi-line corner / circle-arc / infeasible instances -> closed-form 2D
       analytic shield vs CVXPY exact solution Euclidean distance < 1e-6 AND mean latency < 20 us.
  4. test_estep_descent_direction:
       All agents with sigma_i >= 0.5 and ||u_{b,i}||_2 > 1e-5 satisfy ||d_i^*||_2 <= 1 + 1e-6,
       <d_i^*, u_hat_{b,i}> >= lambda_i - 1e-6, and strict descent of L_safe under small step size.
  5. test_buffer_action_alignment:
       Strongly trigger shield for 10 steps -> replay buffer sampled actions strictly equal raw `a_pi`
       (never `a_safe`), and nominal safe operating point satisfies h_j < 0 across all monitored nodes.
"""

from __future__ import annotations

import time
from typing import Tuple
import cvxpy as cp
import numpy as np
import opendssdirect as dss
import pytest
import scipy.optimize as sopt
import torch

from pg_dvmarl_grid.algos.pg_dvmarl import PGDVMARLAgent, compute_smooth_estep_direction
from pg_dvmarl_grid.algos.replay_buffer import GraphReplayBuffer
from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv
from pg_dvmarl_grid.shields.local_vvw_shield import project_to_ci, solve_local_vvw_shield_2d


def _solve_cvxpy_reference(
    p_pi: float,
    q_pi: float,
    p_min: float,
    p_max: float,
    s_max: float,
    a_v: np.ndarray,
    b_v: np.ndarray,
    c_v: np.ndarray,
) -> Tuple[float, float, float]:
    """Well-conditioned unit-scaled CVXPY CLARABEL reference solver."""
    p0, q0 = project_to_ci(p_pi, q_pi, p_min, p_max, s_max)
    u0 = np.array([p0 / s_max, q0 / s_max], dtype=np.float64)
    u_min, u_max = p_min / s_max, p_max / s_max

    # Unit-scale linear rows for O(1) conditioning in Stage 1
    ab_s = np.hypot(a_v * s_max, b_v * s_max)
    row_scale = np.maximum(1e-12, ab_s)
    au = (a_v * s_max) / row_scale
    bu = (b_v * s_max) / row_scale
    cu = c_v / row_scale

    # Stage 1: Exact Euclidean projection in normalized disk ||u||_2 <= 1
    u = cp.Variable(2)
    cons = [
        u[0] >= u_min,
        u[0] <= u_max,
        cp.SOC(cp.Constant(1.0), u),
        au * u[0] + bu * u[1] <= cu,
    ]
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(u - u0)), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-13, tol_gap_rel=1e-13, tol_feas=1e-13)

    if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and u.value is not None:
        xv = np.asarray(u.value, dtype=np.float64) * s_max
        geom_err = float(np.max((a_v * xv[0] + b_v * xv[1] - c_v) / np.maximum(1e-15, np.hypot(a_v, b_v))))
        if geom_err <= 1e-6 * s_max and (xv[0] ** 2 + xv[1] ** 2 <= s_max * s_max * (1.0 + 1e-6)):
            return float(xv[0]), float(xv[1]), 0.0

    # Stage 2 (Infeasible): Chebyshev minimax violation in p.u. units over ||u||_2 <= 1
    v_scale = float(np.mean(ab_s))
    u_inf = cp.Variable(2)
    xi_sc = cp.Variable()
    cons_inf = [
        u_inf[0] >= u_min,
        u_inf[0] <= u_max,
        cp.SOC(cp.Constant(1.0), u_inf),
        ((a_v * s_max) * u_inf[0] + (b_v * s_max) * u_inf[1] - c_v) / v_scale <= xi_sc,
    ]
    prob_inf = cp.Problem(cp.Minimize(xi_sc), cons_inf)
    prob_inf.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    xi_star = float(xi_sc.value) * v_scale
    xt = np.asarray(u_inf.value, dtype=np.float64) * s_max

    # Refine CLARABEL's O(sqrt(tol_gap)) tangential circle point using zero-centered dth
    # (avoids SciPy fminbound's sqrt(eps)*|x| floor when |th0| ~ pi/2) + exact box corners
    if abs(np.hypot(xt[0], xt[1]) - s_max) < 1e-2 * s_max:
        th0 = float(np.arctan2(xt[1], xt[0]))
        sgn_q = -1.0 if xt[1] < 0.0 else 1.0
        th_a = sgn_q * float(np.arccos(np.clip(p_min / s_max, -1.0, 1.0)))
        th_b = sgn_q * float(np.arccos(np.clip(p_max / s_max, -1.0, 1.0)))
        th_min_box, th_max_box = min(th_a, th_b), max(th_a, th_b)
        d_lo = max(-3e-3, th_min_box - th0)
        d_hi = min(3e-3, th_max_box - th0)

        cand_ths = [th_min_box, th_max_box]
        root_th = None
        if d_lo < d_hi:
            lo_t, hi_t = th0 + d_lo, th0 + d_hi

            def _tangent_subgrad(th: float) -> float:
                px = s_max * np.cos(th)
                qy = s_max * np.sin(th)
                vals = a_v * px + b_v * qy - c_v
                k_act = int(np.argmax(vals))
                return float(-a_v[k_act] * qy + b_v[k_act] * px)

            g_lo = _tangent_subgrad(lo_t)
            g_hi = _tangent_subgrad(hi_t)
            if g_lo <= 0.0 <= g_hi:
                for _ in range(60):
                    mid_t = 0.5 * (lo_t + hi_t)
                    if _tangent_subgrad(mid_t) <= 0.0:
                        lo_t = mid_t
                    else:
                        hi_t = mid_t
                root_th = 0.5 * (lo_t + hi_t)

        if root_th is not None:
            px_r = float(s_max * np.cos(root_th))
            qy_r = float(s_max * np.sin(root_th))
            xt = np.array([px_r, qy_r], dtype=np.float64)
            xi_star = float(np.max(a_v * px_r + b_v * qy_r - c_v))
        else:
            best_val = np.inf
            best_xt = xt
            for th_c in cand_ths:
                px_c = float(s_max * np.cos(th_c))
                qy_c = float(s_max * np.sin(th_c))
                if p_min - 1e-10 <= px_c <= p_max + 1e-10:
                    val_c = float(np.max(a_v * px_c + b_v * qy_c - c_v))
                    if val_c < best_val:
                        best_val = val_c
                        best_xt = np.array([px_c, qy_c], dtype=np.float64)
            if np.isfinite(best_val):
                xi_star = best_val
                xt = best_xt

    return float(xt[0]), float(xt[1]), max(0.0, xi_star) / 0.05


def test_dss_reset_determinism() -> None:
    """1. Twice reset(seed=42) + identical 96-step actions -> max diff < 1e-10 without Compile."""
    env = ActiveDistributionNetworkEnv({"grid_name": "ieee33_unbalanced", "horizon": 96})
    rng_act = np.random.default_rng(12345)
    fixed_actions = rng_act.uniform(-1.0, 1.0, size=(96, env.n_act, 2)).astype(np.float64)

    def run_rollout() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs0 = env.reset(seed=42)
        v_list = [obs0["obs_actor"].copy()]
        loss_list = []
        oil_list = []
        rew_list = []
        haz_list = []
        for t in range(96):
            obs_t, r_t, h_t, term, trunc, info = env.step(fixed_actions[t])
            assert not term
            v_list.append(env.last_meas["v_mag_u"].copy())
            loss_list.append(info["p_loss_kw"])
            oil_list.append(info["theta_oil_c"])
            rew_list.append(r_t)
            haz_list.append(h_t.copy())
        return (
            np.concatenate([x.ravel() for x in v_list]),
            np.asarray(loss_list),
            np.asarray(oil_list),
            np.asarray(rew_list),
            np.stack(haz_list),
        )

    v1, l1, o1, r1, h1 = run_rollout()
    v2, l2, o2, r2, h2 = run_rollout()

    assert np.max(np.abs(v1 - v2)) < 1e-10, f"Voltage drift: {np.max(np.abs(v1 - v2))}"
    assert np.max(np.abs(l1 - l2)) < 1e-10, f"Loss drift: {np.max(np.abs(l1 - l2))}"
    assert np.max(np.abs(o1 - o2)) < 1e-10, f"Oil temp drift: {np.max(np.abs(o1 - o2))}"
    assert np.max(np.abs(r1 - r2)) < 1e-10, f"Reward drift: {np.max(np.abs(r1 - r2))}"
    assert np.max(np.abs(h1 - h2)) < 1e-10, f"Hazard drift: {np.max(np.abs(h1 - h2))}"


@pytest.mark.parametrize("grid_name", ["ieee33_unbalanced", "ieee123"])
def test_kron_zred_accuracy(grid_name: str) -> None:
    """2. Inject dP = 1 kW at controllable DER nodes -> Z_red linear dV vs OpenDSS AC dV < 3%."""
    env = ActiveDistributionNetworkEnv({"grid_name": grid_name})
    wrapper = env.wrapper
    cache = env.topo_caches[0]

    # Set nominal operating state around Vsource=1.00 p.u. light load without tap hunting
    dss.Text.Command("Edit Vsource.source pu=1.00")
    dss.Solution.ControlMode(-1)  # Freeze discrete tap switching during sensitivity perturbation
    wrapper.reset_circuit_state(topo_id=0, global_mult=0.10)
    v_base = wrapper.extract_measurements()["v_mag_u"].copy()  # [N_U, 3]

    dp_kw = 1.0
    max_rel_err = 0.0

    for i in range(env.n_act):
        p_vec = np.zeros(env.n_act, dtype=np.float64)
        q_vec = np.zeros(env.n_act, dtype=np.float64)
        p_vec[i] = dp_kw
        wrapper.set_der_injections(p_vec, q_vec)
        dss.Solution.Solve()
        v_pert = wrapper.extract_measurements()["v_mag_u"]

        pm = wrapper.phase_mask_u[i] > 0.5
        dv_dss = v_pert[i, pm] - v_base[i, pm]
        dv_lin = cache.s_p_act[i, pm] * dp_kw

        denom = np.maximum(1e-12, np.linalg.norm(dv_dss))
        rel_err = float(np.linalg.norm(dv_lin - dv_dss) / denom)
        max_rel_err = max(max_rel_err, rel_err)
        assert rel_err < 0.03, (
            f"[{grid_name}] DER {i} ({wrapper.act_buses[i]}): rel_err={rel_err:.4%}, "
            f"dv_lin={dv_lin}, dv_dss={dv_dss}"
        )

    wrapper.set_der_injections(np.zeros(env.n_act), np.zeros(env.n_act))
    assert max_rel_err < 0.03


def test_shield_2d_exactness() -> None:
    """3. 1,000 random feasible / boundary / infeasible 2D problems: err < 1e-6 & mean latency < 20 us."""
    rng = np.random.default_rng(2026)
    n_cases = 1000
    cases = []

    for idx in range(n_cases):
        s_max = float(rng.uniform(80.0, 500.0))
        p_min = float(rng.uniform(-0.95 * s_max, 0.1 * s_max))
        p_max = float(rng.uniform(max(p_min + 5.0, 0.0), 0.98 * s_max))
        p_pi = float(rng.uniform(p_min, p_max))
        q_lim = float(np.sqrt(max(0.0, s_max * s_max - p_pi * p_pi)))
        q_pi = float(rng.uniform(-q_lim, q_lim))

        # 1-phase (m=2), 2-phase (m=4), or asymmetric 3-phase (m=6) voltage lines
        n_ph = int(rng.choice([1, 2, 3], p=[0.2, 0.2, 0.6]))
        sp = rng.uniform(3e-5, 2.5e-4, size=n_ph)
        sq = rng.uniform(4e-5, 3.5e-4, size=n_ph)
        a_v = np.concatenate([sp, -sp])
        b_v = np.concatenate([sq, -sq])

        mode = idx % 4
        if mode == 0:
            # Strictly feasible interior
            v0 = rng.uniform(0.99, 1.01, size=n_ph)
        elif mode in (1, 2):
            # Active single-line or multi-line/circle boundary intersection
            v0 = rng.uniform(1.032, 1.049, size=n_ph)
            p_pi = p_max
            q_pi = float(np.sqrt(max(0.0, s_max * s_max - p_pi * p_pi)))
        else:
            # Strictly infeasible fallback (voltage already severely high even at full absorption)
            v0 = rng.uniform(1.085, 1.12, size=n_ph)

        c_v = np.concatenate([1.048 - v0, v0 - 0.952])
        cases.append((p_pi, q_pi, p_min, p_max, s_max, a_v, b_v, c_v))

    # 1. Verify exact numerical agreement against CVXPY CLARABEL across all 1,000 instances
    max_dist = 0.0
    max_xi_err = 0.0
    for c_idx, (p_pi, q_pi, p_min, p_max, s_max, a_v, b_v, c_v) in enumerate(cases):
        ps, qs, xi = solve_local_vvw_shield_2d(p_pi, q_pi, p_min, p_max, s_max, a_v, b_v, c_v)
        pr, qr, xi_ref = _solve_cvxpy_reference(p_pi, q_pi, p_min, p_max, s_max, a_v, b_v, c_v)
        dist = float(np.hypot(ps - pr, qs - qr))
        xi_err = abs(xi - xi_ref)
        max_dist = max(max_dist, dist)
        max_xi_err = max(max_xi_err, xi_err)
        assert dist < 1e-6, (
            f"Case {c_idx} (mode={c_idx%4}): dist={dist:.3e}, analytic=({ps:.6f},{qs:.6f},xi={xi:.6e}), "
            f"cvxpy=({pr:.6f},{qr:.6f},xi={xi_ref:.6e})"
        )
        assert xi_err < 1e-6

    # 2. Benchmark pure closed-form solver latency (warm cache -> 1,000 solves)
    solve_local_vvw_shield_2d(*cases[0])
    t0 = time.perf_counter()
    for args in cases:
        solve_local_vvw_shield_2d(*args)
    elapsed_us_per_call = ((time.perf_counter() - t0) * 1e6) / float(n_cases)
    print(f"\n[Shield Benchmark] max_dist={max_dist:.3e}, avg_latency={elapsed_us_per_call:.2f} us/call")
    assert elapsed_us_per_call < 20.0, f"Shield too slow: {elapsed_us_per_call:.2f} us >= 20 us"


def test_estep_descent_direction() -> None:
    """4. Verify ||d_i^*||_2 <= 1, <d_i^*, u_hat_b> >= lambda_i, and strict L_safe descent."""
    torch.manual_seed(42)
    env = ActiveDistributionNetworkEnv({"grid_name": "ieee33_unbalanced"})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = PGDVMARLAgent(
        n_act=env.n_act,
        n_u=env.n_u,
        act_idx=env.act_idx,
        mon_idx=env.mon_idx,
        cfg={"delta_band": 0.10, "alpha_cvar": 0.95},
        device=device,
    )

    # Shift safety critic head bias positively so states actively enter sigma_i >= 0.5 zone
    with torch.no_grad():
        agent.critic_h.z1_net.node_head[-1].bias.fill_(0.05)
        agent.critic_h.z2_net.node_head[-1].bias.fill_(0.05)

    obs0 = env.reset(seed=7)
    bsz = 16
    state = torch.as_tensor(obs0["state_critic"], device=device).unsqueeze(0).repeat(bsz, 1, 1)
    state = state + 0.15 * torch.randn_like(state)
    z_edge = torch.as_tensor(obs0["z_edge"], device=device).unsqueeze(0).repeat(bsz, 1, 1, 1)
    coup_mask = torch.as_tensor(obs0["coup_mask"], device=device).unsqueeze(0).repeat(bsz, 1, 1)
    node_mask = torch.ones((bsz, env.n_u), dtype=torch.float32, device=device)
    act_mask = node_mask[:, : env.n_act]

    a_raw = (0.4 * torch.randn((bsz, env.n_act, 2), device=device)).clamp(-0.85, 0.85)
    a_leaf = a_raw.detach().requires_grad_(True)

    q_sum = agent.critic_r.q1(state, a_leaf, z_edge, node_mask).sum()
    u_r = torch.autograd.grad(q_sum, a_leaf)[0]

    l_safe_before, b_cvar = agent.compute_safety_potential_and_cvar(state, a_leaf, z_edge, node_mask)
    u_b = -torch.autograd.grad(l_safe_before, a_leaf)[0]

    # Force strong opposition u_r = -50 * u_b on half the batch to test worst-case economic conflict
    u_r_conflict = u_r.clone()
    u_r_conflict[: bsz // 2] = -50.0 * u_b[: bsz // 2]

    d_star, sigma_loc, lam_i, _ = compute_smooth_estep_direction(
        u_r=u_r_conflict.detach(),
        u_b=u_b.detach(),
        b_cvar=b_cvar.detach(),
        coup_mask=coup_mask,
        act_mask=act_mask,
        delta_band=agent.delta_band,
    )

    norms_d = torch.linalg.vector_norm(d_star, ord=2, dim=-1)
    assert float(norms_d.max().item()) <= 1.0 + 1e-6

    norm_b = torch.linalg.vector_norm(u_b.detach(), ord=2, dim=-1)
    u_hat_b = torch.where(
        norm_b.unsqueeze(-1) > 1e-12,
        u_b.detach() / norm_b.unsqueeze(-1).clamp(min=1e-12),
        torch.zeros_like(u_b),
    )
    active_mask = (sigma_loc >= 0.5) & (norm_b > 1e-5)
    assert int(active_mask.sum().item()) > 0, "Expected active sigma_i >= 0.5 agents in test batch"

    inner_prod = (d_star * u_hat_b).sum(dim=-1)
    diff = inner_prod[active_mask] - lam_i[active_mask]
    assert float(diff.min().item()) >= -1e-6, f"Violation of <d*, u_hat_b> >= lambda_i: min diff={diff.min().item()}"

    # Verify strict descent of actual Critic L_safe under small step size
    eps_step = 1e-3
    with torch.no_grad():
        a_stepped = torch.clamp(a_raw + eps_step * d_star, -1.0, 1.0)
        l_safe_after, _ = agent.compute_safety_potential_and_cvar(state, a_stepped, z_edge, node_mask)

    assert float(l_safe_after.item()) < float(l_safe_before.item()), (
        f"L_safe failed to descend: before={l_safe_before.item():.6f}, after={l_safe_after.item():.6f}"
    )


def test_buffer_action_alignment() -> None:
    """5. Trigger shield strongly for 10 steps -> buffer stores exact raw `a_pi`, and safe point h_j < 0."""
    # Part A: Nominal safe operating point check -> all h_j < 0
    env_nom = ActiveDistributionNetworkEnv(
        {"grid_name": "ieee33_unbalanced", "load_scale": 0.45, "pv_scale": 0.0, "ev_scale": 0.0}
    )
    env_nom.reset(seed=100)
    # Neutral zero DER injection at light load -> voltages ~ [0.985, 1.020], VUF < 0.5%, theta_hs < 75 C
    zero_act = np.zeros((env_nom.n_act, 2), dtype=np.float32)
    _, _, h_nom, term, _, info_nom = env_nom.step(zero_act)
    assert not term
    assert info_nom["mean_shield_res"] < 1e-8
    assert np.all(h_nom < 0.0), f"Expected all nominal safe hazards h_j < 0, got max={np.max(h_nom)} ({h_nom})"

    # Part B: High-PV clear-sky midday overvoltage forcing strong shield intervention for 10 steps
    env = ActiveDistributionNetworkEnv(
        {
            "grid_name": "ieee33_unbalanced",
            "stress_mode": "clear_sky",
            "load_scale": 0.30,
            "pv_scale": 2.4,
            "ev_scale": 0.0,
            "eps_sh": 0.015,
        }
    )
    obs = env.reset(seed=2026)
    # Advance to solar noon (step 46 ~ 11:30 AM) with zero reactive injection
    neutral = np.stack([np.full(env.n_act, -1.0), np.zeros(env.n_act)], axis=-1).astype(np.float32)
    for _ in range(46):
        obs, _, _, _, _, _ = env.step(neutral)

    buf = GraphReplayBuffer(
        capacity=128,
        n_act=env.n_act,
        n_u=env.n_u,
        n_mon=env.n_mon,
        topo_caches=env.topo_caches,
        device="cpu",
    )

    sent_raw_actions = []
    triggered_steps = 0
    rng = np.random.default_rng(99)
    for step_k in range(10):
        # Command aggressive full active + capacitive reactive injection to strongly violate 1.048 p.u.
        a_pi = rng.uniform(0.85, 1.0, size=(env.n_act, 2)).astype(np.float32)
        sent_raw_actions.append(a_pi.copy())
        next_obs, rew, haz, term, _, info = env.step(a_pi)
        if info["mean_shield_res"] > 1e-3:
            triggered_steps += 1
        buf.add(obs, a_pi, rew, haz, next_obs, term)
        obs = next_obs

    assert triggered_steps == 10, f"Expected shield to trigger on all 10 steps, triggered on {triggered_steps}"

    batch = buf.get_by_indices(np.arange(10))
    stored_actions = batch["actions_pi"].numpy()
    expected_actions = np.stack(sent_raw_actions, axis=0)
    assert np.max(np.abs(stored_actions - expected_actions)) == 0.0
