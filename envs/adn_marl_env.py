"""Unified Multi-Agent Active Distribution Network RL Environment (ADN-MARL).

Implements:
  - Standard 1-Solve discrete control timing (dt = 15 min, H = 96 steps)
  - Heterogeneous DER 2D mapping + local 2D exact Volt-VAR-Watt projection shield
  - Dimensionless instantaneous hazard h_j(s_t, a_{pi,t}) with STRICTLY ADDITIVE shield residual
  - AC-OPF aligned economic objective reward r_t
  - Strict tensor shape contracts (Section 6.1):
      obs_actor:    [N_act, 23]
      local_adj:    [N_act, N_act]
      actor_edge:   [N_act, N_act, 18]
      state_critic: [N_U, 20]
      z_edge:       [N_U, N_U, 18]
      node_mask:    [N_U]
"""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .circuits.circuit_builder import ensure_ieee123_dss, ensure_ieee33_unbalanced_dss
from .circuits.ieee_eu_lv_setup import ensure_ieee_eu_lv_dss
from .dss_wrapper import OpenDSSWrapper, TopologyScenario
from .kron_physics import TopologyPhysicsCache, build_topology_physics_cache
from .profiles import DailyScenarioProfiles, generate_daily_profiles
from .real_data_loader import sample_real_daily_profiles
from .thermal_bess import HeterogeneousDERBank, TransformerThermalConfig, TransformerThermalIntegrator
from ..shields.local_vvw_shield import LocalVVWShield


class ActiveDistributionNetworkEnv:
    """Three-phase unbalanced active distribution network MARL environment."""

    OBS_ACTOR_DIM = 23
    MSG_ACTOR_DIM = 6
    STATE_CRITIC_DIM = 20
    EDGE_PHYS_DIM = 18

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.grid_name: str = str(cfg.get("grid_name", "ieee33_unbalanced")).lower()
        self.horizon: int = int(cfg.get("horizon", 96))
        self.dt_min: float = float(cfg.get("dt_min", 15.0))
        self.dt_hours: float = self.dt_min / 60.0

        # Physical safety & shield hyperparameters
        self.v_min: float = float(cfg.get("v_min", 0.95))
        self.v_max: float = float(cfg.get("v_max", 1.05))
        self.dv_ref: float = float(cfg.get("dv_ref", 0.05))
        self.vuf_max: float = float(cfg.get("vuf_max", 0.02))
        self.eps_sh: float = float(cfg.get("eps_sh", 0.002))
        self.c_sh: float = float(cfg.get("c_sh", 0.5))
        self.c_inf: float = float(cfg.get("c_inf", 2.0))
        self.enable_shield: bool = bool(cfg.get("enable_shield", True))

        # Graph & coupling hyperparameters
        self.k_hop: int = int(cfg.get("k_hop", 2))
        self.tau_z: float = float(cfg.get("tau_z", 0.05))
        self.z_noise_scale: float = float(cfg.get("z_noise_scale", 0.0))

        # Cyber-physical packet-drop & AMI sensor noise (default 0.0 -> bit-exact nominal)
        self.comm_drop_prob: float = float(cfg.get("comm_drop_prob", 0.0))
        self.obs_noise_pu: float = float(cfg.get("obs_noise_pu", 0.0))

        # Economic reward coefficients (AC-OPF aligned)
        self.c_loss: float = float(cfg.get("c_loss", 0.0))
        self.c_curt: float = float(cfg.get("c_curt", 0.04))
        self.c_deg: float = float(cfg.get("c_deg", 0.015))
        self.c_scale: float = float(cfg.get("c_scale", 100.0))
        self.use_tou: bool = bool(cfg.get("use_tou", True))

        # Scenario controls
        self.stress_mode: str = str(cfg.get("stress_mode", "viability_trap"))
        self.pv_scale: float = float(cfg.get("pv_scale", 1.0))
        self.ev_scale: float = float(cfg.get("ev_scale", 1.0))
        self.load_scale: float = float(cfg.get("load_scale", 1.0))
        self.real_data_path: str = str(cfg.get("real_data_path", ""))
        self.real_data_split: str = str(cfg.get("real_data_split", "train"))
        self.s_base_kva: float = float(cfg.get("s_base_kva", 1000.0))
        self.ev_base_kw: Optional[float] = (
            float(cfg["ev_base_kw"]) if cfg.get("ev_base_kw") is not None else None
        )

        # Build / locate OpenDSS circuit and default feeder layout
        base_circuit_root = cfg.get(
            "circuit_root",
            os.path.join(os.path.dirname(__file__), "circuits"),
        )
        grid_spec = self._build_grid_specification(base_circuit_root, cfg)

        self.wrapper = OpenDSSWrapper(
            master_dss_path=grid_spec["master_dss"],
            slack_bus=grid_spec["slack_bus"],
            tr_mon_bus=grid_spec["tr_mon_bus"],
            act_buses=grid_spec["act_buses"],
            extra_mon_buses=grid_spec["extra_mon_buses"],
            monitored_branches=grid_spec["monitored_branches"],
            topologies=grid_spec["topologies"],
        )

        self.n_act = self.wrapper.n_act
        self.n_u = self.wrapper.n_u
        self.n_mon = self.wrapper.n_mon
        self.act_idx = self.wrapper.act_idx
        self.mon_idx = self.wrapper.mon_idx
        self.tr_u_idx = self.wrapper.tr_u_idx

        # Heterogeneous DER & BESS bank
        self.der_bank = HeterogeneousDERBank(
            der_types=grid_spec["der_types"],
            s_inv_max_kva=grid_spec["s_inv_max_kva"],
            p_pv_peak_kw=grid_spec["p_pv_peak_kw"],
            e_bess_cap_kwh=grid_spec["e_bess_cap_kwh"],
            p_bess_ch_max_kw=grid_spec["p_bess_rat_kw"],
            p_bess_dis_max_kw=grid_spec["p_bess_rat_kw"],
            eta_ch=float(cfg.get("eta_ch", 0.95)),
            eta_dis=float(cfg.get("eta_dis", 0.95)),
            soc_min=float(cfg.get("soc_min", 0.10)),
            soc_max=float(cfg.get("soc_max", 0.90)),
            dt_hours=self.dt_hours,
        )

        # IEEE C57.91 Substation Transformer Hot-Spot Thermal Integrator
        tr_cfg = TransformerThermalConfig(
            s_rated_kva=float(grid_spec["s_tr_rated_kva"]),
            dt_min=self.dt_min,
            substeps=15,
        )
        self.thermal = TransformerThermalIntegrator(tr_cfg)
        self.s_ref_kva = float(np.mean(self.der_bank.s_max))

        # Precompute topology physics cache {topo_id -> TopologyPhysicsCache}
        self._noise_rng = np.random.default_rng(int(cfg.get("z_noise_seed", 2026)))
        self.topo_caches: Dict[int, TopologyPhysicsCache] = {}
        for tid in self.wrapper.topologies.keys():
            self.topo_caches[tid] = build_topology_physics_cache(
                self.wrapper,
                topo_id=tid,
                k_hop=self.k_hop,
                tau_z=self.tau_z,
                s_base_kva=self.s_base_kva,
                z_noise_scale=self.z_noise_scale,
                rng=self._noise_rng,
            )
        # Restore nominal topology after precomputation
        self.wrapper.apply_topology(0)

        nom_cache = self.topo_caches[0]
        self.shield = LocalVVWShield(
            s_p=nom_cache.s_p_act,
            s_q=nom_cache.s_q_act,
            phase_mask_act=self.wrapper.phase_mask_u[: self.n_act],
            v_min=self.v_min,
            v_max=self.v_max,
            eps_sh=self.eps_sh,
            dv_ref=self.dv_ref,
        )

        # Runtime state buffers
        self._rng = np.random.default_rng(0)
        self.t_step: int = 0
        self.current_topo_id: int = 0
        self.node_mask_u = np.ones(self.n_u, dtype=np.float32)
        self.profiles: Optional[DailyScenarioProfiles] = None
        self.p_net_hist = deque(maxlen=4)
        self.last_meas: Dict[str, np.ndarray] = {}
        self.p_load_u = np.zeros(self.n_u, dtype=np.float64)
        self.q_load_u = np.zeros(self.n_u, dtype=np.float64)
        self.p_net_prev_act = np.zeros(self.n_act, dtype=np.float64)
        self.q_net_prev_act = np.zeros(self.n_act, dtype=np.float64)
        self.p_safe_prev_act = np.zeros(self.n_act, dtype=np.float64)
        self.last_h_phys_u = np.full(self.n_u, -0.8, dtype=np.float64)

        # Track whether each U entity has at least one assigned monitored thermal branch
        self._has_mon_branch = np.zeros(self.n_u, dtype=bool)
        for _, u_idx, _ in self.wrapper.mon_branches:
            self._has_mon_branch[u_idx] = True

    def _build_grid_specification(self, circuit_root: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Return canonical feeder configuration for `ieee33_unbalanced`, `ieee123`, or `ieee_eu_lv`."""
        bess_dur = float(cfg.get("bess_duration_h", 2.0))
        if "eu_lv" in self.grid_name:
            cdir = os.path.join(circuit_root, "ieee_eu_lv")
            master_dss, cust_buses = ensure_ieee_eu_lv_dss(
                cdir,
                base_load_kw=float(cfg.get("eu_lv_base_load_kw", 7.0)),
                vsource_pu=float(cfg.get("eu_lv_vsource_pu", 1.005)),
            )
            # 36 evenly distributed controllable customer DERs + 19 monitored customer buses + 0_tr => N_U = 56
            # Kron-reduces all 906 buses down to exact 56-node electrical coupling graph!
            n_cust = len(cust_buses)
            act_pos = set(np.linspace(0, n_cust - 1, 36).round().astype(int).tolist())
            # Guarantee exact 36 unique controllable DERs
            for idx in range(n_cust):
                if len(act_pos) >= 36:
                    break
                act_pos.add(idx)
            act_buses = [cust_buses[i] for i in sorted(act_pos)]
            extra_mon = [cust_buses[i] for i in range(n_cust) if i not in act_pos]
            # Realistic residential UK/EU single-phase rooftop systems (~5 kW PV, 3.5 kW / 7 kWh home BESS)
            # Heterogeneous types: 14 PV-only (0), 6 BESS-only (1), 16 PV+BESS (2)
            pattern = [2, 0, 0, 2, 1, 0, 2, 0, 2, 0, 1, 2, 0, 2, 0, 2, 0, 1]
            der_types = np.array((pattern * 2)[: len(act_buses)], dtype=np.int64)
            pv_unit = float(cfg.get("eu_lv_pv_peak_kw", 5.0))
            bess_unit = float(cfg.get("eu_lv_bess_kw", 3.5))
            p_pv_peak = np.where(der_types != 1, pv_unit, 0.0)
            p_bess_rat = np.where(der_types != 0, bess_unit, 0.0)
            e_bess_cap = p_bess_rat * bess_dur
            s_inv_max = np.full(len(act_buses), max(pv_unit, bess_unit) * 1.25, dtype=np.float64)
            return {
                "master_dss": master_dss,
                "slack_bus": "sourcebus",
                "tr_mon_bus": "1",
                "act_buses": act_buses,
                "extra_mon_buses": extra_mon,
                "monitored_branches": [("Line.LINE1", "0_tr")],
                "topologies": [TopologyScenario(0, "nominal", open_lines=[], closed_ties=[])],
                "der_types": der_types,
                "s_inv_max_kva": s_inv_max,
                "p_pv_peak_kw": p_pv_peak,
                "e_bess_cap_kwh": e_bess_cap,
                "p_bess_rat_kw": p_bess_rat,
                "s_tr_rated_kva": float(cfg.get("s_tr_rated_kva", 800.0)),
            }
        if "ieee123" in self.grid_name:
            cdir = os.path.join(circuit_root, "ieee123")
            master_dss = ensure_ieee123_dss(cdir)
            # 24 heterogeneous DERs distributed across 3-phase trunks, 2-phase & 1-phase laterals, and 0.48 kV bus610
            act_buses = [
                "bus7", "bus13", "bus18", "bus21", "bus25", "bus29",
                "bus35", "bus42", "bus48", "bus51", "bus54", "bus60",
                "bus65", "bus610", "bus72", "bus78", "bus83", "bus87",
                "bus95", "bus100", "bus104", "bus108", "bus20", "bus113",
            ]
            # Heterogeneous types: 0=PV, 1=BESS, 2=PV+BESS (~95% PV penetration + ~38% 2h BESS on 4.16 kV)
            der_types = np.array(
                [0, 2, 0, 1, 2, 0, 2, 0, 1, 2, 0, 2, 0, 1, 2, 0, 2, 0, 1, 2, 0, 2, 0, 0],
                dtype=np.int64,
            )
            p_pv_peak = np.where(der_types != 1, 130.0, 0.0)
            # Single-phase lateral DERs (bus20, bus113) & 0.48 kV secondary (bus610, idx 13)
            p_pv_peak[-2:] = 45.0
            p_bess_rat = np.where(der_types != 0, 85.0, 0.0)
            p_bess_rat[13] = 55.0  # 0.48 kV bus610 behind 300 kVA XFM1
            e_bess_cap = p_bess_rat * bess_dur  # configurable BESS duration (default 2h)
            s_inv_max = np.maximum(p_pv_peak, p_bess_rat) * 1.10
            s_inv_max = np.where(der_types == 2, (p_pv_peak + 0.45 * p_bess_rat) * 1.05, s_inv_max)

            extra_mon = ["bus150", "bus30", "bus66", "bus85", "bus114", "bus450", "bus33", "bus71"]
            mon_branches = [
                ("Line.L_bus150_bus1", "0_tr"),
                ("Line.L_bus8_bus13", "bus13"),
                ("Line.L_bus13_bus18", "bus18"),
                ("Line.L_bus54_bus57", "bus60"),
                ("Line.L_bus67_bus72", "bus72"),
            ]
            topologies = [
                TopologyScenario(0, "nominal", open_lines=[], closed_ties=[]),
                TopologyScenario(1, "n1_line_18_21", open_lines=["L_bus18_bus21"], closed_ties=["tie2"]),
                TopologyScenario(2, "n1_line_57_60", open_lines=["L_bus57_bus60"], closed_ties=["tie1"]),
                TopologyScenario(3, "n1_line_76_86", open_lines=["L_bus76_bus86"], closed_ties=["tie3"]),
            ]
            return {
                "master_dss": master_dss,
                "slack_bus": "sourcebus",
                "tr_mon_bus": "bus150",
                "act_buses": act_buses,
                "extra_mon_buses": extra_mon,
                "monitored_branches": mon_branches,
                "topologies": topologies,
                "der_types": der_types,
                "s_inv_max_kva": s_inv_max,
                "p_pv_peak_kw": p_pv_peak,
                "e_bess_cap_kwh": e_bess_cap,
                "p_bess_rat_kw": p_bess_rat,
                "s_tr_rated_kva": float(cfg.get("s_tr_rated_kva", 4200.0)),
            }

        # Default: 3-phase unbalanced IEEE 33-bus benchmark
        cdir = os.path.join(circuit_root, "ieee33_unbalanced")
        master_dss = ensure_ieee33_unbalanced_dss(cdir)
        # 12 heterogeneous controllable DERs (includes 2-phase bus22 & 1-phase bus25!)
        act_buses = [
            "bus6", "bus9", "bus12", "bus15", "bus18", "bus20",
            "bus22", "bus24", "bus25", "bus28", "bus30", "bus33",
        ]
        der_types = np.array([2, 0, 1, 2, 0, 0, 0, 2, 0, 1, 2, 2], dtype=np.int64)
        p_pv_peak = np.array([360, 320, 0, 340, 380, 240, 180, 420, 130, 0, 400, 360], dtype=np.float64)
        p_bess_rat = np.array([200, 0, 180, 180, 0, 0, 0, 240, 0, 180, 240, 200], dtype=np.float64)
        e_bess_cap = p_bess_rat * bess_dur  # configurable BESS duration (default 2h)
        s_inv_max = np.array([420, 350, 200, 380, 420, 265, 200, 480, 145, 200, 460, 400], dtype=np.float64)

        extra_mon = ["bus1", "bus2", "bus8", "bus14", "bus17", "bus21", "bus26", "bus31", "bus32"]
        mon_branches = [
            ("Line.L_1_2", "0_tr"),
            ("Line.L_5_6", "bus6"),
            ("Line.L_3_23", "bus24"),
            ("Line.L_6_26", "bus26"),
        ]
        topologies = [
            TopologyScenario(0, "nominal", open_lines=[], closed_ties=[]),
            TopologyScenario(1, "n1_line_7_8", open_lines=["L_7_8"], closed_ties=["tie1"]),
            TopologyScenario(2, "n1_line_12_13", open_lines=["L_12_13"], closed_ties=["tie2"]),
            TopologyScenario(3, "n1_line_27_28", open_lines=["L_27_28"], closed_ties=["tie5"]),
        ]
        return {
            "master_dss": master_dss,
            "slack_bus": "sourcebus",
            "tr_mon_bus": "bus1",
            "act_buses": act_buses,
            "extra_mon_buses": extra_mon,
            "monitored_branches": mon_branches,
            "topologies": topologies,
            "der_types": der_types,
            "s_inv_max_kva": s_inv_max,
            "p_pv_peak_kw": p_pv_peak,
            "e_bess_cap_kwh": e_bess_cap,
            "p_bess_rat_kw": p_bess_rat,
            "s_tr_rated_kva": float(cfg.get("s_tr_rated_kva", 3800.0)),
        }

    def set_plug_and_play_mask(self, active_der_mask: np.ndarray) -> None:
        """Online DER plug-and-play (Section 4): enable/disable subset of controllable nodes."""
        mask = np.asarray(active_der_mask, dtype=np.float32)
        if mask.shape != (self.n_act,):
            raise ValueError(f"Expected active_der_mask shape ({self.n_act},), got {mask.shape}")
        self.node_mask_u[: self.n_act] = (mask > 0.5).astype(np.float32)

    def _build_bus_load_dict(self, step_idx: int) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        assert self.profiles is not None
        lm = self.profiles.load_mult[step_idx]
        ev = self.profiles.ev_kw[step_idx]
        mult_dict: Dict[str, np.ndarray] = {}
        ev_dict: Dict[str, float] = {}
        for idx, bname in enumerate(self.wrapper.all_buses):
            mult_dict[bname] = np.stack([lm[idx], lm[idx]], axis=-1)  # [3, 2] for (P, Q)
            if ev[idx] > 1e-6:
                ev_dict[bname] = float(ev[idx])
        return mult_dict, ev_dict

    def _compute_physical_hazards(self, meas: Dict[str, np.ndarray], h_tr: float) -> np.ndarray:
        """Compute dimensionless h_{j,t}^{phys} for all j in V_mon (length N_U).

        Exact Section 1.4 normalization:
          - Safety boundary strictly at 0
          - Nominal ideal operating point at -1
          - Violation > 0
        """
        if not bool(meas["converged"]):
            return np.full(self.n_u, 5.0, dtype=np.float64)

        v_mag = meas["v_mag_u"]        # [N_U, 3]
        vuf = meas["vuf_u"]            # [N_U], -inf on non-3-phase
        h_curr = meas["h_curr_u"]      # [N_U]
        pm = self.wrapper.phase_mask_u > 0.5

        h_phys = np.full(self.n_u, -1.0, dtype=np.float64)
        for j in range(self.n_u):
            if j == self.tr_u_idx:
                h_i = float(h_curr[j]) if self._has_mon_branch[j] else -np.inf
                h_phys[j] = max(float(h_tr), h_i)
            else:
                active_v = v_mag[j, pm[j]]
                h_v = float(np.max((np.abs(active_v - 1.0) - self.dv_ref) / self.dv_ref))
                h_vuf = float((vuf[j] - self.vuf_max) / self.vuf_max) if np.isfinite(vuf[j]) else -np.inf
                h_i = float(h_curr[j]) if self._has_mon_branch[j] else -np.inf
                h_phys[j] = max(h_v, h_vuf, h_i)

        return h_phys

    def _get_current_pv_avail(self, step_idx: int) -> np.ndarray:
        assert self.profiles is not None
        irrad = self.profiles.pv_irrad[min(step_idx, self.horizon - 1)]
        return irrad * self.der_bank.p_pv_peak * self.node_mask_u[: self.n_act]

    def _construct_obs_and_state(self) -> Dict[str, np.ndarray]:
        """Construct strictly typed tensors adhering to Section 2.2 & Section 6.1."""
        cache = self.topo_caches[self.current_topo_id]
        t_clamped = min(self.t_step, self.horizon - 1)
        p_pv_av = self._get_current_pv_avail(t_clamped)
        act_mask = self.node_mask_u[: self.n_act] > 0.5
        p_min, p_max, _, _ = self.der_bank.compute_power_bounds(p_pv_av, active_mask=act_mask)

        v_prev = self.last_meas["v_mag_u"]  # [N_U, 3]
        vuf_prev = self.last_meas["vuf_u"]
        h_curr_prev = self.last_meas["h_curr_u"]
        pm_u = self.wrapper.phase_mask_u  # [N_U, 3]

        ang = 2.0 * np.pi * float(self.t_step) / float(self.horizon)
        sin_t, cos_t = float(np.sin(ang)), float(np.cos(ang))
        rho_tr = float(self.thermal.theta_hs / self.thermal.cfg.theta_max)
        p_sub_norm = float(self.last_meas["p_sub_kw"]) / max(1.0, self.thermal.cfg.s_rated_kva)

        # 1. Actor local features: [N_act, 23]
        obs_actor = np.zeros((self.n_act, self.OBS_ACTOR_DIM), dtype=np.float32)
        s_max = np.maximum(1.0, self.der_bank.s_max)
        pm_act = pm_u[: self.n_act]
        v_dev_act = ((v_prev[: self.n_act] - 1.0) / self.dv_ref) * pm_act

        hist_arr = np.stack(list(self.p_net_hist), axis=-1)  # [N_act, 4]
        soc_norm = np.where(self.der_bank.has_bess, 2.0 * self.der_bank.soc - 1.0, 0.0)

        obs_actor[:, 0:3] = v_dev_act
        obs_actor[:, 3:6] = pm_act
        obs_actor[:, 6] = self.p_load_u[: self.n_act] / s_max
        obs_actor[:, 7] = self.q_load_u[: self.n_act] / s_max
        obs_actor[:, 8] = p_pv_av / s_max
        obs_actor[:, 9:13] = hist_arr / s_max[:, None]
        obs_actor[:, 13] = soc_norm
        obs_actor[:, 14] = p_min / s_max
        obs_actor[:, 15] = p_max / s_max
        obs_actor[:, 16:19] = self.der_bank.type_onehot
        obs_actor[:, 19] = sin_t
        obs_actor[:, 20] = cos_t
        obs_actor[:, 21] = 2.0 * rho_tr - 1.0
        obs_actor[:, 22] = np.clip(p_sub_norm, -2.0, 2.0)
        if self.obs_noise_pu > 0.0:
            v_noise = (self._rng.normal(0.0, self.obs_noise_pu, size=(self.n_act, 3)) / self.dv_ref) * pm_act
            obs_actor[:, 0:3] = obs_actor[:, 0:3] + v_noise.astype(np.float32)
            pq_jitter = 1.0 + self._rng.normal(
                0.0, 0.02 * (self.obs_noise_pu / 0.003), size=(self.n_act, 3)
            )
            obs_actor[:, 6:9] = obs_actor[:, 6:9] * pq_jitter.astype(np.float32)
        obs_actor *= self.node_mask_u[: self.n_act, None]

        # 2. Critic global node state features: [N_U, 20]
        state_critic = np.zeros((self.n_u, self.STATE_CRITIC_DIM), dtype=np.float32)
        v_dev_u = ((v_prev - 1.0) / self.dv_ref) * pm_u
        vuf_norm = np.where(np.isfinite(vuf_prev), (vuf_prev - self.vuf_max) / self.vuf_max, -1.0)
        h_i_norm = np.where(self._has_mon_branch, np.clip(h_curr_prev, -1.0, 3.0), -1.0)

        state_critic[:, 0:3] = v_dev_u
        state_critic[:, 3:6] = pm_u
        state_critic[:, 6] = np.clip(vuf_norm, -1.0, 3.0)
        state_critic[:, 7] = h_i_norm
        state_critic[:, 8] = self.p_load_u / self.s_ref_kva
        state_critic[:, 9] = self.q_load_u / self.s_ref_kva
        state_critic[: self.n_act, 10] = p_pv_av / s_max
        state_critic[: self.n_act, 11] = soc_norm
        state_critic[: self.n_act, 12] = p_min / s_max
        state_critic[: self.n_act, 13] = p_max / s_max
        state_critic[:, 14] = float(self.thermal.theta_oil / self.thermal.cfg.theta_max) * 2.0 - 1.0
        state_critic[:, 15] = 2.0 * rho_tr - 1.0
        state_critic[:, 16] = sin_t
        state_critic[:, 17] = cos_t
        state_critic[: self.n_act, 18] = 1.0  # is_act flag
        state_critic[self.tr_u_idx, 19] = 1.0  # is_tr flag
        state_critic *= self.node_mask_u[:, None]

        local_adj_out = cache.local_adj.copy()
        if self.comm_drop_prob > 0.0:
            keep = (self._rng.random(local_adj_out.shape) >= self.comm_drop_prob).astype(np.float32)
            np.fill_diagonal(keep, 1.0)
            local_adj_out = local_adj_out * keep

        return {
            "obs_actor": obs_actor,
            "local_adj": local_adj_out,
            "actor_edge": cache.actor_edge_phys.copy(),
            "state_critic": state_critic,
            "z_edge": cache.z_edge_phys.copy(),
            "coup_mask": cache.coup_mask.copy(),
            "node_mask": self.node_mask_u.copy(),
            "topo_id": np.array(self.current_topo_id, dtype=np.int64),
        }

    def reset(
        self,
        seed: Optional[int] = None,
        topo_id: int = 0,
        active_der_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Reset daily 96-step episode deterministically WITHOUT OpenDSS re-compilation."""
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))

        self.t_step = 0
        self.current_topo_id = int(topo_id)
        if active_der_mask is not None:
            self.set_plug_and_play_mask(active_der_mask)
        else:
            self.node_mask_u[:] = 1.0

        cache = self.topo_caches[self.current_topo_id]
        self.shield.update_sensitivities(
            s_p=cache.s_p_act,
            s_q=cache.s_q_act,
            phase_mask_act=self.wrapper.phase_mask_u[: self.n_act],
        )

        if self.real_data_path:
            self.profiles = sample_real_daily_profiles(
                npz_path=self.real_data_path,
                split=self.real_data_split,
                rng=self._rng,
                n_buses=len(self.wrapper.all_buses),
                n_act=self.n_act,
                horizon=self.horizon,
                pv_scale=self.pv_scale,
                ev_scale=self.ev_scale,
                load_scale=self.load_scale,
                ev_base_kw=self.ev_base_kw,
            )
        else:
            self.profiles = generate_daily_profiles(
                rng=self._rng,
                n_buses=len(self.wrapper.all_buses),
                n_act=self.n_act,
                horizon=self.horizon,
                stress_mode=self.stress_mode,
                pv_scale=self.pv_scale,
                ev_scale=self.ev_scale,
                load_scale=self.load_scale,
            )

        self.der_bank.reset(self.profiles.init_soc)

        # Pre-step t=0 baseline AC power flow (zero DER output, step 0 load) to initialize v_{-1}
        mult_0, _ = self._build_bus_load_dict(0)
        meas_0, p_l0, q_l0 = self.wrapper.reset_circuit_state(
            topo_id=self.current_topo_id,
            load_mult_per_bus_phase=mult_0,
        )
        # Apply step-0 EV if any and prepare step-0 load observations
        mult_0, ev_0 = self._build_bus_load_dict(0)
        self.p_load_u, self.q_load_u = self.wrapper.set_loads(
            load_mult_per_bus_phase=mult_0,
            ev_add_kw_per_bus=ev_0,
        )

        k_init = float(meas_0["s_tr_kva"]) / max(1.0, self.thermal.cfg.s_rated_kva)
        _, _ = self.thermal.reset(theta_oil_init=self.profiles.init_theta_oil, k_init=k_init)

        self.last_meas = meas_0
        self.p_net_prev_act = -p_l0[: self.n_act]
        self.q_net_prev_act = -q_l0[: self.n_act]
        self.p_safe_prev_act.fill(0.0)
        self.p_net_hist.clear()
        for _ in range(4):
            self.p_net_hist.append(self.p_net_prev_act.copy())

        h_tr_0 = (self.thermal.theta_hs - self.thermal.cfg.theta_max) / (
            self.thermal.cfg.theta_max - self.thermal.cfg.theta_nom
        )
        self.last_h_phys_u = self._compute_physical_hazards(meas_0, h_tr_0)

        return self._construct_obs_and_state()

    def step(
        self,
        action_raw_pi: np.ndarray,
    ) -> Tuple[Dict[str, np.ndarray], float, np.ndarray, bool, bool, Dict[str, Any]]:
        """Execute 1 discrete 15-minute control interval in OpenDSS.

        Args:
            action_raw_pi: [N_act, 2] normalized raw policy actions in [-1, 1]^2.

        Returns:
            next_obs_dict, reward_t, h_vec [N_mon], terminated, truncated, info
        """
        assert self.profiles is not None, "Call reset() before step()."
        a_pi = np.clip(np.asarray(action_raw_pi, dtype=np.float64), -1.0, 1.0)
        if a_pi.shape != (self.n_act, 2):
            raise ValueError(f"Expected action shape ({self.n_act}, 2), got {a_pi.shape}")

        act_mask = self.node_mask_u[: self.n_act] > 0.5
        p_pv_av = self._get_current_pv_avail(self.t_step)
        p_min, p_max, p_bess_min, p_bess_max = self.der_bank.compute_power_bounds(
            p_pv_av, active_mask=act_mask
        )

        # 1. Map normalized action -> physical (P_pi, Q_pi) in C_i
        p_pi, q_pi = self.der_bank.map_normalized_action(a_pi, p_min, p_max, active_mask=act_mask)

        # 2. Local 2D exact analytic Volt-VAR-Watt shield -> (P_safe, Q_safe)
        if self.enable_shield:
            p_safe, q_safe, shield_res, xi_infeas = self.shield.project_batch(
                p_pi=p_pi,
                q_pi=q_pi,
                p_min=p_min,
                p_max=p_max,
                s_max=self.der_bank.s_max,
                v_prev=self.last_meas["v_mag_u"][: self.n_act],
                p_load_curr=self.p_load_u[: self.n_act],
                q_load_curr=self.q_load_u[: self.n_act],
                p_net_prev=self.p_net_prev_act,
                q_net_prev=self.q_net_prev_act,
                active_mask=act_mask,
            )
        else:
            p_safe = p_pi.copy()
            q_safe = q_pi.copy()
            shield_res = np.zeros(self.n_act, dtype=np.float64)
            xi_infeas = np.zeros(self.n_act, dtype=np.float64)

        # 3. Apply step loads + safe DER injections and solve 1-step 3-phase AC power flow
        mult_t, ev_t = self._build_bus_load_dict(self.t_step)
        self.p_load_u, self.q_load_u = self.wrapper.set_loads(
            load_mult_per_bus_phase=mult_t,
            ev_add_kw_per_bus=ev_t,
        )
        self.wrapper.set_der_injections(p_safe, q_safe, active_mask=act_mask)
        meas_t = self.wrapper.solve_step()
        converged = bool(meas_t["converged"])

        # 4. Update inter-temporal BESS SoC and IEEE C57.91 transformer hot-spot dynamics
        p_pv_disp, p_bess_disp, soc_next = self.der_bank.split_and_step_soc(
            p_safe_total=p_safe,
            p_pv_avail_kw=p_pv_av,
            p_bess_min=p_bess_min,
            p_bess_max=p_bess_max,
            active_mask=act_mask,
        )
        theta_amb_t = float(self.profiles.theta_amb[self.t_step])
        _, theta_hs_t, h_tr_t = self.thermal.step(
            s_tr_kva=float(meas_t["s_tr_kva"]),
            theta_amb=theta_amb_t,
        )

        # 5. Dimensionless instantaneous hazard h_j(s_t, a_{pi,t}) (STRICTLY ADDITIVE shield residual!)
        h_phys_u = self._compute_physical_hazards(meas_t, h_tr_t)
        h_total_u = h_phys_u.copy()
        if converged:
            add_res = self.c_sh * shield_res + self.c_inf * xi_infeas
            h_total_u[: self.n_act] = h_total_u[: self.n_act] + add_res * self.node_mask_u[: self.n_act]

        h_mon = h_total_u[self.mon_idx].astype(np.float32)

        # 6. AC-OPF aligned economic reward r_t (Section 1.5)
        p_sub_kw = float(meas_t["p_sub_kw"])
        p_loss_kw = float(meas_t["p_loss_kw"])
        tou_t = float(self.profiles.tou_price[self.t_step]) if self.use_tou else 0.0
        pv_curt_kw = float(np.sum(np.maximum(0.0, p_pv_av - p_pv_disp)))
        bess_abs_kw = float(np.sum(np.abs(p_bess_disp)))

        energy_cost = tou_t * p_sub_kw * self.dt_hours
        loss_cost = self.c_loss * p_loss_kw * self.dt_hours
        curt_cost = self.c_curt * pv_curt_kw * self.dt_hours
        deg_cost = self.c_deg * bess_abs_kw * self.dt_hours
        total_step_cost = energy_cost + loss_cost + curt_cost + deg_cost
        if not converged:
            total_step_cost += 500.0
        reward_t = -float(total_step_cost) / self.c_scale

        # 7. Advance time & state history for t+1 observation
        self.last_meas = meas_t
        self.last_h_phys_u = h_phys_u
        self.p_net_prev_act = p_safe - self.p_load_u[: self.n_act]
        self.q_net_prev_act = q_safe - self.q_load_u[: self.n_act]
        self.p_safe_prev_act = p_safe.copy()
        self.p_net_hist.append(self.p_net_prev_act.copy())

        self.t_step += 1
        terminated = not converged
        truncated = (not terminated) and (self.t_step >= self.horizon)

        if not (terminated or truncated):
            mult_next, ev_next = self._build_bus_load_dict(self.t_step)
            self.p_load_u, self.q_load_u = self.wrapper.set_loads(
                load_mult_per_bus_phase=mult_next,
                ev_add_kw_per_bus=ev_next,
            )

        next_obs = self._construct_obs_and_state()

        # Diagnostic metrics for Section 4 evaluation
        pm_non_tr = self.wrapper.phase_mask_u[:-1] > 0.5
        v_active_all = meas_t["v_mag_u"][:-1][pm_non_tr]
        max_v_viol_pu = float(np.max(np.maximum(0.0, np.abs(v_active_all - 1.0) - self.dv_ref))) if converged else 1.0
        v_violated = bool(max_v_viol_pu > 1e-6)
        vufs_valid = meas_t["vuf_u"][np.isfinite(meas_t["vuf_u"])]
        max_vuf = float(np.max(vufs_valid)) if (converged and vufs_valid.size > 0) else 0.0
        shield_triggered = np.mean((shield_res > 1e-4)[act_mask]) if np.any(act_mask) else 0.0

        info: Dict[str, Any] = {
            "converged": converged,
            "step_cost_usd": float(total_step_cost),
            "energy_cost_usd": float(energy_cost),
            "p_sub_kw": p_sub_kw,
            "p_loss_kw": p_loss_kw,
            "pv_curt_kw": pv_curt_kw,
            "theta_oil_c": float(self.thermal.theta_oil),
            "theta_hs_c": float(theta_hs_t),
            "max_v_viol_pu": max_v_viol_pu,
            "v_violated": v_violated,
            "max_vuf": max_vuf,
            "max_h_phys": float(np.max(h_phys_u)),
            "max_h_total": float(np.max(h_mon)),
            "shield_trigger_rate": float(shield_triggered),
            "mean_shield_res": float(np.mean(shield_res[act_mask])) if np.any(act_mask) else 0.0,
            "max_xi_infeas": float(np.max(xi_infeas)),
            "soc_mean": float(np.mean(soc_next[self.der_bank.has_bess])) if np.any(self.der_bank.has_bess) else 0.0,
            "tap_changes": int(meas_t["tap_changes"]),
        }

        return next_obs, reward_t, h_mon, terminated, truncated, info
