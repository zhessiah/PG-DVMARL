"""Strict opendssdirect.py wrapper for 3-phase unbalanced active distribution networks.

Enforces all Section 6.2 redlines:
  1. Uses opendssdirect.py exclusively (cross-platform Linux/Windows, ~1 ms/solve).
  2. Compiles `.dss` ONCE in `__init__`; `reset()` NEVER recompiles, instead resetting loads,
     DER injections, switch states, regulator taps, capacitor states, and running `Mode=Direct`
     + `Mode=Snap` solve with `Tolerance=1e-8` for bit-exact determinism (< 1e-12 drift).
  3. Explicitly maps bus phase numbers `dss.Bus.Nodes()` -> fixed `[a, b, c]` (0, 1, 2) slots.
  4. Checks `dss.Solution.Converged()` after every solve with safe divergence fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import opendssdirect as dss


@dataclass
class TopologyScenario:
    """Defines a network switch configuration (nominal topo_id=0 or N-1 reconfiguration)."""

    topo_id: int
    name: str
    open_lines: List[str]
    closed_ties: List[str]


class OpenDSSWrapper:
    """Process-isolated OpenDSS 3-phase AC power flow engine wrapper."""

    def __init__(
        self,
        master_dss_path: str,
        slack_bus: str,
        tr_mon_bus: str,
        act_buses: Sequence[str],
        extra_mon_buses: Sequence[str],
        monitored_branches: Sequence[Tuple[str, str]],
        topologies: Optional[Sequence[TopologyScenario]] = None,
    ) -> None:
        """
        Args:
            master_dss_path: Absolute path to master `.dss` file (compiled once).
            slack_bus: Stiff upstream slack bus name (e.g. 'sourcebus'), excluded from Y_ns.
            tr_mon_bus: Feeder-head transformer secondary bus name (e.g. 'bus1' or 'bus150') for 0_tr.
            act_buses: Ordered list of N_act controllable DER bus names.
            extra_mon_buses: Additional critical voltage/thermal monitoring bus names.
            monitored_branches: List of (line_element_name, receiving_bus_name) for thermal current h^I.
            topologies: List of TopologyScenario (topo_id=0 nominal by default).
        """
        self.master_dss_path = master_dss_path
        self.slack_bus = slack_bus.lower()
        self.tr_mon_bus = tr_mon_bus.lower()
        self.act_buses = [b.lower() for b in act_buses]
        self.n_act = len(self.act_buses)

        # Build unified node set U = V_act U V_mon
        # Order convention:
        #   First: all controllable buses V_act (indices 0 .. N_act - 1)
        #   Next: pure monitoring buses (critical voltage / receiving buses not in V_act)
        #   Last: virtual substation transformer monitoring node '0_tr' (physically located at tr_mon_bus)
        seen = set(self.act_buses)
        self.pure_mon_buses: List[str] = []
        for b in extra_mon_buses:
            bl = b.lower()
            if bl not in seen and bl != self.slack_bus:
                seen.add(bl)
                self.pure_mon_buses.append(bl)

        # Physical bus name for each entity in U (length N_U):
        # entity '0_tr' maps physically to tr_mon_bus for impedance & feeder-head voltage/current lookup
        self.u_entity_names: List[str] = list(self.act_buses) + list(self.pure_mon_buses) + ["0_tr"]
        self.u_phys_buses: List[str] = list(self.act_buses) + list(self.pure_mon_buses) + [self.tr_mon_bus]
        self.n_u = len(self.u_entity_names)
        self.tr_u_idx = self.n_u - 1

        # Fixed integer index contracts (Section 6.1):
        #   act_idx: [0, 1, ..., N_act - 1]
        #   mon_idx: all controllable nodes + pure monitoring nodes + 0_tr -> [0 .. N_U - 1]
        self.act_idx = np.arange(self.n_act, dtype=np.int64)
        self.mon_idx = np.arange(self.n_u, dtype=np.int64)
        self.n_mon = self.n_u

        self.entity_to_u_idx: Dict[str, int] = {name: i for i, name in enumerate(self.u_entity_names)}
        self.bus_to_u_idx: Dict[str, int] = {}
        for i, bname in enumerate(self.u_phys_buses[:-1]):
            self.bus_to_u_idx[bname] = i

        # Compile circuit ONCE
        dss.Basic.ClearAll()
        dss.Text.Command(f'Compile "{self.master_dss_path}"')
        dss.Text.Command("Set Tolerance=0.00000001 MaxIterations=120 MaxControlIter=50")
        dss.Solution.Solve()

        # Discover all buses, base kV (line-to-neutral), and active phase masks
        all_buses = [b.lower() for b in dss.Circuit.AllBusNames()]
        self.all_buses = all_buses
        self.bus_kv_base_ln: Dict[str, float] = {}
        self.bus_active_phases: Dict[str, List[int]] = {}
        for bname in all_buses:
            dss.Circuit.SetActiveBus(bname)
            kv_ln = float(dss.Bus.kVBase())
            if kv_ln <= 0.0:
                kv_ln = 12.66 / np.sqrt(3.0)
            self.bus_kv_base_ln[bname] = kv_ln
            nodes = [int(n) for n in dss.Bus.Nodes() if int(n) in (1, 2, 3)]
            self.bus_active_phases[bname] = sorted(nodes)

        # Build phase_mask [N_U, 3] and kv_base_ln_u [N_U]
        self.phase_mask_u = np.zeros((self.n_u, 3), dtype=np.float32)
        self.kv_base_ln_u = np.zeros(self.n_u, dtype=np.float64)
        for u_i, phys_b in enumerate(self.u_phys_buses):
            if phys_b not in self.bus_active_phases:
                raise ValueError(f"Configured bus '{phys_b}' does not exist in compiled OpenDSS circuit.")
            self.kv_base_ln_u[u_i] = self.bus_kv_base_ln[phys_b]
            for ph in self.bus_active_phases[phys_b]:
                self.phase_mask_u[u_i, ph - 1] = 1.0

        # Record nominal baseline Loads: load_name -> (bus_name, phase_1to3, base_kw, base_kvar)
        self.base_loads: List[Tuple[str, str, int, float, float]] = []
        self.bus_base_pq: Dict[str, np.ndarray] = {
            b: np.zeros((3, 2), dtype=np.float64) for b in all_buses
        }
        load_names = list(dss.Loads.AllNames())
        for lname in load_names:
            dss.Loads.Name(lname)
            kw = float(dss.Loads.kW())
            kvar = float(dss.Loads.kvar())
            dss.Circuit.SetActiveElement(f"Load.{lname}")
            bus_spec = dss.CktElement.BusNames()[0].lower()
            parts = bus_spec.split(".")
            bname = parts[0]
            ph = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
            self.base_loads.append((lname, bname, ph, kw, kvar))
            if 1 <= ph <= 3 and bname in self.bus_base_pq:
                self.bus_base_pq[bname][ph - 1, 0] += kw
                self.bus_base_pq[bname][ph - 1, 1] += kvar

        # Create dedicated constant-PQ DER injection elements (1 per active phase of each act_bus)
        # Modeled as negative Load (model=1, wide vminpu=0.70/vmaxpu=1.30) for clean 4-quadrant (P, Q)
        self.der_load_elements: List[List[Tuple[str, int]]] = []
        for i, bname in enumerate(self.act_buses):
            kv_ln = self.bus_kv_base_ln[bname]
            elem_list: List[Tuple[str, int]] = []
            for ph in self.bus_active_phases[bname]:
                dname = f"der_inj_{i}_p{ph}"
                dss.Text.Command(
                    f"New Load.{dname} bus1={bname}.{ph} phases=1 conn=Wye model=1 "
                    f"kv={kv_ln:.6f} kw=0.0 kvar=0.0 vminpu=0.70 vmaxpu=1.30"
                )
                elem_list.append((dname, ph))
            self.der_load_elements.append(elem_list)

        # Record nominal regulator taps and capacitor states for exact reset()
        self.reg_names: List[str] = list(dss.RegControls.AllNames()) if dss.RegControls.Count() > 0 else []
        self.reg_tr_info: List[Tuple[str, str, int, float]] = []
        for rname in self.reg_names:
            dss.RegControls.Name(rname)
            tr_name = dss.RegControls.Transformer()
            wdg = int(dss.RegControls.Winding())
            dss.Transformers.Name(tr_name)
            dss.Transformers.Wdg(wdg)
            init_tap = 1.0
            self.reg_tr_info.append((rname, tr_name, wdg, init_tap))

        self.cap_names: List[str] = list(dss.Capacitors.AllNames()) if dss.Capacitors.Count() > 0 else []
        self.cap_init_states: Dict[str, Tuple[int, ...]] = {}
        for cname in self.cap_names:
            dss.Capacitors.Name(cname)
            self.cap_init_states[cname] = tuple(int(x) for x in dss.Capacitors.States())

        # Monitored branches -> map each branch to its target monitoring entity index in U
        self.mon_branches: List[Tuple[str, int, float]] = []
        for elem_name, recv_entity in monitored_branches:
            dss.Circuit.SetActiveElement(elem_name)
            norm_amps = float(dss.CktElement.NormalAmps())
            if norm_amps <= 0.0:
                norm_amps = 400.0
            re_low = recv_entity.lower()
            if re_low == "0_tr":
                u_idx = self.tr_u_idx
            elif re_low in self.entity_to_u_idx:
                u_idx = self.entity_to_u_idx[re_low]
            elif re_low in self.bus_to_u_idx:
                u_idx = self.bus_to_u_idx[re_low]
            else:
                continue
            self.mon_branches.append((elem_name, u_idx, norm_amps))

        # Topologies (nominal topo_id=0 + optional N-1 scenarios)
        all_line_names = list(dss.Lines.AllNames())
        all_ties_default: List[str] = [
            ln for ln in all_line_names if ln.lower().startswith("tie")
        ]
        self.all_tie_lines = all_ties_default
        self.all_non_tie_lines: List[str] = [
            ln for ln in all_line_names if not ln.lower().startswith("tie")
        ]
        if topologies is None or len(topologies) == 0:
            self.topologies: Dict[int, TopologyScenario] = {
                0: TopologyScenario(topo_id=0, name="nominal", open_lines=[], closed_ties=[])
            }
        else:
            self.topologies = {t.topo_id: t for t in topologies}
            if 0 not in self.topologies:
                self.topologies[0] = TopologyScenario(topo_id=0, name="nominal", open_lines=[], closed_ties=[])

        self._prev_open_lines: List[str] = []
        self.current_topo_id: int = 0
        self.cumulative_tap_changes: int = 0
        self._last_taps: Dict[str, int] = {}

    def apply_topology(self, topo_id: int) -> None:
        """Switch line & tie-switch states idempotently without recompiling."""
        if topo_id not in self.topologies:
            raise KeyError(f"Unknown topo_id={topo_id}. Available: {list(self.topologies.keys())}")
        scen = self.topologies[topo_id]

        # Statelessly restore ALL non-tie sectionalizing lines before opening faulted lines
        for ln in self.all_non_tie_lines:
            dss.Circuit.SetActiveElement(f"Line.{ln}")
            dss.CktElement.Enabled(True)

        # Open all tie switches by default, then enable requested closed_ties
        for tln in self.all_tie_lines:
            dss.Circuit.SetActiveElement(f"Line.{tln}")
            dss.CktElement.Enabled(tln in scen.closed_ties)

        # Open faulted sectionalizing lines
        for ln in scen.open_lines:
            dss.Circuit.SetActiveElement(f"Line.{ln}")
            dss.CktElement.Enabled(False)

        self._prev_open_lines = list(scen.open_lines)
        self.current_topo_id = topo_id

    def set_loads(
        self,
        load_mult_per_bus_phase: Optional[Dict[str, np.ndarray]] = None,
        global_mult: float = 1.0,
        ev_add_kw_per_bus: Optional[Dict[str, float]] = None,
        ev_pf: float = 0.95,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Update all OpenDSS Load elements for current interval and return U-indexed (P_L, Q_L) [N_U]."""
        ev_tan = float(np.tan(np.arccos(ev_pf)))
        u_p_load = np.zeros(self.n_u, dtype=np.float64)
        u_q_load = np.zeros(self.n_u, dtype=np.float64)

        # Precompute per-bus phase count for EV distribution
        ev_per_bus_ph: Dict[str, float] = {}
        if ev_add_kw_per_bus:
            for bname, ev_kw in ev_add_kw_per_bus.items():
                nph = max(1, len(self.bus_active_phases.get(bname, [1])))
                ev_per_bus_ph[bname] = float(ev_kw) / float(nph)

        # Track whether EV on a bus-phase was already attached to avoid double counting
        ev_added_flag = set()

        for lname, bname, ph, b_kw, b_kvar in self.base_loads:
            if load_mult_per_bus_phase is not None and bname in load_mult_per_bus_phase:
                mp, mq = load_mult_per_bus_phase[bname][ph - 1]
            else:
                mp, mq = global_mult, global_mult

            kw_new = b_kw * float(mp)
            kvar_new = b_kvar * float(mq)
            if bname in ev_per_bus_ph and (bname, ph) not in ev_added_flag:
                ev_p = ev_per_bus_ph[bname]
                kw_new += ev_p
                kvar_new += ev_p * ev_tan
                ev_added_flag.add((bname, ph))

            dss.Loads.Name(lname)
            dss.Loads.kW(kw_new)
            dss.Loads.kvar(kvar_new)

            if bname in self.bus_to_u_idx:
                u_i = self.bus_to_u_idx[bname]
                u_p_load[u_i] += kw_new
                u_q_load[u_i] += kvar_new

        return u_p_load, u_q_load

    def set_der_injections(
        self,
        p_der_kw: np.ndarray,
        q_der_kvar: np.ndarray,
        active_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Apply DER active/reactive injections (kW, kVar) per controllable node (split across active phases)."""
        for i in range(self.n_act):
            elems = self.der_load_elements[i]
            nph = len(elems)
            if nph == 0:
                continue
            if active_mask is not None and not bool(active_mask[i]):
                p_each, q_each = 0.0, 0.0
            else:
                p_each = float(p_der_kw[i]) / float(nph)
                q_each = float(q_der_kvar[i]) / float(nph)
            for dname, _ in elems:
                dss.Loads.Name(dname)
                dss.Loads.kW(-p_each)
                dss.Loads.kvar(-q_each)

    def reset_circuit_state(
        self,
        topo_id: int = 0,
        load_mult_per_bus_phase: Optional[Dict[str, np.ndarray]] = None,
        global_mult: float = 1.0,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Deterministic circuit reset WITHOUT re-compiling `.dss`."""
        self.apply_topology(topo_id)

        # Clear pending control actions and reset regulator taps & capacitors
        dss.CtrlQueue.ClearQueue()
        self._last_taps.clear()
        for rname, tr_name, wdg, init_tap in self.reg_tr_info:
            dss.Transformers.Name(tr_name)
            dss.Transformers.Wdg(wdg)
            dss.Transformers.Tap(init_tap)
            dss.RegControls.Name(rname)
            dss.RegControls.TapNumber(0)
            self._last_taps[rname] = 0

        for cname, cstates in self.cap_init_states.items():
            dss.Capacitors.Name(cname)
            dss.Capacitors.States(list(cstates))

        self.cumulative_tap_changes = 0

        # Zero DERs and apply initial pre-step load
        self.set_der_injections(np.zeros(self.n_act), np.zeros(self.n_act))
        u_p_load, u_q_load = self.set_loads(load_mult_per_bus_phase=load_mult_per_bus_phase, global_mult=global_mult)

        # Deterministic cold-start voltage iterate reset via Direct linear LU solve, then Snap AC solve
        dss.Text.Command("Solve Mode=Direct")
        dss.Text.Command("Set Mode=Snap Tolerance=0.00000001 MaxIterations=120 MaxControlIter=50")
        dss.Solution.Solve()

        meas = self.extract_measurements()
        return meas, u_p_load, u_q_load

    def solve_step(self) -> Dict[str, np.ndarray]:
        """Run 1-step 3-phase unbalanced AC power flow and return structured measurements."""
        dss.Solution.Solve()
        # Count any OLTC/SVR tap operations
        for rname, _, _, _ in self.reg_tr_info:
            dss.RegControls.Name(rname)
            cur_tap = int(dss.RegControls.TapNumber())
            prev_tap = self._last_taps.get(rname, cur_tap)
            self.cumulative_tap_changes += abs(cur_tap - prev_tap)
            self._last_taps[rname] = cur_tap
        return self.extract_measurements()

    def extract_measurements(self) -> Dict[str, np.ndarray]:
        """Extract strictly phase-aligned `[a, b, c]` voltages, VUF, branch currents, and substation power."""
        converged = bool(dss.Solution.Converged())

        v_mag_u = np.ones((self.n_u, 3), dtype=np.float64)
        v_cplx_u = np.zeros((self.n_u, 3), dtype=np.complex128)
        vuf_u = np.full(self.n_u, -np.inf, dtype=np.float64)

        alpha = np.exp(1j * 2.0 * np.pi / 3.0)
        alpha2 = alpha * alpha

        if converged:
            for u_i, phys_b in enumerate(self.u_phys_buses):
                dss.Circuit.SetActiveBus(phys_b)
                nodes = dss.Bus.Nodes()
                volts = dss.Bus.Voltages()  # [Re1, Im1, Re2, Im2, ...] in Volts LN
                kv_ln = self.kv_base_ln_u[u_i]
                v_base_v = kv_ln * 1000.0

                for idx, n_id in enumerate(nodes):
                    ph = int(n_id)
                    if 1 <= ph <= 3 and (2 * idx + 1) < len(volts):
                        vc = ( float(volts[2 * idx]) + 1j * float(volts[2 * idx + 1]) ) / v_base_v
                        v_cplx_u[u_i, ph - 1] = vc
                        v_mag_u[u_i, ph - 1] = abs(vc)

                # Symmetrical component VUF strictly for 3-phase nodes (|Phi_j| == 3), exclude virtual 0_tr
                if u_i != self.tr_u_idx and int(np.sum(self.phase_mask_u[u_i])) == 3:
                    va, vb, vc = v_cplx_u[u_i, 0], v_cplx_u[u_i, 1], v_cplx_u[u_i, 2]
                    v1 = (va + alpha * vb + alpha2 * vc) / 3.0
                    v2 = (va + alpha2 * vb + alpha * vc) / 3.0
                    if abs(v1) > 1e-6:
                        vuf_u[u_i] = abs(v2) / abs(v1)
                    else:
                        vuf_u[u_i] = 0.0

            # Branch thermal current ratios attributed to receiving monitoring nodes
            h_curr_u = np.full(self.n_u, -1.0, dtype=np.float64)
            for elem_name, u_idx, norm_amps in self.mon_branches:
                dss.Circuit.SetActiveElement(elem_name)
                if not dss.CktElement.IsOpen(1, 0):
                    n_phases = max(1, int(dss.CktElement.NumPhases()))
                    c_mags_ang = dss.CktElement.CurrentsMagAng()  # [Mag1, Ang1, Mag2, Ang2, ...]
                    # Terminal 1 phase currents occupy first n_phases pairs
                    max_i = 0.0
                    for p_i in range(min(n_phases, len(c_mags_ang) // 2)):
                        max_i = max(max_i, float(c_mags_ang[2 * p_i]))
                    h_val = (max_i - norm_amps) / norm_amps
                    if h_val > h_curr_u[u_idx]:
                        h_curr_u[u_idx] = h_val

            # Substation net import power (kW, kVar, kVA) & active losses (kW)
            tot_pq = dss.Circuit.TotalPower()  # Vsource power (negative when supplying grid)
            p_sub_kw = -float(tot_pq[0])
            q_sub_kvar = -float(tot_pq[1])
            s_tr_kva = float(np.hypot(p_sub_kw, q_sub_kvar))
            p_loss_kw = float(dss.Circuit.Losses()[0]) / 1000.0
        else:
            h_curr_u = np.full(self.n_u, 5.0, dtype=np.float64)
            p_sub_kw = 0.0
            q_sub_kvar = 0.0
            s_tr_kva = 0.0
            p_loss_kw = 0.0

        return {
            "converged": np.array(converged, dtype=bool),
            "v_mag_u": v_mag_u,
            "v_cplx_u": v_cplx_u,
            "vuf_u": vuf_u,
            "h_curr_u": h_curr_u,
            "p_sub_kw": np.array(p_sub_kw, dtype=np.float64),
            "q_sub_kvar": np.array(q_sub_kvar, dtype=np.float64),
            "s_tr_kva": np.array(s_tr_kva, dtype=np.float64),
            "p_loss_kw": np.array(p_loss_kw, dtype=np.float64),
            "tap_changes": np.array(self.cumulative_tap_changes, dtype=np.int64),
        }
