"""Exact 3-phase Kron reduction Z_red extraction, non-full-phase tensor alignment,
phase-rotated voltage sensitivities, and condensed DER neighborhood graph construction.

Implements Section 2.1 and Section 2.5.1 of the PG-DVMARL specification.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import opendssdirect as dss
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .dss_wrapper import OpenDSSWrapper


@dataclass
class TopologyPhysicsCache:
    """Cached exact 3-phase physical tensors and masks for a given topology `topo_id`."""

    topo_id: int
    z_red_ohm: np.ndarray          # [N_U, N_U, 3, 3] complex128 (Ohms, 0-padded on missing phases)
    z_red_pu: np.ndarray           # [N_U, N_U, 3, 3] complex128 (per-unit on S_base=1000 kVA & bus kVBase)
    z_edge_phys: np.ndarray        # [N_U, N_U, 18] float32 normalized (R_red, X_red) edge features
    s_p_act: np.ndarray            # [N_act, 3] float64 local rotated dV/dP sensitivity (p.u. / kW)
    s_q_act: np.ndarray            # [N_act, 3] float64 local rotated dV/dQ sensitivity (p.u. / kVar)
    coup_mask: np.ndarray          # [N_act, N_mon] float32 binary coupling mask N_coup(i) (incl. 0_tr)
    local_adj: np.ndarray          # [N_act, N_act] float32 K-hop binary mask on condensed DER graph (incl. self)
    actor_edge_phys: np.ndarray    # [N_act, N_act, 18] float32 impedance edge features between DERs


def _extract_passive_ybus_csc(wrapper: OpenDSSWrapper) -> Tuple[sp.csc_matrix, List[Tuple[str, int]]]:
    """Extract exact passive 3-phase Y_bus (Siemens) excluding constant-PQ Load Norton artifacts.

    Temporarily sets all Load (kW, kvar) to (0, 0), rebuilds WHOLEMATRIX Y_bus (preserving
    all lines, transformers at nominal taps, and shunt capacitors), reads sparse Y_bus + YNodeOrder,
    and restores original Load values.
    """
    saved_loads: List[Tuple[str, float, float]] = []
    for lname in dss.Loads.AllNames():
        dss.Loads.Name(lname)
        saved_loads.append((lname, float(dss.Loads.kW()), float(dss.Loads.kvar())))
        dss.Loads.kW(0.0)
        dss.Loads.kvar(0.0)

    # Ensure all regulated transformers are at nominal 1.0 tap when extracting nominal Y_bus
    saved_taps: List[Tuple[str, int, float]] = []
    for _, tr_name, wdg, nom_tap in wrapper.reg_tr_info:
        dss.Transformers.Name(tr_name)
        dss.Transformers.Wdg(wdg)
        saved_taps.append((tr_name, wdg, float(dss.Transformers.Tap())))
        dss.Transformers.Tap(nom_tap)

    try:
        if hasattr(dss.Solution, "BuildYMatrix"):
            dss.Solution.BuildYMatrix(2, False)
        else:
            dss.Text.Command("BuildY")
        y_data, y_indices, y_indptr = dss.YMatrix.getYsparse()
        ynode_raw = dss.Circuit.YNodeOrder()
    finally:
        for tr_name, wdg, prev_tap in saved_taps:
            dss.Transformers.Name(tr_name)
            dss.Transformers.Wdg(wdg)
            dss.Transformers.Tap(prev_tap)
        for lname, kw, kvar in saved_loads:
            dss.Loads.Name(lname)
            dss.Loads.kW(kw)
            dss.Loads.kvar(kvar)
        if hasattr(dss.Solution, "BuildYMatrix"):
            dss.Solution.BuildYMatrix(2, False)
        else:
            dss.Text.Command("BuildY")

    # Convert complex or interleaved [Re, Im] float array to complex128 without ComplexWarning
    raw_arr = np.asarray(y_data)
    if np.iscomplexobj(raw_arr):
        y_cplx = raw_arr.astype(np.complex128, copy=False)
    else:
        y_arr = raw_arr.astype(np.float64, copy=False)
        y_cplx = y_arr[0::2] + 1j * y_arr[1::2]

    n_nodes = len(ynode_raw)
    y_mat = sp.csc_matrix(
        (y_cplx, np.asarray(y_indices, dtype=np.int32), np.asarray(y_indptr, dtype=np.int32)),
        shape=(n_nodes, n_nodes),
    )

    parsed_nodes: List[Tuple[str, int]] = []
    for item in ynode_raw:
        parts = item.lower().split(".")
        bname = parts[0]
        ph = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        parsed_nodes.append((bname, ph))

    return y_mat, parsed_nodes


def _build_condensed_der_khop_adj(wrapper: OpenDSSWrapper, k_hop: int = 2) -> np.ndarray:
    """Build K-hop adjacency matrix `[N_act, N_act]` on the Steiner/Kron-condensed DER graph.

    Two controllable DERs (i, j) are 1-hop neighbors in the condensed DER graph iff there exists
    an active electrical path of enabled lines/transformers between `act_buses[i]` and `act_buses[j]`
    that passes through NO other controllable DER bus. Then K-hop reachability (including self-loops)
    is computed on this condensed DER graph.
    """
    # Build active bus-level physical adjacency graph (excluding slack_bus)
    phys_adj: Dict[str, Set[str]] = {b: set() for b in wrapper.all_buses if b != wrapper.slack_bus}

    for lname in dss.Lines.AllNames():
        dss.Circuit.SetActiveElement(f"Line.{lname}")
        if not dss.CktElement.Enabled():
            continue
        bnames = dss.CktElement.BusNames()
        if len(bnames) >= 2:
            b1 = bnames[0].split(".")[0].lower()
            b2 = bnames[1].split(".")[0].lower()
            if b1 in phys_adj and b2 in phys_adj and b1 != b2:
                phys_adj[b1].add(b2)
                phys_adj[b2].add(b1)

    for tname in dss.Transformers.AllNames():
        dss.Circuit.SetActiveElement(f"Transformer.{tname}")
        if not dss.CktElement.Enabled():
            continue
        bnames = dss.CktElement.BusNames()
        if len(bnames) >= 2:
            b1 = bnames[0].split(".")[0].lower()
            b2 = bnames[1].split(".")[0].lower()
            if b1 in phys_adj and b2 in phys_adj and b1 != b2:
                phys_adj[b1].add(b2)
                phys_adj[b2].add(b1)

    act_bus_to_id = {b: idx for idx, b in enumerate(wrapper.act_buses)}
    n_act = wrapper.n_act
    der_adj_1hop = np.eye(n_act, dtype=np.int32)

    # For each DER bus i, BFS through passive non-DER buses until hitting adjacent DER buses
    for i, start_bus in enumerate(wrapper.act_buses):
        visited = {start_bus}
        queue = deque([start_bus])
        while queue:
            cur = queue.popleft()
            for nb in phys_adj.get(cur, ()):
                if nb in visited:
                    continue
                visited.add(nb)
                if nb in act_bus_to_id:
                    j = act_bus_to_id[nb]
                    der_adj_1hop[i, j] = 1
                    der_adj_1hop[j, i] = 1
                    # Stop expanding past another DER bus (1-hop DER boundary)
                else:
                    queue.append(nb)

    # Raise 1-hop adjacency (with self-loops) to power k_hop -> binary K-hop mask
    reach = der_adj_1hop.copy()
    for _ in range(max(0, int(k_hop) - 1)):
        reach = (reach @ der_adj_1hop > 0).astype(np.int32)

    return (reach > 0).astype(np.float32)


def build_topology_physics_cache(
    wrapper: OpenDSSWrapper,
    topo_id: int = 0,
    k_hop: int = 2,
    tau_z: float = 0.05,
    s_base_kva: float = 1000.0,
    z_noise_scale: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> TopologyPhysicsCache:
    """Compute exact 3-phase Z_red via sparse LU, rotated sensitivities, and masks for `topo_id`.

    Args:
        wrapper: Initialized OpenDSSWrapper.
        topo_id: Topology identifier to activate before extracting Y_bus.
        k_hop: Hop count (1 or 2) on the condensed DER graph for decentralized Actor communication.
        tau_z: Electrical coupling threshold ||Z_ij||_F / ||Z_jj||_F >= tau_z for N_coup(i).
        s_base_kva: Base apparent power (kVA) for multi-voltage per-unit impedance normalization.
        z_noise_scale: Optional uniform multiplicative impedance mismatch U[-scale, +scale]
            for the +/-20% line parameter mismatch stress test (Section 4).
        rng: Random generator used only when z_noise_scale > 0.
    """
    wrapper.apply_topology(topo_id)
    y_mat, parsed_nodes = _extract_passive_ybus_csc(wrapper)

    # Step 1: Eliminate slack bus 0 (`wrapper.slack_bus`) rows and columns -> nonsingular Y_ns
    keep_mask = np.array(
        [(bname != wrapper.slack_bus and 1 <= ph <= 3) for (bname, ph) in parsed_nodes],
        dtype=bool,
    )
    keep_indices = np.nonzero(keep_mask)[0]
    y_ns = y_mat[keep_indices, :][:, keep_indices].tocsc()

    # Map (bus_name, phase_1to3) -> index in Y_ns
    node_to_yns_idx: Dict[Tuple[str, int], int] = {}
    for new_idx, old_idx in enumerate(keep_indices):
        node_to_yns_idx[parsed_nodes[int(old_idx)]] = new_idx

    # Step 2: Gather active phase indices I_U for unified set U = V_act U V_mon
    n_u = wrapper.n_u
    u_slot_to_col: np.ndarray = np.full((n_u, 3), -1, dtype=np.int64)
    iu_yns_indices: List[int] = []

    for u_i, phys_b in enumerate(wrapper.u_phys_buses):
        for ph in (1, 2, 3):
            if wrapper.phase_mask_u[u_i, ph - 1] > 0.5:
                key = (phys_b, ph)
                if key in node_to_yns_idx:
                    u_slot_to_col[u_i, ph - 1] = len(iu_yns_indices)
                    iu_yns_indices.append(node_to_yns_idx[key])

    n_iu = len(iu_yns_indices)
    iu_arr = np.asarray(iu_yns_indices, dtype=np.int64)

    # Step 3: Single sparse LU factorization of Y_ns; solve Y_ns * X = E_{I_U}
    lu = spla.splu(y_ns)
    rhs = np.zeros((y_ns.shape[0], n_iu), dtype=np.complex128)
    rhs[iu_arr, np.arange(n_iu)] = 1.0
    x_sol = lu.solve(rhs)
    z_iu = x_sol[iu_arr, :]  # [n_iu, n_iu] exact Kron-reduced impedance matrix in Ohms

    # Optional ledger mismatch noise (+/-20% stress test, symmetric perturbation on R & X)
    if z_noise_scale > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        noise = gen.uniform(1.0 - z_noise_scale, 1.0 + z_noise_scale, size=z_iu.shape)
        noise = 0.5 * (noise + noise.T)
        z_iu = (z_iu.real * noise) + 1j * (z_iu.imag * noise)

    # Step 4: Align into [N_U, N_U, 3, 3] complex tensor (missing phase rows/cols padded with 0)
    z_red_ohm = np.zeros((n_u, n_u, 3, 3), dtype=np.complex128)
    valid_u, valid_ph = np.nonzero(u_slot_to_col >= 0)
    cols = u_slot_to_col[valid_u, valid_ph]
    # Vectorized scatter from z_iu[cols[:, None], cols[None, :]] -> z_red_ohm
    z_sub = z_iu[np.ix_(cols, cols)]
    for idx_a in range(len(cols)):
        ui, pa = int(valid_u[idx_a]), int(valid_ph[idx_a])
        for idx_b in range(len(cols)):
            uj, pb = int(valid_u[idx_b]), int(valid_ph[idx_b])
            z_red_ohm[ui, uj, pa, pb] = z_sub[idx_a, idx_b]

    # Multi-voltage per-unit conversion: Z_base_ij = (V_base_LN_i * V_base_LN_j * 1000) / S_base_kVA
    kv_ln = wrapper.kv_base_ln_u  # [N_U] in kV
    z_base_ij = (kv_ln[:, None] * kv_ln[None, :] * 1000.0) / float(s_base_kva)
    z_red_pu = z_red_ohm / z_base_ij[:, :, None, None]

    # Flatten (R_red_pu, X_red_pu) -> [N_U, N_U, 18] and normalize by system mean impedance magnitude
    r_flat = z_red_pu.real.reshape(n_u, n_u, 9)
    x_flat = z_red_pu.imag.reshape(n_u, n_u, 9)
    rx_cat = np.concatenate([r_flat, x_flat], axis=-1)  # [N_U, N_U, 18]
    active_entries = np.abs(rx_cat)[np.abs(rx_cat) > 1e-12]
    z_mean_scale = float(np.mean(active_entries)) if active_entries.size > 0 else 1.0
    z_edge_phys = (rx_cat / max(1e-8, z_mean_scale)).astype(np.float32)

    # Step 5: Phase-angle rotated local voltage sensitivities (Section 2.5.1)
    # Nominal balanced phase angles: (0, -120 deg, +120 deg)
    thetas = np.array([0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0], dtype=np.float64)
    # rot[phi, psi] = exp(j * (theta_psi - theta_phi))
    rot_mat = np.exp(1j * (thetas[None, :] - thetas[:, None]))  # [3, 3]

    n_act = wrapper.n_act
    s_p_act = np.zeros((n_act, 3), dtype=np.float64)
    s_q_act = np.zeros((n_act, 3), dtype=np.float64)
    for i in range(n_act):
        pm_bool = wrapper.phase_mask_u[i] > 0.5
        n_ph = int(np.sum(pm_bool))
        if n_ph == 0:
            continue
        # Unit conversion from Ohms to p.u./kW: 1 / (|Phi_i| * 1000 * V_base_LN_kV^2)
        scale = 1.0 / (float(n_ph) * 1000.0 * (kv_ln[i] ** 2))
        z_ii = z_red_ohm[i, i]  # [3, 3] (already 0 on missing phases)
        rotated = z_ii * rot_mat  # [3, 3]
        summed = np.sum(rotated[:, pm_bool], axis=1)  # [3]
        s_p_act[i, pm_bool] = summed.real[pm_bool] * scale
        s_q_act[i, pm_bool] = summed.imag[pm_bool] * scale

    # Step 6: Electrical coupling mask N_coup(i) = {j in V_mon : ||Z_ij||_F / ||Z_jj||_F >= tau_z} U {0_tr}
    frob_ij = np.linalg.norm(z_red_pu.reshape(n_u, n_u, 9), ord=2, axis=-1)  # [N_U, N_U] Frobenius norm
    frob_jj = np.maximum(1e-12, np.diag(frob_ij))  # [N_U]
    ratio = frob_ij[:n_act, wrapper.mon_idx] / frob_jj[None, wrapper.mon_idx]
    coup_mask = (ratio >= float(tau_z)).astype(np.float32)
    # Force inclusion of virtual transformer monitoring node 0_tr (last monitoring index)
    tr_mon_pos = int(np.where(wrapper.mon_idx == wrapper.tr_u_idx)[0][0])
    coup_mask[:, tr_mon_pos] = 1.0

    # Step 7: Condensed DER K-hop local communication mask & pair edge features
    local_adj = _build_condensed_der_khop_adj(wrapper, k_hop=k_hop)
    actor_edge_phys = z_edge_phys[:n_act, :n_act, :].copy()

    return TopologyPhysicsCache(
        topo_id=topo_id,
        z_red_ohm=z_red_ohm,
        z_red_pu=z_red_pu,
        z_edge_phys=z_edge_phys,
        s_p_act=s_p_act,
        s_q_act=s_q_act,
        coup_mask=coup_mask,
        local_adj=local_adj,
        actor_edge_phys=actor_edge_phys,
    )
