"""Spatial feeder graph layouts, cumulative electrical distance, and read-only OpenDSS snapshots.

Supports both the 3-phase unbalanced IEEE 33-bus feeder (canonical single-line layout) and the
multi-voltage (4.16 kV / 0.48 kV) unbalanced IEEE 123-bus feeder (deterministic radial tree layout).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Set, Tuple
import numpy as np
import opendssdirect as dss

from ..envs.adn_marl_env import ActiveDistributionNetworkEnv


@dataclass
class FeederGraphSpec:
    """Topology geometry and equipment metadata for spatial plotting & animations."""

    grid_name: str
    root_bus: str
    bus_names: List[str]
    bus_coords: Dict[str, Tuple[float, float]]
    bus_elec_dist_ohm: Dict[str, float]
    bus_kv_ln: Dict[str, float]
    bus_phases: Dict[str, List[int]]
    tree_edges: List[Tuple[str, str, int, str]]   # (u, v, n_phases, line_name)
    tie_edges: List[Tuple[str, str, int, str]]    # (u, v, n_phases, tie_name)
    xfm_edges: List[Tuple[str, str, str]]         # (u, v, transformer_name)
    der_info: Dict[str, Dict[str, Any]]           # bus -> metadata
    cap_buses: List[str]


def _query_circuit_topology(wrapper_slack: str) -> Tuple[
    List[Tuple[str, str, int, str, float]],
    List[Tuple[str, str, int, str]],
    List[Tuple[str, str, str]],
    List[str],
]:
    """Read-only extraction of Lines, Transformers, and Capacitors from compiled OpenDSS circuit."""
    tree_edges: List[Tuple[str, str, int, str, float]] = []
    tie_edges: List[Tuple[str, str, int, str]] = []
    for lname in dss.Lines.AllNames():
        dss.Circuit.SetActiveElement(f"Line.{lname}")
        bnames = dss.CktElement.BusNames()
        if len(bnames) < 2:
            continue
        u = bnames[0].split(".")[0].lower()
        v = bnames[1].split(".")[0].lower()
        if u == wrapper_slack or v == wrapper_slack:
            continue
        nph = int(dss.CktElement.NumPhases())
        dss.Lines.Name(lname)
        length = max(1e-6, float(dss.Lines.Length()))
        r1 = float(dss.Lines.R1()) * length
        x1 = float(dss.Lines.X1()) * length
        z_mag = float(np.hypot(r1, x1))
        if z_mag < 1e-6:
            rmat = list(dss.Lines.Rmatrix())
            xmat = list(dss.Lines.Xmatrix())
            if rmat and xmat:
                z_mag = float(np.hypot(rmat[0], xmat[0])) * length
        if lname.lower().startswith("tie"):
            tie_edges.append((u, v, nph, lname))
        else:
            tree_edges.append((u, v, nph, lname, max(0.01, z_mag)))

    xfm_edges: List[Tuple[str, str, str]] = []
    for tname in dss.Transformers.AllNames():
        dss.Circuit.SetActiveElement(f"Transformer.{tname}")
        if not dss.CktElement.Enabled():
            continue
        bnames = dss.CktElement.BusNames()
        if len(bnames) < 2:
            continue
        u = bnames[0].split(".")[0].lower()
        v = bnames[1].split(".")[0].lower()
        if u == wrapper_slack or v == wrapper_slack:
            continue
        xfm_edges.append((u, v, tname))

    cap_buses: List[str] = []
    if dss.Capacitors.Count() > 0:
        for cname in dss.Capacitors.AllNames():
            dss.Circuit.SetActiveElement(f"Capacitor.{cname}")
            bnames = dss.CktElement.BusNames()
            if bnames:
                cap_buses.append(bnames[0].split(".")[0].lower())

    return tree_edges, tie_edges, xfm_edges, sorted(set(cap_buses))


def _compute_elec_distances(
    root_bus: str,
    tree_edges: List[Tuple[str, str, int, str, float]],
    xfm_edges: List[Tuple[str, str, str]],
    bus_names: List[str],
) -> Dict[str, float]:
    """Radial BFS cumulative positive-sequence |Z| distance (Ohms) from `root_bus`."""
    adj: Dict[str, List[Tuple[str, float]]] = {b: [] for b in bus_names}
    for u, v, _, _, z_mag in tree_edges:
        if u in adj and v in adj:
            adj[u].append((v, z_mag))
            adj[v].append((u, z_mag))
    for u, v, _ in xfm_edges:
        if u in adj and v in adj:
            # Nominal secondary impedance contribution (~0.25 Ohm equiv for XFM1 visual separation)
            adj[u].append((v, 0.25))
            adj[v].append((u, 0.25))

    dist: Dict[str, float] = {b: float("nan") for b in bus_names}
    if root_bus in adj:
        dist[root_bus] = 0.0
        q = deque([root_bus])
        seen: Set[str] = {root_bus}
        while q:
            cur = q.popleft()
            for nb, w in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    dist[nb] = dist[cur] + w
                    q.append(nb)
    return dist


def _build_der_info(env: ActiveDistributionNetworkEnv) -> Dict[str, Dict[str, Any]]:
    type_names = {0: "PV", 1: "BESS", 2: "PV+BESS"}
    info: Dict[str, Dict[str, Any]] = {}
    for i, bname in enumerate(env.wrapper.act_buses):
        info[bname] = {
            "act_idx": int(i),
            "der_type_id": int(env.der_bank.der_types[i]),
            "der_type": type_names.get(int(env.der_bank.der_types[i]), "DER"),
            "has_pv": bool(env.der_bank.has_pv[i]),
            "has_bess": bool(env.der_bank.has_bess[i]),
            "s_max_kva": float(env.der_bank.s_max[i]),
            "p_pv_peak_kw": float(env.der_bank.p_pv_peak[i]),
            "e_bess_kwh": float(env.der_bank.e_cap[i]),
            "phases": list(env.wrapper.bus_active_phases.get(bname, [1, 2, 3])),
        }
    return info


def build_ieee33_layout(env: ActiveDistributionNetworkEnv) -> FeederGraphSpec:
    """Canonical single-line diagram layout for the 3-phase unbalanced IEEE 33-bus feeder."""
    bus_names = [b for b in env.wrapper.all_buses if b != env.wrapper.slack_bus]
    tree_edges_z, tie_edges, xfm_edges, cap_buses = _query_circuit_topology(env.wrapper.slack_bus)
    root_bus = "bus1"

    coords: Dict[str, Tuple[float, float]] = {}
    # Main trunk bus1 .. bus18
    for i in range(1, 19):
        coords[f"bus{i}"] = (float(i - 1), 0.0)
    # Upper lateral bus2 -> bus19..22 (bus22 is 2-phase .1.2)
    for k, i in enumerate(range(19, 23), start=1):
        coords[f"bus{i}"] = (1.0 + 1.05 * k, 2.55)
    # Mid-upper lateral bus3 -> bus23..25 (bus25 is 1-phase .3)
    for k, i in enumerate(range(23, 26), start=1):
        coords[f"bus{i}"] = (2.3 + 1.25 * k, 1.28)
    # Lower lateral bus6 -> bus26..33
    for k, i in enumerate(range(26, 34), start=1):
        coords[f"bus{i}"] = (5.0 + 1.15 * k, -2.25)

    for b in bus_names:
        coords.setdefault(b, (0.0, 0.0))

    dist = _compute_elec_distances(root_bus, tree_edges_z, xfm_edges, bus_names)
    tree_edges = [(u, v, nph, lname) for u, v, nph, lname, _ in tree_edges_z]

    return FeederGraphSpec(
        grid_name=env.grid_name,
        root_bus=root_bus,
        bus_names=bus_names,
        bus_coords=coords,
        bus_elec_dist_ohm=dist,
        bus_kv_ln={b: float(env.wrapper.bus_kv_base_ln[b]) for b in bus_names},
        bus_phases={b: list(env.wrapper.bus_active_phases[b]) for b in bus_names},
        tree_edges=tree_edges,
        tie_edges=tie_edges,
        xfm_edges=xfm_edges,
        der_info=_build_der_info(env),
        cap_buses=cap_buses,
    )


def build_ieee123_layout(env: ActiveDistributionNetworkEnv) -> FeederGraphSpec:
    """Deterministic non-overlapping radial tree layout for the multi-voltage IEEE 123-bus feeder."""
    bus_names = [b for b in env.wrapper.all_buses if b != env.wrapper.slack_bus]
    tree_edges_z, tie_edges, xfm_edges, cap_buses = _query_circuit_topology(env.wrapper.slack_bus)
    root_bus = "bus150" if "bus150" in bus_names else bus_names[0]

    adj: Dict[str, List[str]] = {b: [] for b in bus_names}
    for u, v, _, _, _ in tree_edges_z:
        if u in adj and v in adj:
            adj[u].append(v)
            adj[v].append(u)
    for u, v, _ in xfm_edges:
        if u in adj and v in adj:
            adj[u].append(v)
            adj[v].append(u)

    # Build BFS spanning tree rooted at bus150
    parent: Dict[str, str] = {}
    children: Dict[str, List[str]] = {b: [] for b in bus_names}
    depth: Dict[str, int] = {root_bus: 0}
    q = deque([root_bus])
    seen: Set[str] = {root_bus}
    while q:
        cur = q.popleft()
        for nb in sorted(adj[cur]):
            if nb not in seen:
                seen.add(nb)
                parent[nb] = cur
                children[cur].append(nb)
                depth[nb] = depth[cur] + 1
                q.append(nb)

    # Compute subtree sizes to order major trunks cleanly and assign leaf spans
    sub_size: Dict[str, int] = {}

    def _dfs_size(u: str) -> int:
        if not children[u]:
            sub_size[u] = 1
            return 1
        s = sum(_dfs_size(c) for c in children[u])
        sub_size[u] = s
        # Sort children so largest trunk stays near center/consistent order
        children[u].sort(key=lambda c: (-sub_size[c], c))
        return s

    _dfs_size(root_bus)

    coords: Dict[str, Tuple[float, float]] = {}
    leaf_cursor = [0.0]

    def _assign_pos(u: str) -> float:
        d = depth.get(u, 0)
        if not children[u]:
            y = leaf_cursor[0]
            leaf_cursor[0] += 1.0
            coords[u] = (float(d), y)
            return y
        ys = [_assign_pos(c) for c in children[u]]
        y = float(np.mean(ys))
        coords[u] = (float(d), y)
        return y

    _assign_pos(root_bus)
    for b in bus_names:
        coords.setdefault(b, (0.0, leaf_cursor[0] + 1.0))

    # Normalize vertical span to a clean aspect ratio (~24 units wide x 14 units tall)
    xs = np.array([coords[b][0] for b in bus_names], dtype=np.float64)
    ys = np.array([coords[b][1] for b in bus_names], dtype=np.float64)
    x_span = max(1.0, float(xs.max() - xs.min()))
    y_span = max(1.0, float(ys.max() - ys.min()))
    for b in bus_names:
        nx = 24.0 * (coords[b][0] - float(xs.min())) / x_span
        ny = 14.0 * (coords[b][1] - float(ys.min())) / y_span
        coords[b] = (nx, ny)

    dist = _compute_elec_distances(root_bus, tree_edges_z, xfm_edges, bus_names)
    tree_edges = [(u, v, nph, lname) for u, v, nph, lname, _ in tree_edges_z]

    return FeederGraphSpec(
        grid_name=env.grid_name,
        root_bus=root_bus,
        bus_names=bus_names,
        bus_coords=coords,
        bus_elec_dist_ohm=dist,
        bus_kv_ln={b: float(env.wrapper.bus_kv_base_ln[b]) for b in bus_names},
        bus_phases={b: list(env.wrapper.bus_active_phases[b]) for b in bus_names},
        tree_edges=tree_edges,
        tie_edges=tie_edges,
        xfm_edges=xfm_edges,
        der_info=_build_der_info(env),
        cap_buses=cap_buses,
    )


def build_feeder_layout(env: ActiveDistributionNetworkEnv) -> FeederGraphSpec:
    if "123" in env.grid_name:
        return build_ieee123_layout(env)
    return build_ieee33_layout(env)


def extract_full_circuit_snapshot(
    env: ActiveDistributionNetworkEnv,
    layout: FeederGraphSpec,
) -> Dict[str, np.ndarray]:
    """Read-only full-feeder snapshot across ALL non-slack buses and lines/transformers."""
    n_bus = len(layout.bus_names)
    v_bus_ph = np.full((n_bus, 3), np.nan, dtype=np.float32)
    v_bus_min = np.full(n_bus, np.nan, dtype=np.float32)
    v_bus_max = np.full(n_bus, np.nan, dtype=np.float32)
    v_bus_worst = np.full(n_bus, 1.0, dtype=np.float32)
    vuf_bus_pct = np.full(n_bus, np.nan, dtype=np.float32)

    alpha = np.exp(1j * 2.0 * np.pi / 3.0)
    alpha2 = alpha * alpha
    converged = bool(dss.Solution.Converged())

    if converged:
        for i, bname in enumerate(layout.bus_names):
            dss.Circuit.SetActiveBus(bname)
            nodes = dss.Bus.Nodes()
            volts = dss.Bus.Voltages()
            kv_ln = layout.bus_kv_ln[bname]
            v_base = kv_ln * 1000.0
            v_cplx = [0j, 0j, 0j]
            present = []
            for idx, n_id in enumerate(nodes):
                ph = int(n_id)
                if 1 <= ph <= 3 and (2 * idx + 1) < len(volts):
                    vc = (float(volts[2 * idx]) + 1j * float(volts[2 * idx + 1])) / v_base
                    v_cplx[ph - 1] = vc
                    v_bus_ph[i, ph - 1] = float(abs(vc))
                    present.append(ph - 1)
            if present:
                vals = v_bus_ph[i, present]
                v_bus_min[i] = float(np.min(vals))
                v_bus_max[i] = float(np.max(vals))
                idx_w = int(np.argmax(np.abs(vals - 1.0)))
                v_bus_worst[i] = float(vals[idx_w])
            if len(present) == 3:
                va, vb, vc = v_cplx
                v1 = (va + alpha * vb + alpha2 * vc) / 3.0
                v2 = (va + alpha2 * vb + alpha * vc) / 3.0
                vuf_bus_pct[i] = float(100.0 * abs(v2) / abs(v1)) if abs(v1) > 1e-6 else 0.0

    # Branch status & loading across tree_edges + tie_edges
    all_lines = [(u, v, nph, ln, False) for u, v, nph, ln in layout.tree_edges] + [
        (u, v, nph, ln, True) for u, v, nph, ln in layout.tie_edges
    ]
    n_br = len(all_lines)
    br_enabled = np.zeros(n_br, dtype=bool)
    br_loading_pct = np.zeros(n_br, dtype=np.float32)
    br_p_kw = np.zeros(n_br, dtype=np.float32)
    br_q_kvar = np.zeros(n_br, dtype=np.float32)

    for k, (_, _, nph, lname, _) in enumerate(all_lines):
        dss.Circuit.SetActiveElement(f"Line.{lname}")
        en = bool(dss.CktElement.Enabled())
        br_enabled[k] = en
        if en and converged:
            norm_amps = float(dss.CktElement.NormalAmps())
            if norm_amps <= 0.0:
                norm_amps = 400.0
            cm = dss.CktElement.CurrentsMagAng()
            max_i = 0.0
            for p_i in range(min(max(1, nph), len(cm) // 2)):
                max_i = max(max_i, float(cm[2 * p_i]))
            br_loading_pct[k] = float(100.0 * max_i / norm_amps)
            pq = dss.CktElement.Powers()
            p_sum = 0.0
            q_sum = 0.0
            for p_i in range(min(max(1, nph), len(pq) // 2)):
                p_sum += float(pq[2 * p_i])
                q_sum += float(pq[2 * p_i + 1])
            br_p_kw[k] = float(p_sum)
            br_q_kvar[k] = float(q_sum)

    return {
        "v_bus_ph": v_bus_ph,
        "v_bus_min": v_bus_min,
        "v_bus_max": v_bus_max,
        "v_bus_worst": v_bus_worst,
        "vuf_bus_pct": vuf_bus_pct,
        "br_enabled": br_enabled,
        "br_loading_pct": br_loading_pct,
        "br_p_kw": br_p_kw,
        "br_q_kvar": br_q_kvar,
    }
