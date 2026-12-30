"""Official IEEE European Low Voltage Test Feeder (906-bus, 0.416 kV, 50 Hz) OpenDSS setup.

Preserves the exact official EPRI/IEEE `LineCode.txt`, `Lines.txt`, `Transformers.txt`, and
55 single-phase customer load locations from `Loads.txt`, generating a deterministic snapshot
`Master_snap.dss` + `Loads_snap.txt` suitable for RL episode control (no yearly loadshape files).
"""

from __future__ import annotations

import os
import re
from typing import List, Tuple

_LOAD_LINE_RE = re.compile(
    r"New\s+Load\.(\S+)\s+Phases=1\s+Bus1=(\S+)\s+kV=([0-9.]+)\s+kW=[0-9.]+\s+PF=([0-9.]+)",
    re.IGNORECASE,
)


def parse_eu_lv_load_buses(loads_path: str) -> List[Tuple[str, str, int, float, float]]:
    """Return list of (load_name, bus_name, phase_1to3, kv, pf) from official Loads.txt."""
    items: List[Tuple[str, str, int, float, float]] = []
    with open(loads_path, "r", encoding="utf-8") as f:
        for line in f:
            m = _LOAD_LINE_RE.search(line)
            if not m:
                continue
            lname = m.group(1)
            bus_spec = m.group(2).lower()
            parts = bus_spec.split(".")
            bname = parts[0]
            ph = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
            kv = float(m.group(3))
            pf = float(m.group(4))
            items.append((lname, bname, ph, kv, pf))
    if len(items) < 50:
        raise RuntimeError(f"Expected ~55 loads in {loads_path}, parsed {len(items)}")
    return items


def ensure_ieee_eu_lv_dss(
    circuit_dir: str,
    base_load_kw: float = 7.0,
    vsource_pu: float = 1.005,
) -> Tuple[str, List[str]]:
    """Generate `Loads_snap.txt` and `master.dss` for official IEEE European LV (906-bus).

    Returns:
        (master_dss_path, ordered_customer_bus_names)
    """
    loads_orig = os.path.join(circuit_dir, "Loads.txt")
    for req in ("LineCode.txt", "Lines.txt", "Transformers.txt", "Loads.txt"):
        p = os.path.join(circuit_dir, req)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing official IEEE European LV file: {p}")

    parsed = parse_eu_lv_load_buses(loads_orig)
    loads_snap = os.path.join(circuit_dir, "Loads_snap.txt")
    with open(loads_snap, "w", encoding="utf-8", newline="\n") as f:
        for lname, bname, ph, kv, pf in parsed:
            f.write(
                f"New Load.{lname} Phases=1 Bus1={bname}.{ph} kV={kv:.3f} "
                f"kW={base_load_kw:.3f} PF={pf:.3f} model=1 vminpu=0.80 vmaxpu=1.20\n"
            )

    master_dss = os.path.join(circuit_dir, "master.dss")
    with open(master_dss, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "\n".join(
                [
                    "clear",
                    "Set DefaultBaseFrequency=50",
                    "New circuit.LVTest",
                    f"Edit Vsource.Source BasekV=11 pu={vsource_pu:.4f} ISC3=3000 ISC1=5",
                    "Redirect LineCode.txt",
                    "Redirect Lines.txt",
                    "Redirect Transformers.txt",
                    "Redirect Loads_snap.txt",
                    "Set voltagebases=[11 .416]",
                    "Calcvoltagebases",
                    "solve",
                    "",
                ]
            )
        )

    cust_buses = [bname for _, bname, _, _, _ in parsed]
    return master_dss, cust_buses
