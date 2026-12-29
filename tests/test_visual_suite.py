"""Fast deterministic unit tests for the IEEE TSG visualization & layout helpers."""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from pg_dvmarl_grid.envs.adn_marl_env import ActiveDistributionNetworkEnv
from pg_dvmarl_grid.vis.feeder_layout import (
    build_ieee123_layout,
    build_ieee33_layout,
    extract_full_circuit_snapshot,
)
from pg_dvmarl_grid.vis.plot_tsg_suite import _draw_feeder_snapshot, _voltage_cmap


def test_ieee33_layout_and_snapshot(tmp_path) -> None:
    cfg = {
        "grid_name": "ieee33_unbalanced",
        "horizon": 8,
        "enable_shield": True,
        "stress_mode": "viability_trap",
    }
    env = ActiveDistributionNetworkEnv(cfg)
    env.reset(seed=1, topo_id=0)
    layout = build_ieee33_layout(env)
    assert len(layout.bus_names) == 33
    assert len(layout.tie_edges) == 5
    assert len(layout.der_info) == env.n_act
    assert layout.bus_elec_dist_ohm["bus1"] == 0.0
    assert layout.bus_elec_dist_ohm["bus18"] > layout.bus_elec_dist_ohm["bus6"] > 0.0

    env.step(np.zeros((env.n_act, 2), dtype=np.float32))
    snap = extract_full_circuit_snapshot(env, layout)
    assert snap["v_bus_ph"].shape == (33, 3)
    assert snap["v_bus_worst"].shape == (33,)
    assert snap["br_enabled"].shape == (len(layout.tree_edges) + len(layout.tie_edges),)
    # Verify 2-phase bus22 has NaN phase C and 1-phase bus25 has NaN phases A, B
    b22_i = layout.bus_names.index("bus22")
    b25_i = layout.bus_names.index("bus25")
    assert np.isnan(snap["v_bus_ph"][b22_i, 2])
    assert np.isnan(snap["v_bus_ph"][b25_i, 0]) and np.isnan(snap["v_bus_ph"][b25_i, 1])

    # Smoke test spatial drawing helper
    fig, ax = plt.subplots(figsize=(5, 3))
    layout_dict = {
        "bus_names": layout.bus_names,
        "bus_coords": layout.bus_coords,
        "tree_edges": layout.tree_edges,
        "tie_edges": layout.tie_edges,
        "xfm_edges": layout.xfm_edges,
        "der_info": layout.der_info,
        "root_bus": layout.root_bus,
    }
    _draw_feeder_snapshot(
        ax, layout_dict, snap["v_bus_worst"], snap["br_enabled"], snap["br_loading_pct"],
        _voltage_cmap(), TwoSlopeNorm(vmin=0.92, vcenter=1.0, vmax=1.06),
        title="Smoke Test 33", is_123=False,
    )
    out_png = tmp_path / "smoke33.png"
    fig.savefig(out_png)
    plt.close(fig)
    assert out_png.exists() and out_png.stat().st_size > 1000


def test_ieee123_layout_and_snapshot() -> None:
    cfg = {
        "grid_name": "ieee123",
        "horizon": 8,
        "enable_shield": True,
        "stress_mode": "viability_trap",
    }
    env = ActiveDistributionNetworkEnv(cfg)
    env.reset(seed=1, topo_id=0)
    layout = build_ieee123_layout(env)
    assert len(layout.bus_names) >= 120
    assert "bus610" in layout.bus_names
    assert len(layout.tie_edges) >= 4
    assert len(layout.der_info) == env.n_act
    assert np.isfinite(layout.bus_elec_dist_ohm["bus610"])

    env.step(np.zeros((env.n_act, 2), dtype=np.float32))
    snap = extract_full_circuit_snapshot(env, layout)
    assert snap["v_bus_worst"].shape == (len(layout.bus_names),)
    assert np.all(np.isfinite(snap["v_bus_worst"]))
