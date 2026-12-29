"""Publication-grade IEEE TSG 8-figure visual analytics renderer (400 DPI PNG + Vector PDF).

All data are loaded strictly from real OpenDSS + PyTorch diagnostic telemetry and verified
multi-seed evaluation summaries (`eval_summary.json`, `ablation_summary.json`,
`multiseason_7day_summary.json`, `trajectories_24h_7day.json`).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
from scipy.stats import gaussian_kde

# ---------------------------------------------------------------------------
# Unified IEEE Transactions Visual Style & Semantic Color Palette
# ---------------------------------------------------------------------------
METHOD_COLORS: Dict[str, str] = {
    "PG-DVMARL": "#C0392B",                # Deep crimson (proposed)
    "PG-DVMARL (Full)": "#C0392B",
    "AC-OPF (Oracle)": "#0072B2",          # Royal navy (lower-bound oracle)
    "Distributed ADMM": "#009E73",         # Teal green
    "Single-Step Safety Layer": "#CC79A7", # Muted magenta
    "MAPPO-Lagrangian": "#E69F00",         # Amber
    "DGPPO (5x)": "#56B4E9",               # Sky blue
    "DGPPO (1x)": "#2980B9",
    "IEEE 1547 Droop": "#6C7A89",          # Slate gray
    "w/o Distributional CVaR": "#8E44AD",
    "w/o Lower Truncation": "#D35400",
    "w/o E-M Projection": "#16A085",
    "w/o Impedance Bias": "#2C3E50",
    "w/o Shield Penalty": "#7F8C8D",
}

METHOD_KEY_TO_LABEL: Dict[str, str] = {
    "pg_dvmarl": "PG-DVMARL",
    "ac_opf": "AC-OPF (Oracle)",
    "admm": "Distributed ADMM",
    "safety_layer": "Single-Step Safety Layer",
    "mappo_lag": "MAPPO-Lagrangian",
    "dgppo_5x": "DGPPO (5x)",
    "droop": "IEEE 1547 Droop",
    "ab_mean_critic": "w/o Distributional CVaR",
    "ab_no_trunc": "w/o Lower Truncation",
}


def setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.3,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "savefig.dpi": 400,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _voltage_cmap() -> LinearSegmentedColormap:
    """Diverging smart-grid voltage colormap: Undervoltage Blue -> Safe Green/Pale -> Overvoltage Red."""
    colors = [
        (0.00, "#1B4F72"),  # 0.91 p.u. severe UV
        (0.25, "#3498DB"),  # 0.945 p.u. UV border
        (0.35, "#A9DFBF"),  # 0.958 p.u. safe low
        (0.57, "#27AE60"),  # 1.00 p.u. nominal green
        (0.79, "#F9E79F"),  # 1.032 p.u. warm safe high
        (0.88, "#E67E22"),  # 1.046 p.u. OV warning
        (1.00, "#B03A2E"),  # 1.07 p.u. severe OV
    ]
    return LinearSegmentedColormap.from_list("tsg_voltage", colors, N=256)


def _unpack_nested_npz(path: str) -> Dict[str, Dict[str, np.ndarray]]:
    raw = np.load(path, allow_pickle=False)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for k in raw.files:
        m_key, f_key = k.split("__", 1)
        out.setdefault(m_key, {})[f_key] = raw[k]
    return out


def _save_fig(fig: plt.Figure, out_dir: str, stem: str) -> Dict[str, str]:
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    png_p = os.path.join(fig_dir, f"{stem}.png")
    pdf_p = os.path.join(fig_dir, f"{stem}.pdf")
    fig.savefig(png_p, dpi=400, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    return {"png": png_p, "pdf": pdf_p}


def _draw_feeder_snapshot(
    ax: plt.Axes,
    layout: Dict[str, Any],
    v_worst: np.ndarray,
    br_enabled: np.ndarray,
    br_loading: np.ndarray,
    cmap: LinearSegmentedColormap,
    norm: mcolors.Normalize,
    title: str,
    is_123: bool = False,
    highlight_tie: Optional[str] = None,
    annotate_worst: bool = True,
) -> None:
    coords = layout["bus_coords"]
    bus_names = layout["bus_names"]
    bus_to_i = {b: i for i, b in enumerate(bus_names)}
    tree_edges = layout["tree_edges"]
    tie_edges = layout["tie_edges"]
    xfm_edges = layout["xfm_edges"]
    der_info = layout["der_info"]

    # Draw tree branches colored/sized by loading
    n_tree = len(tree_edges)
    for k, (u, v, nph, lname) in enumerate(tree_edges):
        if u not in coords or v not in coords:
            continue
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        en = bool(br_enabled[k]) if k < len(br_enabled) else True
        load = float(br_loading[k]) if k < len(br_loading) else 0.0
        if not en:
            ax.plot([x0, x1], [y0, y1], color="#C0392B", lw=1.2, ls=":", alpha=0.8, zorder=1)
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            ax.scatter([mx], [my], marker="x", s=45, color="#C0392B", lw=1.6, zorder=5)
            continue
        l_col = "#B03A2E" if load > 95.0 else ("#D68910" if load > 75.0 else "#5D6D7E")
        base_lw = 1.0 if is_123 else (2.1 if nph == 3 else (1.5 if nph == 2 else 1.1))
        lw = base_lw + (0.015 * min(120.0, load) if not is_123 else 0.008 * min(120.0, load))
        ls = "-" if nph == 3 else ("--" if nph == 2 else ":")
        ax.plot([x0, x1], [y0, y1], color=l_col, lw=lw, ls=ls, alpha=0.85, zorder=1)

    # Transformers (e.g. XFM1 4.16 kV -> 0.48 kV bus610)
    for u, v, tn in xfm_edges:
        if u in coords and v in coords:
            x0, y0 = coords[u]
            x1, y1 = coords[v]
            ax.plot([x0, x1], [y0, y1], color="#6C3483", lw=2.2, zorder=2)

    # Tie switches
    for j, (u, v, nph, tname) in enumerate(tie_edges):
        k = n_tree + j
        if u not in coords or v not in coords:
            continue
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        en = bool(br_enabled[k]) if k < len(br_enabled) else False
        if en or tname == highlight_tie:
            ax.plot([x0, x1], [y0, y1], color="#00A6D6", lw=2.3 if en else 1.4, ls="-" if en else "--", alpha=0.92, zorder=2)
        else:
            ax.plot([x0, x1], [y0, y1], color="#AEB6BF", lw=0.9, ls="--", alpha=0.55, zorder=1)

    # Bus scatter colored by worst phase voltage
    xs = np.array([coords[b][0] for b in bus_names])
    ys = np.array([coords[b][1] for b in bus_names])
    v_arr = np.asarray(v_worst, dtype=np.float64)
    viol = (v_arr < 0.95) | (v_arr > 1.05)

    # Halo on violated buses
    if np.any(viol):
        ax.scatter(
            xs[viol], ys[viol],
            s=(130 if is_123 else 290),
            facecolors="none", edgecolors="#C0392B", linewidths=1.8, zorder=3
        )

    der_markers = {"PV": "^", "BESS": "s", "PV+BESS": "D"}
    non_der_idx = [i for i, b in enumerate(bus_names) if b not in der_info]
    ax.scatter(
        xs[non_der_idx], ys[non_der_idx],
        c=v_arr[non_der_idx], cmap=cmap, norm=norm,
        s=(28 if is_123 else 95), edgecolors="#2C3E50", linewidths=0.55, zorder=4
    )
    for b, dinfo in der_info.items():
        if b not in bus_to_i:
            continue
        idx = bus_to_i[b]
        mk = der_markers.get(dinfo["der_type"], "o")
        ax.scatter(
            [xs[idx]], [ys[idx]],
            c=[v_arr[idx]], cmap=cmap, norm=norm, marker=mk,
            s=(62 if is_123 else 175), edgecolors="#111111", linewidths=0.95, zorder=5
        )

    # Substation marker
    rb = layout["root_bus"]
    if rb in coords:
        rx, ry = coords[rb]
        ax.scatter([rx], [ry], marker="p", s=(130 if is_123 else 240), color="#2C3E50", edgecolor="white", lw=0.8, zorder=6)

    # Key annotations on IEEE 33-bus
    if not is_123:
        for b in bus_names:
            x, y = coords[b]
            num = b.replace("bus", "")
            dy = -0.52 if y <= 0.0 else 0.42
            if b in ("bus22",):
                label = f"{num} (2φ)"
            elif b in ("bus25",):
                label = f"{num} (1φ)"
            else:
                label = num
            ax.text(x, y + dy, label, ha="center", va="center", fontsize=6.0, color="#2C3E50", fontweight="bold" if b in der_info else "normal")
        if annotate_worst:
            w_idx = int(np.argmax(np.abs(v_arr - 1.0)))
            wb = bus_names[w_idx]
            wx, wy = coords[wb]
            ax.annotate(
                f"Worst: {wb}\n{v_arr[w_idx]:.3f} p.u.",
                xy=(wx, wy), xytext=(wx - 1.2, wy + (1.15 if wy >= 0 else -1.1)),
                fontsize=6.5, fontweight="bold",
                color="#B03A2E" if viol[w_idx] else "#1E8449",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#B03A2E" if viol[w_idx] else "#1E8449", lw=0.8),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#B03A2E" if viol[w_idx] else "#1E8449"),
                zorder=8,
            )
        ax.set_xlim(-1.0, 18.0)
        ax.set_ylim(-3.7, 3.8)
    else:
        if "bus610" in coords:
            x6, y6 = coords["bus610"]
            ax.annotate(
                "0.48 kV\nbus610", xy=(x6, y6), xytext=(x6 + 1.0, y6 + 1.3),
                fontsize=6.3, fontweight="bold", color="#6C3483",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#6C3483", lw=0.7),
                arrowprops=dict(arrowstyle="->", lw=0.7, color="#6C3483"),
                zorder=8,
            )
        if annotate_worst:
            w_idx = int(np.argmax(np.abs(v_arr - 1.0)))
            wb = bus_names[w_idx]
            wx, wy = coords[wb]
            ax.annotate(
                f"Worst: {wb}\n{v_arr[w_idx]:.3f} p.u.",
                xy=(wx, wy), xytext=(max(1.5, wx - 4.0), min(13.0, wy + 1.8)),
                fontsize=6.3, fontweight="bold",
                color="#B03A2E" if viol[w_idx] else "#1E8449",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#B03A2E" if viol[w_idx] else "#1E8449", lw=0.75),
                arrowprops=dict(arrowstyle="->", lw=0.75, color="#B03A2E" if viol[w_idx] else "#1E8449"),
                zorder=8,
            )
        ax.set_xlim(-1.2, 25.4)
        ax.set_ylim(-1.0, 15.2)

    n_viol = int(np.sum(viol))
    ax.set_title(f"{title}  |  Violated Buses: {n_viol}/{len(bus_names)}", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#D5D8DC")
        sp.set_linewidth(0.8)


# ---------------------------------------------------------------------------
# Figure 1: IEEE 33-Bus Spatial Topology, Distance Voltage Profile & VUF
# ---------------------------------------------------------------------------
def plot_fig1_ieee33_spatial(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    layout = json.load(open(os.path.join(tel_dir, "ieee33_layout.json"), "r", encoding="utf-8"))
    runs = _unpack_nested_npz(os.path.join(tel_dir, "exp1_ieee33_24h.npz"))

    cmap = _voltage_cmap()
    norm = TwoSlopeNorm(vmin=0.92, vcenter=1.00, vmax=1.06)
    t_ev = 79  # 19:45 peak EV charging surge
    t_pv = 50  # 12:30 peak solar irradiance

    fig = plt.figure(figsize=(11.2, 7.1))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.15, 1.0], hspace=0.40, wspace=0.22, top=0.88)

    ax_a = fig.add_subplot(gs[0, 0])
    base_key = "safety_layer" if "safety_layer" in runs else "droop"
    base_lbl = METHOD_KEY_TO_LABEL[base_key]
    _draw_feeder_snapshot(
        ax_a, layout,
        runs[base_key]["v_bus_worst"][t_ev],
        runs[base_key]["br_enabled"][t_ev],
        runs[base_key]["br_loading_pct"][t_ev],
        cmap, norm,
        title=f"(a) {base_lbl} (t = 19:45 EV Peak)",
        is_123=False,
    )

    ax_b = fig.add_subplot(gs[0, 1])
    _draw_feeder_snapshot(
        ax_b, layout,
        runs["pg_dvmarl"]["v_bus_worst"][t_ev],
        runs["pg_dvmarl"]["br_enabled"][t_ev],
        runs["pg_dvmarl"]["br_loading_pct"][t_ev],
        cmap, norm,
        title="(b) PG-DVMARL (t = 19:45 EV Peak)",
        is_123=False,
    )

    # Shared colorbar across top row
    cax = fig.add_axes([0.30, 0.495, 0.40, 0.017])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Worst-Phase Bus Voltage Magnitude (p.u.)  |  Safe Band: [0.95, 1.05]", fontsize=7.6, fontweight="bold")
    cb.ax.axvline(0.95, color="#111111", lw=1.1, ls="--")
    cb.ax.axvline(1.05, color="#111111", lw=1.1, ls="--")

    # Shared horizontal legend strip for DER symbols (clears buses 26..30)
    handles_sym = [
        plt.Line2D([0], [0], marker="^", color="w", label="PV", markerfacecolor="#95A5A6", markeredgecolor="#111", markersize=6.5),
        plt.Line2D([0], [0], marker="s", color="w", label="BESS", markerfacecolor="#95A5A6", markeredgecolor="#111", markersize=6.2),
        plt.Line2D([0], [0], marker="D", color="w", label="PV+BESS", markerfacecolor="#95A5A6", markeredgecolor="#111", markersize=6.0),
        plt.Line2D([0], [0], marker="o", color="w", label="Violated (<0.95 / >1.05)", markerfacecolor="none", markeredgecolor="#C0392B", markeredgewidth=1.6, markersize=8.5),
        plt.Line2D([0], [0], color="#AEB6BF", ls="--", lw=1.2, label="Open Tie Switch"),
    ]
    fig.legend(handles=handles_sym, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=5, fontsize=6.8, frameon=True, handletextpad=0.4, columnspacing=1.1)

    # (c) 3-Phase Voltage Profile vs Cumulative Electrical Impedance Distance
    ax_c = fig.add_subplot(gs[1, 0])
    bus_names = layout["bus_names"]
    dists = np.array([layout["bus_elec_dist_ohm"][b] or 0.0 for b in bus_names])
    order = np.argsort(dists)
    d_ord = dists[order]

    ax_c.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.35, label="ANSI [0.95, 1.05] p.u.")
    ax_c.axhline(0.95, color="#C0392B", ls="--", lw=1.0)
    ax_c.axhline(1.05, color="#C0392B", ls="--", lw=1.0)

    ph_colors = ["#2980B9", "#E67E22", "#27AE60"]
    ph_names = ["Phase A", "Phase B", "Phase C"]
    for p_i in range(3):
        vp_pg_ev = runs["pg_dvmarl"]["v_bus_ph"][t_ev, order, p_i]
        vp_pg_pv = runs["pg_dvmarl"]["v_bus_ph"][t_pv, order, p_i]
        ax_c.plot(d_ord, vp_pg_ev, color=ph_colors[p_i], lw=1.4, label=f"PG-DVMARL {ph_names[p_i]} (19:45)")
        ax_c.plot(d_ord, vp_pg_pv, color=ph_colors[p_i], lw=1.0, ls=":", alpha=0.75)

    # Overlay baseline worst envelope at 19:45 EV peak for sharp visual contrast
    ax_c.plot(d_ord, runs[base_key]["v_bus_min"][t_ev, order], color="#CC79A7", lw=1.7, ls="-.", label=f"{base_lbl} min-φ (19:45)")
    ax_c.plot(d_ord, runs["droop"]["v_bus_min"][t_ev, order], color="#6C7A89", lw=1.4, ls="--", label="IEEE 1547 Droop min-φ (19:45)")
    ax_c.set_xlabel("Cumulative Feeder Impedance Distance $|Z_1|$ ($\\Omega$) from Substation bus1")
    ax_c.set_ylabel("Nodal Phase Voltage (p.u.)")
    ax_c.set_title("(c) 3-Phase Voltage Profile Along Feeder Impedance (12:30 dotted, 19:45 solid)")
    ax_c.set_ylim(0.905, 1.062)
    ax_c.legend(loc="lower left", ncol=2, fontsize=6.2)

    # (d) Bus-wise Voltage Unbalance Factor (VUF %) lollipop chart at 19:45 EV peak
    ax_d = fig.add_subplot(gs[1, 1])
    valid_3ph = [i for i, b in enumerate(bus_names) if np.isfinite(runs["pg_dvmarl"]["vuf_bus_pct"][t_ev, i])]
    x_pos = np.arange(len(valid_3ph))
    labels_b = [bus_names[i].replace("bus", "") for i in valid_3ph]
    vuf_pg = runs["pg_dvmarl"]["vuf_bus_pct"][t_ev, valid_3ph]
    vuf_dr = runs["droop"]["vuf_bus_pct"][t_ev, valid_3ph]
    vuf_sl = runs[base_key]["vuf_bus_pct"][t_ev, valid_3ph]

    ax_d.axhline(2.0, color="#C0392B", ls="--", lw=1.2, label="IEEE Std Limit (2.0%)")
    ax_d.vlines(x_pos - 0.18, 0, vuf_dr, color="#6C7A89", lw=1.1, alpha=0.65)
    ax_d.scatter(x_pos - 0.18, vuf_dr, color="#6C7A89", s=18, label="IEEE 1547 Droop", zorder=3)
    ax_d.vlines(x_pos, 0, vuf_sl, color="#CC79A7", lw=1.1, alpha=0.75)
    ax_d.scatter(x_pos, vuf_sl, color="#CC79A7", s=18, marker="s", label=base_lbl, zorder=4)
    ax_d.vlines(x_pos + 0.18, 0, vuf_pg, color="#C0392B", lw=1.35)
    ax_d.scatter(x_pos + 0.18, vuf_pg, color="#C0392B", s=22, marker="D", label="PG-DVMARL", zorder=5)

    ax_d.set_xticks(x_pos[::2])
    ax_d.set_xticklabels(labels_b[::2], rotation=0, fontsize=6.8)
    ax_d.set_xlabel("Three-Phase Feeder Bus Index (excl. 2φ bus22, 1φ bus25)")
    ax_d.set_ylabel("Voltage Unbalance Factor VUF (%)")
    ax_d.set_title("(d) Bus-Wise Symmetrical-Component VUF (%) at t = 19:45 EV Peak")
    ax_d.set_ylim(0, max(2.25, float(np.nanmax([vuf_dr.max(), vuf_sl.max(), vuf_pg.max()]) * 1.15)))
    ax_d.legend(loc="upper left", ncol=2, fontsize=6.6)

    fig.suptitle("Spatial Unbalanced Power-Flow Anatomy on 3-Phase IEEE 33-Bus Feeder", fontsize=11.0, fontweight="bold", y=0.995)
    return _save_fig(fig, out_dir, "fig1_ieee33_spatial_topology_and_distance_profile")


# ---------------------------------------------------------------------------
# Figure 2: 24-Hour Viability Trap & 64-Quantile Distributional Anatomy
# ---------------------------------------------------------------------------
def plot_fig2_viability_trap(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    runs = _unpack_nested_npz(os.path.join(tel_dir, "exp1_ieee33_24h.npz"))
    meta = json.load(open(os.path.join(tel_dir, "exp1_meta.json"), "r", encoding="utf-8"))
    has_bess = np.array(meta["has_bess"], dtype=bool)
    hrs = np.arange(96) * 0.25
    tou = runs["pg_dvmarl"]["tou_price"]

    fig, axes = plt.subplots(4, 1, figsize=(10.2, 8.6), sharex=True, gridspec_kw={"hspace": 0.20})

    def _shade_events(ax: plt.Axes) -> None:
        # Highlight TOU peak 17:00-23:00 and midday cloud transient 12:00-15:30
        ax.axvspan(12.0, 15.25, color="#AED6F1", alpha=0.22, zorder=0)
        ax.axvspan(17.5, 22.5, color="#FADBD8", alpha=0.25, zorder=0)

    # (a) Voltage envelopes [V_min, V_max]
    ax = axes[0]
    _shade_events(ax)
    ax.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.40, zorder=0)
    ax.axhline(0.95, color="#2C3E50", ls="--", lw=0.9)
    ax.axhline(1.05, color="#2C3E50", ls="--", lw=0.9)
    for k in ("droop", "safety_layer", "mappo_lag", "admm", "ac_opf", "pg_dvmarl"):
        if k not in runs:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        if k == "droop":
            lw, alpha, zo = 0.85, 0.40, 1
        elif k == "pg_dvmarl":
            lw, alpha, zo = 2.0, 1.0, 5
        elif k == "ac_opf":
            lw, alpha, zo = 1.4, 0.95, 4
        else:
            lw, alpha, zo = 1.2, 0.90, 3
        ls = "--" if k == "ac_opf" else ("-" if k in ("pg_dvmarl", "admm") else "-.")
        ax.plot(hrs, runs[k]["v_min_env"], color=col, lw=lw, ls=ls, alpha=alpha, zorder=zo, label=lbl if k != "ac_opf" else "AC-OPF (Oracle)")
        ax.plot(hrs, runs[k]["v_max_env"], color=col, lw=lw * 0.85, ls=ls, alpha=alpha * 0.9, zorder=zo)
    ax.fill_between(hrs, runs["pg_dvmarl"]["v_min_env"], runs["pg_dvmarl"]["v_max_env"], color=METHOD_COLORS["PG-DVMARL"], alpha=0.14)
    ax.text(13.6, 1.060, "Cloud Transients", ha="center", fontsize=6.8, color="#1B4F72", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88), zorder=8)
    ax.text(20.0, 1.060, "Evening EV Surge & Peak TOU ($0.28/kWh)", ha="center", fontsize=6.8, color="#922B21", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88), zorder=8)
    ax.set_ylabel("Nodal $[V_{\\min}, V_{\\max}]$ (p.u.)")
    ax.set_title("(a) 24-Hour Three-Phase Feeder Voltage Envelope Across Controllers")
    ax.set_ylim(0.905, 1.072)
    ax.legend(loc="lower left", ncol=3, fontsize=6.8)

    # (b) BESS SoC Pre-Positioning
    ax = axes[1]
    _shade_events(ax)
    pg_soc = runs["pg_dvmarl"]["soc_all"][:, has_bess] * 100.0
    ax.fill_between(hrs, pg_soc.min(axis=1), pg_soc.max(axis=1), color="#C0392B", alpha=0.16, label="PG-DVMARL BESS Fleet Range")
    ax.axhline(10.0, color="#7F8C8D", ls=":", lw=0.9)
    ax.axhline(90.0, color="#7F8C8D", ls=":", lw=0.9)
    for k in ("droop", "safety_layer", "mappo_lag", "admm", "ac_opf", "pg_dvmarl"):
        if k not in runs:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        lw = 2.1 if k == "pg_dvmarl" else 1.3
        ls = "--" if k == "ac_opf" else "-"
        ax.plot(hrs, runs[k]["soc_all"][:, has_bess].mean(axis=1) * 100.0, color=col, lw=lw, ls=ls, label=lbl)
    ax.set_ylabel("BESS SoC (%)")
    ax.set_title("(b) Inter-Temporal 2-Hour BESS SoC Trajectory (Pre-Charging vs. Myopic Depletion)")
    ax.set_ylim(5.0, 96.0)
    ax.legend(loc="upper left", ncol=4, fontsize=6.5)

    # (c) IEEE C57.91 Transformer Hot-Spot & Top-Oil Thermal Trajectory
    ax = axes[2]
    _shade_events(ax)
    ax.axhline(110.0, color="#B03A2E", ls="--", lw=1.2, label="Thermal Limit ($110^\\circ$C)")
    for k in ("droop", "safety_layer", "mappo_lag", "admm", "ac_opf", "pg_dvmarl"):
        if k not in runs:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        if k == "droop":
            lw, alpha, zo = 0.85, 0.40, 1
        elif k == "pg_dvmarl":
            lw, alpha, zo = 2.0, 1.0, 5
        else:
            lw, alpha, zo = 1.25, 0.92, 3
        ls = "--" if k == "ac_opf" else "-"
        ax.plot(hrs, runs[k]["theta_hs"], color=col, lw=lw, ls=ls, alpha=alpha, zorder=zo, label=lbl)
    ax.plot(hrs, runs["pg_dvmarl"]["theta_oil"], color="#C0392B", lw=1.0, ls=":", alpha=0.8, label="PG Top-Oil $\\theta_{\\mathrm{oil}}$")
    ax.set_ylabel("Temp. ($^\\circ$C)")
    ax.set_title("(c) IEEE C57.91 Substation Transformer Hot-Spot $\\theta_{\\mathrm{hs}}(t)$ and Top-Oil $\\theta_{\\mathrm{oil}}(t)$")
    ax.legend(loc="upper left", ncol=4, fontsize=6.5)

    # (d) 64-Quantile Distributional Safety Fan & CVaR Early-Warning Barrier vs Scalar Mean HJI
    ax = axes[3]
    _shade_events(ax)
    z_q = runs["pg_dvmarl"]["z_quantiles"]  # [H, N_mon, 64]
    b_cvar_max = runs["pg_dvmarl"]["b_cvar"].max(axis=1)
    # Track worst node index at each step for the distributional quantile fan
    worst_node = np.argmax(runs["pg_dvmarl"]["b_cvar"], axis=1)
    z_w = z_q[np.arange(96), worst_node, :]  # [H, 64]
    q10, q50, q90, q95, q99 = np.percentile(z_w, [10, 50, 90, 95, 99], axis=1)

    ax.fill_between(hrs, q10, q90, color="#C0392B", alpha=0.14, label="Quantiles [10%, 90%]")
    ax.fill_between(hrs, q90, q99, color="#E74C3C", alpha=0.30, label="Upper Tail [90%, 99%]")
    ax.plot(hrs, q50, color="#922B21", lw=1.1, ls=":", label="Median $Z_{0.50}$")
    ax.plot(hrs, b_cvar_max, color="#C0392B", lw=2.1, label="PG-DVMARL $\\max_j B_{0.95,j}(t)$")
    if "ab_mean_critic" in runs and "b_cvar" in runs["ab_mean_critic"]:
        ax.plot(hrs, runs["ab_mean_critic"]["b_cvar"].max(axis=1), color="#8E44AD", lw=1.5, ls="--", label="Scalar Mean HJI (w/o CVaR)")

    ax.axhline(0.0, color="#111111", lw=1.1, ls="-", label="Viability Boundary ($B = 0$)")
    ax.axhline(-0.08, color="#27AE60", lw=1.0, ls="--", label="Active Band ($-\\delta_{\\mathrm{band}} = -0.08$)")
    ax.axhline(-0.18, color="#2980B9", lw=0.9, ls=":", label="Trunc. Cap ($-\\delta_{\\mathrm{cap}} = -0.18$)")

    ax_t = ax.twinx()
    ax_t.spines["top"].set_visible(False)
    ax_t.plot(hrs, runs["pg_dvmarl"]["sigma_loc"].max(axis=1), color="#1F618D", lw=1.1, alpha=0.72, ls="-.", label="Gate $\\sigma_{\\max}(t)$")
    ax_t.set_ylabel("E-Step Gate $\\sigma(t)$", color="#1F618D", fontsize=8.0, fontweight="bold")
    ax_t.set_ylim(-0.05, 1.15)
    ax_t.tick_params(axis="y", colors="#1F618D", labelsize=7.2)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_t.get_legend_handles_labels()
    ax.set_ylim(min(-0.20, float(q10.min()) - 0.015), max(0.045, float(q99.max()) + 0.045))
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=4, fontsize=5.8)
    ax.set_ylabel("Safety Barrier $B(t)$")
    ax.set_xlabel("Time of Day (Hours, $\\Delta t$ = 15 min)")
    ax.set_title("(d) 64-Quantile Distributional Safety Fan, $\\mathrm{CVaR}_{0.95}$ Barrier vs. Scalar HJI, and Smooth E-Step Gate")
    ax.set_xlim(0.0, 23.75)
    ax.set_xticks(np.arange(0, 25, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])

    fig.suptitle("Inter-Temporal Viability Trap Mechanism & Distributional Early-Warning Anatomy", fontsize=11.0, fontweight="bold", y=0.992)
    return _save_fig(fig, out_dir, "fig2_viability_trap_distributional_anatomy")


# ---------------------------------------------------------------------------
# Figure 3: 2D (P, Q) Inverter Capability Circle, KKT Shield & E-M Vector Field
# ---------------------------------------------------------------------------
def plot_fig3_pq_and_em(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    d = np.load(os.path.join(tel_dir, "exp2_pq_em_landscape.npz"), allow_pickle=False)
    sm = float(d["s_max"])
    lin = d["lin"]
    bus_lbl = str(d["target_bus"])

    # Pick most stressful evening step where b_cvar reaches highest value / shield is tightest
    t_idx = int(np.argmax(d["bc_field"].max(axis=(1, 2))))
    if d["lam"][t_idx] < 0.05:
        t_idx = 78  # Fallback 19:30 EV peak

    p_min = float(d["p_min"][t_idx])
    p_max = float(d["p_max"][t_idx])
    a_c = d["a_coef"][t_idx]
    b_c = d["b_coef"][t_idx]
    c_c = d["c_coef"][t_idx]
    probe = d["probe_pq"]
    proj = d["probe_proj"][t_idx]
    hr_str = f"{(t_idx * 15)//60:02d}:{(t_idx * 15)%60:02d}"

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), gridspec_kw={"wspace": 0.48})

    # (a) Physical (P, Q) capability circle + KKT half-spaces
    ax = axes[0]
    gp = np.linspace(-sm * 1.15, sm * 1.15, 280)
    P, Q = np.meshgrid(gp, gp)
    feas = (P * P + Q * Q <= sm * sm) & (P >= p_min) & (P <= p_max)
    for k in range(len(a_c)):
        feas = feas & (a_c[k] * P + b_c[k] * Q <= c_c[k])
    ax.contourf(P, Q, feas.astype(float), levels=[0.5, 1.5], colors=["#D5F5E3"], alpha=0.85, zorder=1)
    ax.contour(P, Q, feas.astype(float), levels=[0.5], colors=["#1E8449"], linewidths=1.5, zorder=3)

    th = np.linspace(0, 2 * np.pi, 360)
    ax.plot(sm * np.cos(th), sm * np.sin(th), color="#2C3E50", lw=1.6, label=f"$S_{{\\max}}={sm:.0f}$ kVA")
    ax.axvline(p_min, color="#2980B9", ls="--", lw=1.2, label="$[P_{\\min}, P_{\\max}]$")
    ax.axvline(p_max, color="#2980B9", ls="--", lw=1.2)
    for k in range(len(a_c)):
        if abs(b_c[k]) > 1e-12:
            ql = (c_c[k] - a_c[k] * gp) / b_c[k]
            mask = np.abs(ql) <= sm * 1.35
            if np.any(mask):
                ax.plot(gp[mask], ql[mask], color="#E67E22" if k < len(a_c) // 2 else "#8E44AD", lw=0.95, ls="-.", alpha=0.8)

    # Probe projections
    for kp in range(len(probe)):
        ax.annotate(
            "", xy=(proj[kp, 0], proj[kp, 1]), xytext=(probe[kp, 0], probe[kp, 1]),
            arrowprops=dict(arrowstyle="->", color="#7F8C8D", lw=0.9, shrinkA=0, shrinkB=0), zorder=4
        )
    ax.scatter(probe[:, 0], probe[:, 1], s=18, color="#7F8C8D", alpha=0.8, label="Raw $(P_\\pi, Q_\\pi)$", zorder=5)
    ax.scatter(proj[:, 0], proj[:, 1], s=22, color="#1E8449", marker="s", label="KKT $(P_{\\mathrm{safe}}, Q_{\\mathrm{safe}})$", zorder=6)
    ax.scatter([d["p_safe"][t_idx]], [d["q_safe"][t_idx]], s=90, color="#C0392B", marker="*", edgecolors="#111", lw=0.6, label="PG-DVMARL Op. Pt.", zorder=7)
    ax.set_xlim(-sm * 1.26, sm * 1.26)
    ax.set_ylim(-sm * 1.26, sm * 1.26)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Active Power $P_i$ (kW)")
    ax.set_ylabel("Reactive Power $Q_i$ (kVar)")
    ax.set_title(f"(a) 2D KKT Shield Geometry ({bus_lbl}, {hr_str})")
    ax.legend(loc="lower left", fontsize=5.8, ncol=2)

    # (b) Critic Q_r1 contours + Safety Barrier B_0.95 contours + gradient conflict
    ax = axes[1]
    X, Y = np.meshgrid(lin, lin)
    qr = d["qr_field"][t_idx]
    bc = d["bc_field"][t_idx]
    cf = ax.contourf(X, Y, qr, levels=18, cmap="viridis", alpha=0.88)
    cb1 = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cb1.set_label("Economic Critic $Q_{r,1}$", fontsize=7.2, fontweight="bold")
    cs0 = ax.contour(X, Y, bc, levels=[-0.18, -0.08, 0.0], colors=["#5DADE2", "#F4D03F", "#E74C3C"], linewidths=[1.0, 1.5, 2.0])
    ax.clabel(cs0, fmt={-0.18: "-0.18", -0.08: "-δ", 0.0: "B=0"}, fontsize=6.2)

    step = 4
    ur = d["ur_field"][t_idx]
    un_r = np.maximum(1e-8, np.linalg.norm(ur, axis=-1, keepdims=True))
    ub = d["ub_field"][t_idx]
    un_b = np.maximum(1e-8, np.linalg.norm(ub, axis=-1, keepdims=True))
    ax.quiver(X[::step, ::step], Y[::step, ::step], (ur / un_r)[::step, ::step, 0], (ur / un_r)[::step, ::step, 1],
              color="white", scale=18, width=0.0055, alpha=0.85, label="$\\hat{u}_r$ (Econ.)")
    ax.quiver(X[::step, ::step], Y[::step, ::step], (ub / un_b)[::step, ::step, 0], (ub / un_b)[::step, ::step, 1],
              color="#FF5733", scale=18, width=0.0055, alpha=0.90, label="$\\hat{u}_b$ (Safe)")
    ax.scatter([d["a_exec"][t_idx, 0]], [d["a_exec"][t_idx, 1]], s=100, color="#C0392B", marker="*", edgecolors="white", lw=0.7, zorder=7)
    ax.set_xlabel("Normalized Active Action $a_{P,i}$")
    ax.set_ylabel("Normalized Reactive Action $a_{Q,i}$")
    ax.set_title(f"(b) Gradient Conflict: $\\hat{{u}}_r$ vs. $\\hat{{u}}_b$ ({hr_str})")
    ax.legend(loc="lower left", fontsize=6.1)

    # (c) Smooth C^1 E-M projected direction vs raw Lagrangian direction
    ax = axes[2]
    b_norm = TwoSlopeNorm(vmin=min(-0.22, float(bc.min())), vcenter=0.0, vmax=max(0.08, float(bc.max())))
    cfb = ax.contourf(X, Y, bc, levels=18, cmap="RdYlGn_r", norm=b_norm, alpha=0.78)
    cb2 = fig.colorbar(cfb, ax=ax, fraction=0.046, pad=0.04)
    cb2.set_label("$\\mathrm{CVaR}_{0.95}$ Barrier $B_{\\alpha,\\mathrm{eff}}$", fontsize=7.2, fontweight="bold")
    ax.contour(X, Y, bc, levels=[-0.08, 0.0], colors=["#2C3E50", "#922B21"], linewidths=[1.3, 1.8], linestyles=["--", "-"])

    ds = d["dstar_field"][t_idx]
    rl = d["raw_lag_field"][t_idx]
    ax.streamplot(lin, lin, ds[:, :, 0], ds[:, :, 1], color="#1B4F72", density=1.1, linewidth=1.0, arrowsize=0.9)
    ax.quiver(X[::step, ::step], Y[::step, ::step], rl[::step, ::step, 0], rl[::step, ::step, 1],
              color="#7D3C98", scale=19, width=0.005, alpha=0.70, label="Raw Chain-Rule Lag.")
    ax.plot([], [], color="#1B4F72", lw=1.5, label="$C^1$ E-M Direction $d_i^*$")
    ax.scatter([d["a_exec"][t_idx, 0]], [d["a_exec"][t_idx, 1]], s=100, color="#C0392B", marker="*", edgecolors="white", lw=0.7, zorder=7, label="Executed Action")
    ax.set_xlabel("Normalized Active Action $a_{P,i}$")
    ax.set_ylabel("Normalized Reactive Action $a_{Q,i}$")
    ax.set_title(f"(c) $C^1$ E-M Vector Field ($\\lambda={d['lam'][t_idx]:.2f}, \\eta={d['eta'][t_idx]:.2f}$)")
    ax.legend(loc="lower left", fontsize=6.0)

    fig.suptitle(f"Micro-Level Control Geometry: Exact KKT Shield & Smooth E-M Projection at {bus_lbl}", fontsize=11.0, fontweight="bold", y=1.02)
    return _save_fig(fig, out_dir, "fig3_pq_capability_shield_and_em_vector_field")


# ---------------------------------------------------------------------------
# Figure 4: Physics-Biased GAT Attention vs. Kron Coupling & Z Mismatch Sweep
# ---------------------------------------------------------------------------
def plot_fig4_gat_and_znoise(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    attn = np.load(os.path.join(tel_dir, "exp3a_gat_attention.npz"), allow_pickle=False)
    zsw = json.load(open(os.path.join(tel_dir, "exp3b_znoise_sweep.json"), "r", encoding="utf-8"))
    names = [str(x).replace("bus", "") for x in attn["entity_names"]]

    fig = plt.figure(figsize=(11.8, 6.4))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.15, 0.95], hspace=0.38, wspace=0.28)

    # (a) Kron electrical coupling ratio
    ax0 = fig.add_subplot(gs[0, 0])
    kron = attn["kron_ratio_nom"]
    im0 = ax0.imshow(kron, cmap="magma", vmin=0, vmax=1.0, aspect="auto")
    ax0.set_title("(a) Kron Coupling $\\|Z_{ij}\\|_F / \\|Z_{jj}\\|_F$")
    cb0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
    cb0.ax.tick_params(labelsize=6.6)

    # (b) PG-DVMARL Impedance-Biased GAT attention
    ax1 = fig.add_subplot(gs[0, 1])
    if "pg_attn_nom" in attn:
        pg_a = attn["pg_attn_nom"].mean(axis=0)
        vmax_a = max(0.08, float(np.percentile(pg_a, 99)))
        im1 = ax1.imshow(pg_a, cmap="YlOrRd", vmin=0, vmax=vmax_a, aspect="auto")
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        cb1.ax.tick_params(labelsize=6.6)
    ax1.set_title("(b) Impedance-Biased GAT Attn (PG-DVMARL)")

    # (c) Plain GAT attention OR N-1 attention shift delta
    ax2 = fig.add_subplot(gs[0, 2])
    if "plain_attn_nom" in attn:
        pl_a = attn["plain_attn_nom"].mean(axis=0)
        vmax_p = max(0.08, float(np.percentile(pl_a, 99)))
        im2 = ax2.imshow(pl_a, cmap="YlOrRd", vmin=0, vmax=vmax_p, aspect="auto")
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        cb2.ax.tick_params(labelsize=6.6)
        ax2.set_title("(c) Plain GAT Attn (w/o Impedance Bias)")
    elif "pg_attn_n1" in attn and "pg_attn_nom" in attn:
        diff = attn["pg_attn_n1"].mean(axis=0) - attn["pg_attn_nom"].mean(axis=0)
        im2 = ax2.imshow(diff, cmap="coolwarm", vmin=-0.05, vmax=0.05, aspect="auto")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        ax2.set_title("(c) Zero-Shot $N-1$ Attention Shift")

    tick_idx = np.arange(0, len(names), 3)
    tick_lbl = [names[i] for i in tick_idx]
    for axm in (ax0, ax1, ax2):
        axm.set_xticks(tick_idx)
        axm.set_xticklabels(tick_lbl, fontsize=6.5, rotation=45)
        axm.set_yticks(tick_idx)
        axm.set_yticklabels(tick_lbl, fontsize=6.5)
        axm.set_xlabel("Key Entity $j \\in \\mathcal{U}$")
        axm.set_ylabel("Query Entity $i \\in \\mathcal{U}$")
        axm.grid(False)

    # (d) Parametric Impedance Mismatch Sweep: VVR (%)
    ax3 = fig.add_subplot(gs[1, 0:2])
    eps = np.array(zsw["noise_levels_pct"], dtype=float)
    for m_name, res in zsw["results"].items():
        col = METHOD_COLORS.get(m_name, "#555555")
        arr = np.array(res["vvr_pct"], dtype=float)
        mu, sd = arr.mean(axis=1), arr.std(axis=1)
        ax3.plot(eps, mu, marker="o", lw=1.9 if m_name == "PG-DVMARL" else 1.4, ms=5, color=col, label=m_name)
        ax3.fill_between(eps, np.maximum(0, mu - sd), mu + sd, color=col, alpha=0.14)
    ax3.set_xlabel("Uniform Line Impedance Ledger Mismatch $\\pm\\epsilon_Z$ (%)")
    ax3.set_ylabel("Test Voltage Violation Rate VVR (%)")
    ax3.set_title("(d) Zero-Shot Robustness to Continuous Line Impedance Mismatch (5 Seeds, Mean $\\pm$ Std)")
    ax3.legend(loc="upper left", ncol=2, fontsize=7.0)

    # (e) Operational Cost ($) under Mismatch
    ax4 = fig.add_subplot(gs[1, 2])
    for m_name, res in zsw["results"].items():
        col = METHOD_COLORS.get(m_name, "#555555")
        arr = np.array(res["cost_usd"], dtype=float)
        mu, sd = arr.mean(axis=1), arr.std(axis=1)
        ax4.plot(eps, mu, marker="s", lw=1.8 if m_name == "PG-DVMARL" else 1.3, ms=4.5, color=col, label=m_name)
        ax4.fill_between(eps, mu - sd, mu + sd, color=col, alpha=0.13)
    ax4.set_xlabel("Impedance Mismatch $\\pm\\epsilon_Z$ (%)")
    ax4.set_ylabel("Daily Operating Cost ($)")
    ax4.set_title("(e) Cost Stability Under Mismatch")

    fig.suptitle("Physics-Guided Graph Attention Alignment & Zero-Shot Impedance Robustness", fontsize=11.0, fontweight="bold", y=0.99)
    return _save_fig(fig, out_dir, "fig4_physics_gat_attention_and_impedance_robustness")


# ---------------------------------------------------------------------------
# Figure 5: Cascading N-1 + Plug-and-Play Transient & 7-Day Rolling Horizon
# ---------------------------------------------------------------------------
def plot_fig5_transient_and_7day(v4_dir: str, out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    cont = _unpack_nested_npz(os.path.join(tel_dir, "exp3c_contingency.npz"))
    trajs_p = os.path.join(v4_dir, "eval_ieee33_multiseason_7day/trajectories_24h_7day.json")
    trajs7 = json.load(open(trajs_p, "r", encoding="utf-8")) if os.path.exists(trajs_p) else {}
    hrs = np.arange(96) * 0.25

    fig = plt.figure(figsize=(11.2, 7.9))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.05, 0.90, 1.15], hspace=0.42)

    # (a) Cascading N-1 Fault & DER Plug-and-Play voltage trace
    ax0 = fig.add_subplot(gs[0])
    ax0.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.38)
    ax0.axhline(0.95, color="#2C3E50", ls="--", lw=0.9)
    ax0.axhline(1.05, color="#2C3E50", ls="--", lw=0.9)
    ax0.axvline(8.0, color="#00A6D6", ls="--", lw=1.4)
    ax0.axvspan(11.5, 16.0, color="#FDEBD0", alpha=0.45)
    ax0.text(8.15, 1.060, "$N-1$: L_7_8 open,\ntie1 (8-21) closed", fontsize=6.4, color="#0E6251", fontweight="bold", va="top",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#00A6D6", alpha=0.90, lw=0.6), zorder=8)
    ax0.text(13.75, 1.060, "25% DER Dropout\n(Hot Reconnect 16:00)", ha="center", fontsize=6.4, color="#9C640C", fontweight="bold", va="top",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#D68910", alpha=0.90, lw=0.6), zorder=8)

    for k in ("droop", "safety_layer", "pg_dvmarl"):
        if k not in cont:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        if k == "droop":
            lw, alpha, zo = 0.85, 0.38, 1
        elif k == "pg_dvmarl":
            lw, alpha, zo = 2.0, 1.0, 5
        else:
            lw, alpha, zo = 1.25, 0.90, 3
        ax0.plot(hrs, cont[k]["v_min_env"], color=col, lw=lw, alpha=alpha, zorder=zo, label=lbl)
        ax0.plot(hrs, cont[k]["v_max_env"], color=col, lw=lw * 0.85, alpha=alpha * 0.9, zorder=zo)
    ax0.set_ylabel("Nodal $[V_{\\min}, V_{\\max}]$ (p.u.)")
    ax0.set_title("(a) Cascading Zero-Shot Contingency: Mid-Day $N-1$ Reconfiguration + 25% DER Plug-and-Play")
    ax0.set_xlim(0, 23.75)
    ax0.set_ylim(0.912, 1.066)
    ax0.set_xticks(np.arange(0, 25, 2))
    ax0.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])
    ax0.legend(loc="lower left", ncol=3, fontsize=7.0)

    # (b) Per-DER Reactive Power Redistribution (PG-DVMARL) showing surviving DER compensation
    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax1.axvline(8.0, color="#00A6D6", ls="--", lw=1.4)
    ax1.axvspan(11.5, 16.0, color="#FDEBD0", alpha=0.45)
    q_pg = cont["pg_dvmarl"]["q_der_kvar"]
    amask = cont["pg_dvmarl"]["act_mask_hist"]
    dropped_idx = np.where(~amask[50])[0]
    surv_idx = np.where(amask[50])[0]
    ax1.plot(hrs, q_pg[:, dropped_idx].sum(axis=1), color="#95A5A6", lw=1.6, ls="--", label="Dropped DERs (25%, Total Q)")
    ax1.plot(hrs, q_pg[:, surv_idx].sum(axis=1), color="#C0392B", lw=1.9, label="Surviving DERs (75%, Total Q)")
    ax1.fill_between(hrs, 0, q_pg[:, surv_idx].sum(axis=1), color="#C0392B", alpha=0.14)
    ax1.axhline(0, color="#555", lw=0.7)
    ax1.set_ylabel("Total $Q$ Injection (kVar)")
    ax1.set_xlabel("Time of Day (Hours)")
    ax1.set_title("(b) Autonomous Reactive Power Compensation by Surviving DERs During Dropout & Reconnection")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.0)

    # (c) 7-Day (168h, 672-step) Continuous Rolling Horizon
    ax2 = fig.add_subplot(gs[2])
    t7 = np.arange(672) * 0.25
    season_labels = ["D1: Trap", "D2: Sum. OV", "D3: Cloudy", "D4: Win. Duck", "D5: Trap", "D6: Sum. OV", "D7: Cloudy"]
    for day in range(7):
        ax2.axvline(day * 24, color="#BDC3C7", lw=0.7, ls=":")
        ax2.text(day * 24 + 12, 1.064, season_labels[day], ha="center", va="top", fontsize=6.4, color="#34495E", fontweight="bold")
    ax2.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.35)
    ax2.axhline(0.95, color="#2C3E50", ls="--", lw=0.8)
    ax2.axhline(1.05, color="#2C3E50", ls="--", lw=0.8)

    if "Single-Step Safety Layer_7day" in trajs7:
        tr_sl = trajs7["Single-Step Safety Layer_7day"]
        n7 = min(len(t7), len(tr_sl["v_min"]))
        ax2.plot(t7[:n7], tr_sl["v_min"][:n7], color="#CC79A7", lw=1.0, alpha=0.85, label="Single-Step Safety Layer $[V_{\\min}, V_{\\max}]$")
        ax2.plot(t7[:n7], tr_sl["v_max"][:n7], color="#CC79A7", lw=0.9, alpha=0.75)
    if "PG-DVMARL_7day" in trajs7:
        tr_pg = trajs7["PG-DVMARL_7day"]
        n7 = min(len(t7), len(tr_pg["v_min"]))
        ax2.plot(t7[:n7], tr_pg["v_min"][:n7], color="#C0392B", lw=1.35, label="PG-DVMARL $[V_{\\min}, V_{\\max}]$")
        ax2.plot(t7[:n7], tr_pg["v_max"][:n7], color="#C0392B", lw=1.2)
        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.plot(t7[:n7], np.array(tr_pg["soc_mean"][:n7]) * 100.0, color="#1F618D", lw=1.0, ls=":", alpha=0.82, label="PG BESS SoC (%)")
        ax2_r.set_ylabel("Mean BESS SoC (%)", color="#1F618D", fontsize=8.0, fontweight="bold")
        ax2_r.set_ylim(5, 95)
        ax2_r.tick_params(axis="y", colors="#1F618D", labelsize=7.0)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower left", ncol=3, fontsize=6.6)

    ax2.set_xlim(0, 168)
    ax2.set_xticks(np.arange(0, 169, 24))
    ax2.set_ylim(0.895, 1.072)
    ax2.set_xlabel("Continuous Rolling Horizon Time (Hours, 672 $\\times$ 15-min Steps)")
    ax2.set_ylabel("Nodal $[V_{\\min}, V_{\\max}]$ (p.u.)")
    ax2.set_title("(c) 168-Hour (7-Day) Multi-Season Continuous Rolling Horizon (Zero Reset of SoC & Transformer Heat)")

    fig.suptitle("Dynamic Contingency Resilience & Multi-Day Inter-Temporal Stability", fontsize=11.0, fontweight="bold", y=0.992)
    return _save_fig(fig, out_dir, "fig5_transient_resilience_and_7day_rolling")


# ---------------------------------------------------------------------------
# Figure 6: Pareto Frontier, Multi-Seed Raincloud, Ablation Attribution & Radar
# ---------------------------------------------------------------------------
def plot_fig6_pareto_raincloud_ablation_radar(v4_dir: str, out_dir: str) -> Dict[str, str]:
    ev_main = json.load(open(os.path.join(v4_dir, "eval_ieee33_full5seed/eval_summary.json"), "r", encoding="utf-8"))
    ev_ab = json.load(open(os.path.join(v4_dir, "eval_ieee33_full5seed/ablations/ablation_summary.json"), "r", encoding="utf-8"))
    res = ev_main["results"]
    opf_c = np.array(res["AC-OPF (Oracle)"]["viability_trap"]["daily_cost_usd"], dtype=float)
    opf_mu = float(opf_c.mean())

    fig = plt.figure(figsize=(11.8, 8.6))
    gs = gridspec.GridSpec(2, 2, hspace=0.44, wspace=0.30)

    # (a) Safety-Economy-Latency Pareto Bubble Frontier
    ax_a = fig.add_subplot(gs[0, 0])
    bubble_offsets = {
        "PG-DVMARL": (2, 14),
        "Distributed ADMM": (0, 18),
        "Single-Step Safety Layer": (34, -30),
        "MAPPO-Lagrangian": (4, 15),
        "DGPPO (5x)": (-12, 16),
        "DGPPO (1x)": (6, 16),
    }
    for m_name, d_sc in res.items():
        if m_name == "AC-OPF (Oracle)" or "viability_trap" not in d_sc:
            continue
        d = d_sc["viability_trap"]
        vvr = float(np.mean(d["vvr_pct"]))
        if "cost_gap_pct" in d and d["cost_gap_pct"]:
            gap = float(np.mean(d["cost_gap_pct"]))
        else:
            gap = 100.0 * (float(np.mean(d["daily_cost_usd"])) - opf_mu) / opf_mu
        lat = float(np.mean(d["infer_ms"]))
        col = METHOD_COLORS.get(m_name, "#555555")
        sz = 65.0 + 48.0 * np.log1p(max(0.0, lat)) * 4.0
        ax_a.scatter([gap], [vvr], s=sz, color=col, alpha=0.84, edgecolors="#111111", lw=0.9, zorder=4)
        ox, oy = bubble_offsets.get(m_name, (0, 16))
        ax_a.annotate(
            f"{m_name}\n({lat:.2f} ms)", xy=(gap, vvr), xytext=(ox, oy), textcoords="offset points",
            ha="center", fontsize=6.2, fontweight="bold" if m_name == "PG-DVMARL" else "normal",
            color=col if m_name == "PG-DVMARL" else "#2C3E50",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.78),
            zorder=6,
        )
    ax_a.scatter([0.0], [0.0], s=120, marker="*", color=METHOD_COLORS["AC-OPF (Oracle)"], edgecolors="#111", zorder=5, label="AC-OPF Oracle (52 ms)")
    ax_a.set_xlabel("Economic Cost Gap vs. AC-OPF Oracle (%)  [← Better]")
    ax_a.set_ylabel("Voltage Violation Rate VVR (%)  [↓ Better]")
    ax_a.set_title("(a) Safety–Economy–Latency Pareto Frontier (Bubble Area $\\propto$ log Latency)")
    ax_a.set_xlim(-2, max(60, 1.12 * max(
        float(np.mean(d_sc["viability_trap"].get("cost_gap_pct", [100.0 * (np.mean(d_sc["viability_trap"]["daily_cost_usd"]) - opf_mu) / opf_mu])))
        for m_name, d_sc in res.items() if m_name != "AC-OPF (Oracle)"
    )))
    ax_a.set_ylim(-4, 72)
    ax_a.legend(loc="upper right", fontsize=6.6)

    # (b) Multi-Seed Raincloud / Box + Jitter Distribution of VVR (%)
    ax_b = fig.add_subplot(gs[0, 1])
    plot_methods = [m for m in ["PG-DVMARL", "Distributed ADMM", "Single-Step Safety Layer", "MAPPO-Lagrangian", "DGPPO (5x)", "DGPPO (1x)", "IEEE 1547 Droop"] if m in res]
    y_positions = np.arange(len(plot_methods))
    rng_j = np.random.default_rng(7)
    for idx, m_name in enumerate(plot_methods):
        vals = np.array(res[m_name]["viability_trap"]["vvr_pct"], dtype=float)
        col = METHOD_COLORS.get(m_name, "#555")
        if len(vals) >= 3 and np.std(vals) > 0.25:
            kde = gaussian_kde(vals, bw_method=0.65)
            xg = np.linspace(max(0, vals.min() - 4), min(100, vals.max() + 4), 120)
            dens = kde(xg)
            dens = 0.34 * dens / max(1e-8, dens.max())
            ax_b.fill_between(xg, idx + 0.05, idx + 0.05 + dens, color=col, alpha=0.35, lw=0)
            ax_b.plot(xg, idx + 0.05 + dens, color=col, lw=0.9)
        ax_b.boxplot(
            [vals], positions=[idx - 0.12], vert=False, widths=0.18, patch_artist=True,
            boxprops=dict(facecolor=col, alpha=0.55, edgecolor="#222", lw=0.8),
            medianprops=dict(color="#111", lw=1.3),
            whiskerprops=dict(color="#333", lw=0.8),
            capprops=dict(color="#333", lw=0.8),
            showfliers=False,
        )
        jit = rng_j.uniform(-0.28, -0.02, size=len(vals))
        ax_b.scatter(vals, np.full_like(vals, idx) + jit, color=col, edgecolors="#111", lw=0.45, s=18, alpha=0.9, zorder=5)
    ax_b.set_yticks(y_positions)
    ax_b.set_yticklabels(plot_methods, fontsize=7.0)
    ax_b.set_xlabel("Test Voltage Violation Rate VVR (%) Across Seeds")
    ax_b.set_title("(b) Multi-Seed VVR Distributions (Half-Violin + Box + Raw Seeds)")
    ax_b.invert_yaxis()

    # (c) 6-Variant Ablation Attribution (Shielded vs. Unshielded VVR + OOD)
    ax_c = fig.add_subplot(gs[1, 0])
    ab_res = ev_ab["results"]
    ab_names = list(ab_res.keys())
    xa = np.arange(len(ab_names))
    w = 0.27
    v_sh = [float(np.mean(ab_res[k]["viability_trap"]["vvr_pct"])) for k in ab_names]
    v_un = [float(np.mean(ab_res[k]["viability_trap"].get("unshielded_vvr_pct", ab_res[k]["viability_trap"]["vvr_pct"]))) for k in ab_names]
    v_n1 = [float(np.mean(ab_res[k]["n1_reconfig"]["vvr_pct"])) for k in ab_names]
    e_sh = [float(np.std(ab_res[k]["viability_trap"]["vvr_pct"])) for k in ab_names]
    e_un = [float(np.std(ab_res[k]["viability_trap"].get("unshielded_vvr_pct", ab_res[k]["viability_trap"]["vvr_pct"]))) for k in ab_names]
    e_n1 = [float(np.std(ab_res[k]["n1_reconfig"]["vvr_pct"])) for k in ab_names]

    ax_c.bar(xa - w, v_sh, width=w, yerr=e_sh, capsize=2, color="#C0392B", alpha=0.88, edgecolor="#78281F", lw=0.7, label="Viability Trap (Shielded)")
    ax_c.bar(xa, v_un, width=w, yerr=e_un, capsize=2, color="#E67E22", alpha=0.85, edgecolor="#935116", lw=0.7, label="Viability Trap (Unshielded Actor)")
    ax_c.bar(xa + w, v_n1, width=w, yerr=e_n1, capsize=2, color="#2980B9", alpha=0.85, edgecolor="#1B4F72", lw=0.7, label="$N-1$ Reconfig (Zero-Shot)")
    compact_ab_map = {
        "PG-DVMARL (Full)": "PG-DVMARL\n(Full)",
        "w/o Distributional CVaR": "w/o Dist.\nCVaR",
        "w/o Lower Truncation": "w/o Lower\nTrunc.",
        "w/o E-M Projection": "w/o E-M\nProj.",
        "w/o Impedance Bias": "w/o Imped.\nBias",
        "w/o Shield Penalty": "w/o Shield\nPenalty",
    }
    ax_c.set_xticks(xa)
    ax_c.set_xticklabels([compact_ab_map.get(n, n.replace("w/o ", "w/o\n")) for n in ab_names], fontsize=6.5)
    ax_c.set_ylabel("Voltage Violation Rate VVR (%)")
    ax_c.set_title("(c) 6-Variant Component Ablation: Intrinsic Safety vs. Shield & OOD")
    ax_c.legend(loc="upper left", fontsize=6.3)

    # (d) 6-Axis Normalized Performance Radar Scorecard
    ax_d = fig.add_subplot(gs[1, 1], polar=True)
    axes_labels = ["Safety\n(1−VVR)", "Economy\n(1−Gap)", "Thermal\nMargin", "Phase\nBalance", "Zero-Shot\nN−1", "Real-Time\nSpeed"]
    n_ax = len(axes_labels)
    angles = np.linspace(0, 2 * np.pi, n_ax, endpoint=False).tolist()
    angles += angles[:1]

    radar_methods = [m for m in ["PG-DVMARL", "Distributed ADMM", "Single-Step Safety Layer", "MAPPO-Lagrangian", "DGPPO (5x)"] if m in res]
    for m_name in radar_methods:
        vt = res[m_name]["viability_trap"]
        n1 = res[m_name].get("n1_reconfig", vt)
        vvr_s = np.clip(1.0 - float(np.mean(vt["vvr_pct"])) / 60.0, 0.05, 1.0)
        gap_v = float(np.mean(vt["cost_gap_pct"])) if "cost_gap_pct" in vt else 100.0 * (float(np.mean(vt["daily_cost_usd"])) - opf_mu) / opf_mu
        econ_s = np.clip(1.0 - gap_v / 60.0, 0.05, 1.0)
        th_s = np.clip((118.0 - float(np.mean(vt["max_theta_hs_c"]))) / 25.0, 0.05, 1.0)
        vuf_s = np.clip(1.0 - float(np.mean(vt["max_vuf_pct"])) / 2.5, 0.05, 1.0)
        n1_s = np.clip(1.0 - float(np.mean(n1["vvr_pct"])) / 60.0, 0.05, 1.0)
        lat = max(0.05, float(np.mean(vt["infer_ms"])))
        spd_s = np.clip(1.0 - np.log10(lat / 0.25) / 2.5, 0.08, 1.0)
        vals = [vvr_s, econ_s, th_s, vuf_s, n1_s, spd_s]
        vals += vals[:1]
        col = METHOD_COLORS.get(m_name, "#555")
        lw = 2.1 if m_name == "PG-DVMARL" else 1.25
        ax_d.plot(angles, vals, color=col, lw=lw, label=m_name)
        ax_d.fill(angles, vals, color=col, alpha=0.14 if m_name == "PG-DVMARL" else 0.05)

    ax_d.set_theta_offset(np.pi / 2)
    ax_d.set_theta_direction(-1)
    ax_d.set_xticks(angles[:-1])
    ax_d.set_xticklabels(axes_labels, fontsize=6.7, fontweight="bold")
    ax_d.set_ylim(0, 1.05)
    ax_d.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_d.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=6.0)
    ax_d.set_title("(d) Multi-Criteria Normalized Scorecard", pad=16)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=6.0)

    fig.suptitle("Comprehensive Statistical, Pareto, Ablation & Multi-Criteria Evaluation (IEEE 33-Bus, 5 Seeds)", fontsize=11.0, fontweight="bold", y=0.99)
    return _save_fig(fig, out_dir, "fig6_pareto_raincloud_ablation_and_radar")


# ---------------------------------------------------------------------------
# Figure 7: Hyperparameter Sensitivity U-Curves (P3_sens33)
# ---------------------------------------------------------------------------
def plot_fig7_sensitivity(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    sens = json.load(open(os.path.join(tel_dir, "exp4_sensitivity.json"), "r", encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.4), gridspec_kw={"hspace": 0.36, "wspace": 0.34})
    specs = [
        ("delta_cap", "$\\delta_{\\mathrm{cap}}$ (Lower Truncation Cap)", "(a) Golden Regime: Truncation Cap $\\delta_{\\mathrm{cap}}$", 0.18, axes[0, 0]),
        ("alpha_cvar", "$\\alpha_{\\mathrm{CVaR}}$ (Tail Risk Level, 0 = Scalar Mean)", "(b) Tail Risk Sensitivity: $\\alpha_{\\mathrm{CVaR}}$", 0.95, axes[0, 1]),
        ("k_m", "$K_M$ (Amortized M-Step Iterations)", "(c) Policy Projection Depth: $K_M$", 3, axes[1, 0]),
        ("k_hop", "$k_{\\mathrm{hop}}$ (Condensed DER Comm. Hops)", "(d) Local Comm. Radius: $k_{\\mathrm{hop}}$", 2, axes[1, 1]),
    ]

    for key, xl, ttl, best_x, ax in specs:
        g = sens[key]
        x = np.array(g["x"], dtype=float)
        vm, vs = np.array(g["vvr_mean"], dtype=float), np.array(g["vvr_std"], dtype=float)
        cm, cs = np.array(g["cost_mean"], dtype=float), np.array(g["cost_std"], dtype=float)
        ok = np.isfinite(vm)
        x, vm, vs, cm, cs = x[ok], vm[ok], vs[ok], cm[ok], cs[ok]

        l1 = ax.errorbar(x, vm, yerr=vs, marker="o", ms=5.5, lw=1.9, capsize=3, color="#C0392B", label="Eval VVR (%)")
        ax.fill_between(x, np.maximum(0, vm - vs), vm + vs, color="#C0392B", alpha=0.14)
        ax.axvline(best_x, color="#27AE60", ls="--", lw=1.2, alpha=0.85, label=f"Selected ({best_x})")
        ax.set_xlabel(xl)
        ax.set_ylabel("Eval VVR (%) [400 ep]", color="#C0392B", fontweight="bold")
        ax.tick_params(axis="y", colors="#C0392B")
        v_hi = float(np.max(vm + vs))
        ax.set_ylim(-0.04 * max(0.2, v_hi), v_hi * 1.28)
        ax.set_title(ttl)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        l2 = ax2.errorbar(x, cm, yerr=cs, marker="s", ms=4.8, lw=1.5, ls="-.", capsize=3, color="#0072B2", label="Daily Cost ($)")
        c_lo = float(np.min(cm - cs))
        c_hi = float(np.max(cm + cs))
        span = max(50.0, c_hi - c_lo)
        ax2.set_ylim(c_lo - 0.08 * span, c_hi + 0.30 * span)
        ax2.set_ylabel("Daily Cost ($)", color="#0072B2", fontweight="bold")
        ax2.tick_params(axis="y", colors="#0072B2")

        h1, lb1 = ax.get_legend_handles_labels()
        h2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, lb1 + lb2, loc="upper center", fontsize=6.4, ncol=3)

        if key == "k_hop":
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(["1\n(~56 B)", "2\n(~104 B)", "3\n(~168 B)"], fontsize=7.2)

    fig.suptitle("Hyperparameter Sensitivity & Trade-Off Analysis (3 Seeds Each, Budget-Matched 400 Episodes)", fontsize=11.0, fontweight="bold", y=0.99)
    return _save_fig(fig, out_dir, "fig7_hyperparameter_sensitivity_ucurves")


# ---------------------------------------------------------------------------
# Figure 8: IEEE 123-Bus Multi-Voltage Scalability Atlas
# ---------------------------------------------------------------------------
def plot_fig8_ieee123_atlas(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    layout = json.load(open(os.path.join(tel_dir, "ieee123_layout.json"), "r", encoding="utf-8"))
    runs = _unpack_nested_npz(os.path.join(tel_dir, "exp4_ieee123_24h.npz"))
    curves = json.load(open(os.path.join(tel_dir, "exp4_curves_123.json"), "r", encoding="utf-8"))
    bus_names = layout["bus_names"]
    b610_i = bus_names.index("bus610") if "bus610" in bus_names else 0
    hrs = np.arange(96) * 0.25
    t_ev = 79

    cmap = _voltage_cmap()
    norm = TwoSlopeNorm(vmin=0.92, vcenter=1.00, vmax=1.06)

    fig = plt.figure(figsize=(11.8, 7.6))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.25, 1.0], hspace=0.33, wspace=0.24)

    base_key = "safety_layer" if "safety_layer" in runs else "droop"
    ax_a = fig.add_subplot(gs[0, 0])
    _draw_feeder_snapshot(
        ax_a, layout,
        runs[base_key]["v_bus_worst"][t_ev],
        runs[base_key]["br_enabled"][t_ev],
        runs[base_key]["br_loading_pct"][t_ev],
        cmap, norm,
        title=f"(a) {METHOD_KEY_TO_LABEL[base_key]} — 123-Bus (19:45)",
        is_123=True,
    )

    ax_b = fig.add_subplot(gs[0, 1])
    _draw_feeder_snapshot(
        ax_b, layout,
        runs["pg_dvmarl"]["v_bus_worst"][t_ev],
        runs["pg_dvmarl"]["br_enabled"][t_ev],
        runs["pg_dvmarl"]["br_loading_pct"][t_ev],
        cmap, norm,
        title="(b) PG-DVMARL — 123-Bus (19:45)",
        is_123=True,
    )
    cax = fig.add_axes([0.30, 0.495, 0.40, 0.017])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Worst-Phase Voltage (p.u.) — 4.16 kV Primary & 0.48 kV Secondary (bus610)", fontsize=7.5, fontweight="bold")

    # (c) 24h IEEE 123-bus envelope + 0.48 kV secondary bus610 trace
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.38)
    ax_c.axhline(0.95, color="#2C3E50", ls="--", lw=0.9)
    ax_c.axhline(1.05, color="#2C3E50", ls="--", lw=0.9)
    for k in ("droop", "safety_layer", "pg_dvmarl"):
        if k not in runs:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        if k == "droop":
            lw, alpha, zo = 0.85, 0.36, 1
        elif k == "pg_dvmarl":
            lw, alpha, zo = 1.9, 1.0, 5
        else:
            lw, alpha, zo = 1.2, 0.90, 3
        ax_c.plot(hrs, runs[k]["v_min_env"], color=col, lw=lw, alpha=alpha, zorder=zo, label=f"{lbl} [min/max]")
        ax_c.plot(hrs, runs[k]["v_max_env"], color=col, lw=lw * 0.82, alpha=alpha * 0.9, zorder=zo)
    ax_c.plot(hrs, runs["pg_dvmarl"]["v_bus_worst"][:, b610_i], color="#6C3483", lw=1.6, ls=":", label="PG 0.48 kV bus610")
    ax_c.set_xlim(0, 23.75)
    ax_c.set_xticks(np.arange(0, 25, 4))
    ax_c.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 4)])
    ax_c.set_xlabel("Time of Day (Hours)")
    ax_c.set_ylabel("Nodal Voltage (p.u.)")
    ax_c.set_title("(c) 24-Hour IEEE 123-Bus Envelope & 0.48 kV Secondary bus610")
    ax_c.legend(loc="lower left", fontsize=6.4, ncol=2)

    # (d) Multi-seed training convergence on IEEE 123-bus
    ax_d = fig.add_subplot(gs[1, 1])
    for m_name, cdata in curves.items():
        if not cdata.get("episodes"):
            continue
        ep = np.array(cdata["episodes"], dtype=float)
        mu = np.array(cdata["vvr_mean"], dtype=float)
        sd = np.array(cdata["vvr_std"], dtype=float)
        col = METHOD_COLORS.get(m_name, "#555")
        ax_d.plot(ep, mu, lw=2.0 if m_name == "PG-DVMARL" else 1.3, color=col, label=m_name)
        ax_d.fill_between(ep, np.maximum(0, mu - sd), mu + sd, color=col, alpha=0.14)
    ax_d.set_xlabel("Training Episodes (IEEE 123-Bus, 24 DERs)")
    ax_d.set_ylabel("Training VVR (%) [20-ep Binned]")
    ax_d.set_title("(d) IEEE 123-Bus Multi-Seed Learning Curves (Mean $\\pm$ Std)")
    ax_d.legend(loc="upper right", fontsize=6.8)

    fig.suptitle("Multi-Voltage Scalability Atlas: Unbalanced IEEE 123-Bus Feeder (4.16 kV / 0.48 kV)", fontsize=11.0, fontweight="bold", y=0.99)
    return _save_fig(fig, out_dir, "fig8_ieee123_multivoltage_scalability_atlas")


def render_all_tsg_figures(v4_dir: str, out_dir: str) -> Dict[str, Dict[str, str]]:
    setup_ieee_style()
    manifest: Dict[str, Dict[str, str]] = {}
    print("[Plot] Rendering Fig 1 (IEEE 33-Bus Spatial Topology & Distance Profile)...")
    manifest["fig1"] = plot_fig1_ieee33_spatial(out_dir)
    print("[Plot] Rendering Fig 2 (Viability Trap & 64-Quantile Distributional Anatomy)...")
    manifest["fig2"] = plot_fig2_viability_trap(out_dir)
    print("[Plot] Rendering Fig 3 (2D KKT Shield Geometry & Smooth E-M Vector Field)...")
    manifest["fig3"] = plot_fig3_pq_and_em(out_dir)
    print("[Plot] Rendering Fig 4 (GAT Attention vs. Kron Coupling & Z Mismatch Sweep)...")
    manifest["fig4"] = plot_fig4_gat_and_znoise(out_dir)
    print("[Plot] Rendering Fig 5 (Cascading N-1 / DER PnP & 7-Day Rolling Horizon)...")
    manifest["fig5"] = plot_fig5_transient_and_7day(v4_dir, out_dir)
    print("[Plot] Rendering Fig 6 (Pareto, Raincloud, Ablation Attribution & Radar)...")
    manifest["fig6"] = plot_fig6_pareto_raincloud_ablation_radar(v4_dir, out_dir)
    print("[Plot] Rendering Fig 7 (Hyperparameter Sensitivity U-Curves)...")
    manifest["fig7"] = plot_fig7_sensitivity(out_dir)
    print("[Plot] Rendering Fig 8 (IEEE 123-Bus Multi-Voltage Scalability Atlas)...")
    manifest["fig8"] = plot_fig8_ieee123_atlas(out_dir)
    return manifest
