"""IEEE TSG 8-figure renderer (400 DPI PNG + vector PDF, regular-weight Times New Roman).

Style rules enforced across every figure:
- No top figure suptitle (`fig.suptitle` is omitted; LaTeX carries the figure caption).
- Regular-weight typography only (no bold titles, axis labels, ticks, legends, or annotations).
- Subfigure labels `(a) ...`, `(b) ...` placed below each subplot rather than above.
- Concise IEEE TSG legends, axis labels, and minimal unboxed annotations.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
from scipy.stats import gaussian_kde

# ---------------------------------------------------------------------------
# Unified IEEE Transactions Visual Style & Semantic Color Palette
# ---------------------------------------------------------------------------
METHOD_COLORS: Dict[str, str] = {
    "PG-DVMARL": "#C0392B",
    "PG-DVMARL (Full)": "#C0392B",
    "AC-OPF (Oracle)": "#0072B2",
    "AC-OPF": "#0072B2",
    "Distributed ADMM": "#009E73",
    "ADMM": "#009E73",
    "Single-Step Safety Layer": "#CC79A7",
    "Safety Layer": "#CC79A7",
    "MAPPO-Lagrangian": "#E69F00",
    "MAPPO-Lag": "#E69F00",
    "MATD3-Lagrangian": "#D35400",
    "MATD3-Lag": "#D35400",
    "DGPPO (5x)": "#56B4E9",
    "DGPPO (1x)": "#2980B9",
    "DGPPO": "#2980B9",
    "IEEE 1547 Droop": "#6C7A89",
    "Droop": "#6C7A89",
    "w/o Distributional CVaR": "#8E44AD",
    "w/o CVaR": "#8E44AD",
    "w/o Lower Truncation": "#D35400",
    "w/o Trunc.": "#D35400",
    "w/o E-M Projection": "#16A085",
    "w/o E-M": "#16A085",
    "w/o Impedance Bias": "#2C3E50",
    "w/o Z-Bias": "#2C3E50",
    "w/o Shield Penalty": "#7F8C8D",
    "w/o Shield Pen.": "#7F8C8D",
}

METHOD_KEY_TO_LABEL: Dict[str, str] = {
    "pg_dvmarl": "PG-DVMARL",
    "ac_opf": "AC-OPF",
    "admm": "ADMM",
    "safety_layer": "Safety Layer",
    "mappo_lag": "MAPPO-Lag",
    "matd3_lag": "MATD3-Lag",
    "dgppo_5x": "DGPPO (5x)",
    "dgppo": "DGPPO",
    "droop": "Droop",
    "ab_mean_critic": "w/o CVaR",
    "ab_no_trunc": "w/o Trunc.",
}

SHORT_LABEL: Dict[str, str] = {
    "PG-DVMARL": "PG-DVMARL",
    "PG-DVMARL (Full)": "PG-DVMARL",
    "AC-OPF (Oracle)": "AC-OPF",
    "Distributed ADMM": "ADMM",
    "Single-Step Safety Layer": "Safety Layer",
    "MAPPO-Lagrangian": "MAPPO-Lag",
    "MATD3-Lagrangian": "MATD3-Lag",
    "DGPPO (5x)": "DGPPO (5x)",
    "DGPPO (1x)": "DGPPO",
    "IEEE 1547 Droop": "Droop",
    "w/o Distributional CVaR": "w/o CVaR",
    "w/o Lower Truncation": "w/o Trunc.",
    "w/o E-M Projection": "w/o E-M",
    "w/o Impedance Bias": "w/o Z-Bias",
    "w/o Shield Penalty": "w/o Shield Pen.",
}


def setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "font.weight": "normal",
            "axes.titlesize": 8.8,
            "axes.titleweight": "normal",
            "axes.labelsize": 8.4,
            "axes.labelweight": "normal",
            "figure.titleweight": "normal",
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.2,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "savefig.dpi": 400,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _subcap(ax: plt.Axes, text: str, y: float = -0.24, fontsize: float = 8.8) -> None:
    """Place regular-weight subfigure label centered below the subplot."""
    ax.text(
        0.5, y, text,
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=fontsize, fontweight="normal", color="#111111",
    )


def _voltage_cmap() -> LinearSegmentedColormap:
    colors = [
        (0.00, "#1B4F72"),
        (0.25, "#3498DB"),
        (0.35, "#A9DFBF"),
        (0.57, "#27AE60"),
        (0.79, "#F9E79F"),
        (0.88, "#E67E22"),
        (1.00, "#B03A2E"),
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
    fig.savefig(png_p, dpi=400, bbox_inches="tight", pad_inches=0.07, facecolor="white")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.07, facecolor="white")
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
    is_123: bool = False,
    highlight_tie: Optional[str] = None,
    annotate_worst: bool = True,
) -> int:
    coords = layout["bus_coords"]
    bus_names = layout["bus_names"]
    bus_to_i = {b: i for i, b in enumerate(bus_names)}
    tree_edges = layout["tree_edges"]
    tie_edges = layout["tie_edges"]
    xfm_edges = layout["xfm_edges"]
    der_info = layout["der_info"]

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
            ax.scatter([mx], [my], marker="x", s=45, color="#C0392B", lw=1.5, zorder=5)
            continue
        l_col = "#B03A2E" if load > 95.0 else ("#D68910" if load > 75.0 else "#5D6D7E")
        base_lw = 0.95 if is_123 else (2.0 if nph == 3 else (1.45 if nph == 2 else 1.05))
        lw = base_lw + (0.013 * min(120.0, load) if not is_123 else 0.007 * min(120.0, load))
        ls = "-" if nph == 3 else ("--" if nph == 2 else ":")
        ax.plot([x0, x1], [y0, y1], color=l_col, lw=lw, ls=ls, alpha=0.85, zorder=1)

    for u, v, tn in xfm_edges:
        if u in coords and v in coords:
            x0, y0 = coords[u]
            x1, y1 = coords[v]
            ax.plot([x0, x1], [y0, y1], color="#6C3483", lw=2.0, zorder=2)

    for j, (u, v, nph, tname) in enumerate(tie_edges):
        k = n_tree + j
        if u not in coords or v not in coords:
            continue
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        en = bool(br_enabled[k]) if k < len(br_enabled) else False
        if en or tname == highlight_tie:
            ax.plot([x0, x1], [y0, y1], color="#00A6D6", lw=2.1 if en else 1.3, ls="-" if en else "--", alpha=0.92, zorder=2)
        else:
            ax.plot([x0, x1], [y0, y1], color="#AEB6BF", lw=0.85, ls="--", alpha=0.55, zorder=1)

    xs = np.array([coords[b][0] for b in bus_names])
    ys = np.array([coords[b][1] for b in bus_names])
    v_arr = np.asarray(v_worst, dtype=np.float64)
    viol = (v_arr < 0.95) | (v_arr > 1.05)

    if np.any(viol):
        ax.scatter(
            xs[viol], ys[viol],
            s=(120 if is_123 else 270),
            facecolors="none", edgecolors="#C0392B", linewidths=1.6, zorder=3
        )

    der_markers = {"PV": "^", "BESS": "s", "PV+BESS": "D"}
    non_der_idx = [i for i, b in enumerate(bus_names) if b not in der_info]
    ax.scatter(
        xs[non_der_idx], ys[non_der_idx],
        c=v_arr[non_der_idx], cmap=cmap, norm=norm,
        s=(26 if is_123 else 90), edgecolors="#2C3E50", linewidths=0.5, zorder=4
    )
    for b, dinfo in der_info.items():
        if b not in bus_to_i:
            continue
        idx = bus_to_i[b]
        mk = der_markers.get(dinfo["der_type"], "o")
        ax.scatter(
            [xs[idx]], [ys[idx]],
            c=[v_arr[idx]], cmap=cmap, norm=norm, marker=mk,
            s=(58 if is_123 else 165), edgecolors="#111111", linewidths=0.85, zorder=5
        )

    rb = layout["root_bus"]
    if rb in coords:
        rx, ry = coords[rb]
        ax.scatter([rx], [ry], marker="p", s=(125 if is_123 else 230), color="#2C3E50", edgecolor="white", lw=0.75, zorder=6)

    if not is_123:
        for b in bus_names:
            x, y = coords[b]
            num = b.replace("bus", "")
            dy = -0.52 if y <= 0.0 else 0.42
            label = f"{num} (2φ)" if b == "bus22" else (f"{num} (1φ)" if b == "bus25" else num)
            ax.text(x, y + dy, label, ha="center", va="center", fontsize=6.0, color="#2C3E50", fontweight="normal")
        if annotate_worst:
            w_idx = int(np.argmax(np.abs(v_arr - 1.0)))
            wb = bus_names[w_idx]
            wx, wy = coords[wb]
            ax.annotate(
                f"{wb}: {v_arr[w_idx]:.3f} p.u.",
                xy=(wx, wy), xytext=(wx - 1.8, wy + (1.15 if wy >= 0 else -1.15)),
                fontsize=6.4, fontweight="normal",
                color="#B03A2E" if viol[w_idx] else "#1E8449",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#B03A2E" if viol[w_idx] else "#1E8449", lw=0.65),
                arrowprops=dict(arrowstyle="->", lw=0.75, color="#B03A2E" if viol[w_idx] else "#1E8449"),
                zorder=8,
            )
        ax.set_xlim(-1.0, 18.0)
        ax.set_ylim(-3.7, 3.8)
    else:
        if "bus610" in coords:
            x6, y6 = coords["bus610"]
            ax.annotate(
                "bus610 (0.48 kV)", xy=(x6, y6), xytext=(x6 + 1.0, y6 + 1.35),
                fontsize=6.2, fontweight="normal", color="#6C3483",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#6C3483", lw=0.65),
                arrowprops=dict(arrowstyle="->", lw=0.65, color="#6C3483"),
                zorder=8,
            )
        if annotate_worst:
            w_idx = int(np.argmax(np.abs(v_arr - 1.0)))
            wb = bus_names[w_idx]
            wx, wy = coords[wb]
            ax.annotate(
                f"{wb}: {v_arr[w_idx]:.3f} p.u.",
                xy=(wx, wy), xytext=(max(1.5, wx - 4.5), min(13.2, wy + 1.8)),
                fontsize=6.2, fontweight="normal",
                color="#B03A2E" if viol[w_idx] else "#1E8449",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#B03A2E" if viol[w_idx] else "#1E8449", lw=0.65),
                arrowprops=dict(arrowstyle="->", lw=0.65, color="#B03A2E" if viol[w_idx] else "#1E8449"),
                zorder=8,
            )
        ax.set_xlim(-1.2, 25.4)
        ax.set_ylim(-1.0, 15.2)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#D5D8DC")
        sp.set_linewidth(0.75)
    return int(np.sum(viol))


# ---------------------------------------------------------------------------
# Figure 1: IEEE 33-Bus Spatial Topology, Distance Profile & VUF
# ---------------------------------------------------------------------------
def plot_fig1_ieee33_spatial(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    layout = json.load(open(os.path.join(tel_dir, "ieee33_layout.json"), "r", encoding="utf-8"))
    runs = _unpack_nested_npz(os.path.join(tel_dir, "exp1_ieee33_24h.npz"))

    cmap = _voltage_cmap()
    norm = TwoSlopeNorm(vmin=0.92, vcenter=1.00, vmax=1.06)
    t_ev = 79
    t_pv = 50

    fig = plt.figure(figsize=(10.8, 7.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.12, 1.0], hspace=0.52, wspace=0.22, top=0.91, bottom=0.10)

    ax_a = fig.add_subplot(gs[0, 0])
    base_key = "safety_layer" if "safety_layer" in runs else "droop"
    base_lbl = METHOD_KEY_TO_LABEL[base_key]
    nv_a = _draw_feeder_snapshot(
        ax_a, layout,
        runs[base_key]["v_bus_worst"][t_ev],
        runs[base_key]["br_enabled"][t_ev],
        runs[base_key]["br_loading_pct"][t_ev],
        cmap, norm, is_123=False,
    )
    _subcap(ax_a, f"(a) {base_lbl}, 19:45 ({nv_a}/33 violated)", y=-0.05)

    ax_b = fig.add_subplot(gs[0, 1])
    nv_b = _draw_feeder_snapshot(
        ax_b, layout,
        runs["pg_dvmarl"]["v_bus_worst"][t_ev],
        runs["pg_dvmarl"]["br_enabled"][t_ev],
        runs["pg_dvmarl"]["br_loading_pct"][t_ev],
        cmap, norm, is_123=False,
    )
    _subcap(ax_b, f"(b) PG-DVMARL, 19:45 ({nv_b}/33 violated)", y=-0.05)

    # Shared colorbar between rows
    cax = fig.add_axes([0.30, 0.482, 0.40, 0.016])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Worst-phase voltage (p.u.)", fontsize=7.6, fontweight="normal")
    cb.ax.axvline(0.95, color="#111111", lw=1.0, ls="--")
    cb.ax.axvline(1.05, color="#111111", lw=1.0, ls="--")
    cb.ax.tick_params(labelsize=7.0)

    # Clean single-row symbol legend at top (no box clutter)
    handles_sym = [
        plt.Line2D([0], [0], marker="^", color="w", label="PV", markerfacecolor="#95A5A6", markeredgecolor="#111", markersize=6.0),
        plt.Line2D([0], [0], marker="s", color="w", label="BESS", markerfacecolor="#95A5A6", markeredgecolor="#111", markersize=5.8),
        plt.Line2D([0], [0], marker="D", color="w", label="PV+BESS", markerfacecolor="#95A5A6", markeredgecolor="#111", markersize=5.6),
        plt.Line2D([0], [0], marker="o", color="w", label="Violated bus", markerfacecolor="none", markeredgecolor="#C0392B", markeredgewidth=1.4, markersize=7.8),
        plt.Line2D([0], [0], color="#AEB6BF", ls="--", lw=1.1, label="Open tie"),
    ]
    fig.legend(handles=handles_sym, loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=5, fontsize=7.2, frameon=False, handletextpad=0.45, columnspacing=1.2)

    # (c) Phase voltage profile vs electrical distance
    ax_c = fig.add_subplot(gs[1, 0])
    bus_names = layout["bus_names"]
    dists = np.array([layout["bus_elec_dist_ohm"][b] or 0.0 for b in bus_names])
    order = np.argsort(dists)
    d_ord = dists[order]

    ax_c.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.35, label="ANSI band")
    ax_c.axhline(0.95, color="#C0392B", ls="--", lw=0.9)
    ax_c.axhline(1.05, color="#C0392B", ls="--", lw=0.9)
    ph_colors = ["#2980B9", "#E67E22", "#27AE60"]
    ph_names = ["Phase A", "Phase B", "Phase C"]
    for p_i in range(3):
        ax_c.plot(d_ord, runs["pg_dvmarl"]["v_bus_ph"][t_ev, order, p_i], color=ph_colors[p_i], lw=1.35, label=f"PG {ph_names[p_i]}")
        ax_c.plot(d_ord, runs["pg_dvmarl"]["v_bus_ph"][t_pv, order, p_i], color=ph_colors[p_i], lw=0.95, ls=":", alpha=0.75)
    ax_c.plot(d_ord, runs[base_key]["v_bus_min"][t_ev, order], color="#CC79A7", lw=1.6, ls="-.", label=f"{base_lbl} min")
    ax_c.plot(d_ord, runs["droop"]["v_bus_min"][t_ev, order], color="#6C7A89", lw=1.35, ls="--", label="Droop min")
    ax_c.set_xlabel("Electrical distance ($\\Omega$)")
    ax_c.set_ylabel("Phase voltage (p.u.)")
    ax_c.set_ylim(0.905, 1.062)
    ax_c.legend(loc="lower left", ncol=2, fontsize=6.5, frameon=True, framealpha=0.9)
    _subcap(ax_c, "(c) Voltage profile vs. distance", y=-0.24)

    # (d) VUF lollipop chart
    ax_d = fig.add_subplot(gs[1, 1])
    valid_3ph = [i for i, b in enumerate(bus_names) if np.isfinite(runs["pg_dvmarl"]["vuf_bus_pct"][t_ev, i])]
    x_pos = np.arange(len(valid_3ph))
    labels_b = [bus_names[i].replace("bus", "") for i in valid_3ph]
    vuf_pg = runs["pg_dvmarl"]["vuf_bus_pct"][t_ev, valid_3ph]
    vuf_dr = runs["droop"]["vuf_bus_pct"][t_ev, valid_3ph]
    vuf_sl = runs[base_key]["vuf_bus_pct"][t_ev, valid_3ph]

    ax_d.axhline(2.0, color="#C0392B", ls="--", lw=1.1, label="2.0% limit")
    ax_d.vlines(x_pos - 0.18, 0, vuf_dr, color="#6C7A89", lw=1.0, alpha=0.65)
    ax_d.scatter(x_pos - 0.18, vuf_dr, color="#6C7A89", s=16, label="Droop", zorder=3)
    ax_d.vlines(x_pos, 0, vuf_sl, color="#CC79A7", lw=1.0, alpha=0.75)
    ax_d.scatter(x_pos, vuf_sl, color="#CC79A7", s=16, marker="s", label=base_lbl, zorder=4)
    ax_d.vlines(x_pos + 0.18, 0, vuf_pg, color="#C0392B", lw=1.25)
    ax_d.scatter(x_pos + 0.18, vuf_pg, color="#C0392B", s=20, marker="D", label="PG-DVMARL", zorder=5)
    ax_d.set_xticks(x_pos[::2])
    ax_d.set_xticklabels(labels_b[::2], fontsize=7.0)
    ax_d.set_xlabel("Bus index")
    ax_d.set_ylabel("VUF (%)")
    ax_d.set_ylim(0, max(2.25, float(np.nanmax([vuf_dr.max(), vuf_sl.max(), vuf_pg.max()]) * 1.15)))
    ax_d.legend(loc="upper left", ncol=2, fontsize=6.6, frameon=True, framealpha=0.9)
    _subcap(ax_d, "(d) Three-phase VUF at 19:45", y=-0.24)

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

    fig, axes = plt.subplots(4, 1, figsize=(9.6, 8.8), sharex=True, gridspec_kw={"hspace": 0.34, "top": 0.935, "bottom": 0.09})

    def _shade_events(ax: plt.Axes) -> None:
        ax.axvspan(12.0, 15.25, color="#AED6F1", alpha=0.22, zorder=0)
        ax.axvspan(17.5, 22.5, color="#FADBD8", alpha=0.25, zorder=0)

    # Shared top method legend for panels (a)-(c)
    method_order = ["droop", "safety_layer", "mappo_lag", "admm", "ac_opf", "pg_dvmarl"]
    shared_handles = []
    for k in method_order:
        if k not in runs:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        ls = "--" if k == "ac_opf" else ("-" if k in ("pg_dvmarl", "admm") else "-.")
        lw = 1.9 if k == "pg_dvmarl" else 1.25
        shared_handles.append(plt.Line2D([0], [0], color=col, lw=lw, ls=ls, label=lbl))
    fig.legend(handles=shared_handles, loc="upper center", bbox_to_anchor=(0.51, 0.978), ncol=6, fontsize=7.4, frameon=False, columnspacing=1.2)

    # (a) Voltage envelopes
    ax = axes[0]
    _shade_events(ax)
    ax.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.38, zorder=0)
    ax.axhline(0.95, color="#2C3E50", ls="--", lw=0.85)
    ax.axhline(1.05, color="#2C3E50", ls="--", lw=0.85)
    for k in method_order:
        if k not in runs:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        lw, alpha, zo = (0.85, 0.42, 1) if k == "droop" else ((1.9, 1.0, 5) if k == "pg_dvmarl" else ((1.35, 0.95, 4) if k == "ac_opf" else (1.15, 0.88, 3)))
        ls = "--" if k == "ac_opf" else ("-" if k in ("pg_dvmarl", "admm") else "-.")
        ax.plot(hrs, runs[k]["v_min_env"], color=col, lw=lw, ls=ls, alpha=alpha, zorder=zo)
        ax.plot(hrs, runs[k]["v_max_env"], color=col, lw=lw * 0.85, ls=ls, alpha=alpha * 0.9, zorder=zo)
    ax.fill_between(hrs, runs["pg_dvmarl"]["v_min_env"], runs["pg_dvmarl"]["v_max_env"], color=METHOD_COLORS["PG-DVMARL"], alpha=0.13)
    ax.text(13.6, 1.061, "Cloud transient", ha="center", fontsize=6.9, color="#1B4F72", fontweight="normal")
    ax.text(20.0, 1.061, "EV peak", ha="center", fontsize=6.9, color="#922B21", fontweight="normal")
    ax.set_ylabel("Voltage (p.u.)")
    ax.set_ylim(0.905, 1.074)
    _subcap(ax, "(a) Voltage envelope", y=-0.08)

    # (b) BESS SoC
    ax = axes[1]
    _shade_events(ax)
    pg_soc = runs["pg_dvmarl"]["soc_all"][:, has_bess] * 100.0
    ax.fill_between(hrs, pg_soc.min(axis=1), pg_soc.max(axis=1), color="#C0392B", alpha=0.14)
    ax.axhline(10.0, color="#7F8C8D", ls=":", lw=0.85)
    ax.axhline(90.0, color="#7F8C8D", ls=":", lw=0.85)
    for k in method_order:
        if k not in runs:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        ls = "--" if k == "ac_opf" else ("-" if k in ("pg_dvmarl", "admm") else "-.")
        lw = 2.0 if k == "pg_dvmarl" else 1.25
        ax.plot(hrs, runs[k]["soc_all"][:, has_bess].mean(axis=1) * 100.0, color=col, lw=lw, ls=ls)
    ax.set_ylabel("BESS SoC (%)")
    ax.set_ylim(5.0, 96.0)
    _subcap(ax, "(b) Mean BESS SoC", y=-0.08)

    # (c) Transformer hot-spot
    ax = axes[2]
    _shade_events(ax)
    ax.axhline(110.0, color="#B03A2E", ls="--", lw=1.1, label="110 °C limit")
    for k in method_order:
        if k not in runs:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        lw, alpha, zo = (0.85, 0.42, 1) if k == "droop" else ((1.9, 1.0, 5) if k == "pg_dvmarl" else (1.2, 0.90, 3))
        ls = "--" if k == "ac_opf" else ("-" if k in ("pg_dvmarl", "admm") else "-.")
        ax.plot(hrs, runs[k]["theta_hs"], color=col, lw=lw, ls=ls, alpha=alpha, zorder=zo)
    ax.plot(hrs, runs["pg_dvmarl"]["theta_oil"], color="#C0392B", lw=1.0, ls=":", alpha=0.8, label="PG top-oil")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(loc="upper left", ncol=2, fontsize=6.6, frameon=True, framealpha=0.9)
    _subcap(ax, "(c) Transformer hot-spot temperature", y=-0.08)

    # (d) 64-quantile distributional safety fan
    ax = axes[3]
    _shade_events(ax)
    z_q = runs["pg_dvmarl"]["z_quantiles"]
    b_cvar_max = runs["pg_dvmarl"]["b_cvar"].max(axis=1)
    worst_node = np.argmax(runs["pg_dvmarl"]["b_cvar"], axis=1)
    z_w = z_q[np.arange(96), worst_node, :]
    q10, q50, q90, q99 = np.percentile(z_w, [10, 50, 90, 99], axis=1)

    ax.fill_between(hrs, q10, q90, color="#C0392B", alpha=0.14, label="10–90% quantiles")
    ax.fill_between(hrs, q90, q99, color="#E74C3C", alpha=0.28, label="90–99% tail")
    ax.plot(hrs, q50, color="#922B21", lw=1.0, ls=":", label="Median")
    ax.plot(hrs, b_cvar_max, color="#C0392B", lw=1.9, label="$\\mathrm{CVaR}_{0.95}$ barrier")
    if "ab_mean_critic" in runs and "b_cvar" in runs["ab_mean_critic"]:
        ax.plot(hrs, runs["ab_mean_critic"]["b_cvar"].max(axis=1), color="#8E44AD", lw=1.4, ls="--", label="Mean critic")
    ax.axhline(0.0, color="#111111", lw=1.0, ls="-", label="$B=0$")
    ax.axhline(-0.08, color="#27AE60", lw=0.95, ls="--", label="$-\\delta$")
    ax.axhline(-0.18, color="#2980B9", lw=0.85, ls=":", label="$-\\delta_{\\mathrm{cap}}$")

    ax_t = ax.twinx()
    ax_t.spines["top"].set_visible(False)
    ax_t.plot(hrs, runs["pg_dvmarl"]["sigma_loc"].max(axis=1), color="#1F618D", lw=1.1, alpha=0.75, ls="-.", label="$\\sigma_{\\max}(t)$")
    ax_t.set_ylabel("Gate $\\sigma(t)$", color="#1F618D", fontsize=8.0, fontweight="normal")
    ax_t.set_ylim(-0.05, 1.15)
    ax_t.tick_params(axis="y", colors="#1F618D", labelsize=7.2)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_t.get_legend_handles_labels()
    ax.set_ylim(min(-0.20, float(q10.min()) - 0.015), max(0.045, float(q99.max()) + 0.045))
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, fontsize=6.1, frameon=True, framealpha=0.9)
    ax.set_ylabel("Safety barrier")
    ax.set_xlabel("Time (h)")
    ax.set_xlim(0.0, 23.75)
    ax.set_xticks(np.arange(0, 25, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])
    _subcap(ax, "(d) Quantile safety fan and $\\mathrm{CVaR}_{0.95}$ barrier", y=-0.34)

    return _save_fig(fig, out_dir, "fig2_viability_trap_distributional_anatomy")


# ---------------------------------------------------------------------------
# Figure 3: 2D (P, Q) Capability Circle, KKT Shield & E-M Vector Field
# ---------------------------------------------------------------------------
def plot_fig3_pq_and_em(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    d = np.load(os.path.join(tel_dir, "exp2_pq_em_landscape.npz"), allow_pickle=False)
    sm = float(d["s_max"])
    lin = d["lin"]

    t_idx = int(np.argmax(d["bc_field"].max(axis=(1, 2))))
    if d["lam"][t_idx] < 0.05:
        t_idx = 78

    p_min = float(d["p_min"][t_idx])
    p_max = float(d["p_max"][t_idx])
    a_c = d["a_coef"][t_idx]
    b_c = d["b_coef"][t_idx]
    c_c = d["c_coef"][t_idx]
    probe = d["probe_pq"]
    proj = d["probe_proj"][t_idx]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.15), gridspec_kw={"wspace": 0.44, "bottom": 0.24})

    # (a) 2D shield geometry
    ax = axes[0]
    gp = np.linspace(-sm * 1.15, sm * 1.15, 280)
    P, Q = np.meshgrid(gp, gp)
    feas = (P * P + Q * Q <= sm * sm) & (P >= p_min) & (P <= p_max)
    for k in range(len(a_c)):
        feas = feas & (a_c[k] * P + b_c[k] * Q <= c_c[k])
    ax.contourf(P, Q, feas.astype(float), levels=[0.5, 1.5], colors=["#D5F5E3"], alpha=0.85, zorder=1)
    ax.contour(P, Q, feas.astype(float), levels=[0.5], colors=["#1E8449"], linewidths=1.4, zorder=3)

    th = np.linspace(0, 2 * np.pi, 360)
    ax.plot(sm * np.cos(th), sm * np.sin(th), color="#2C3E50", lw=1.4, label=f"$S_{{\\max}}={sm:.0f}$ kVA")
    ax.axvline(p_min, color="#2980B9", ls="--", lw=1.1, label="$[P_{\\min},P_{\\max}]$")
    ax.axvline(p_max, color="#2980B9", ls="--", lw=1.1)
    for k in range(len(a_c)):
        if abs(b_c[k]) > 1e-12:
            ql = (c_c[k] - a_c[k] * gp) / b_c[k]
            mask = np.abs(ql) <= sm * 1.35
            if np.any(mask):
                ax.plot(gp[mask], ql[mask], color="#E67E22" if k < len(a_c) // 2 else "#8E44AD", lw=0.9, ls="-.", alpha=0.8)

    for kp in range(len(probe)):
        ax.annotate(
            "", xy=(proj[kp, 0], proj[kp, 1]), xytext=(probe[kp, 0], probe[kp, 1]),
            arrowprops=dict(arrowstyle="->", color="#7F8C8D", lw=0.85, shrinkA=0, shrinkB=0), zorder=4
        )
    ax.scatter(probe[:, 0], probe[:, 1], s=17, color="#7F8C8D", alpha=0.8, label="Raw", zorder=5)
    ax.scatter(proj[:, 0], proj[:, 1], s=20, color="#1E8449", marker="s", label="Projected", zorder=6)
    ax.scatter([d["p_safe"][t_idx]], [d["q_safe"][t_idx]], s=82, color="#C0392B", marker="*", edgecolors="#111", lw=0.55, label="Operating pt.", zorder=7)
    ax.set_xlim(-sm * 1.26, sm * 1.26)
    ax.set_ylim(-sm * 1.26, sm * 1.26)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Active power $P_i$ (kW)")
    ax.set_ylabel("Reactive power $Q_i$ (kVar)")
    ax.legend(loc="lower left", fontsize=6.0, ncol=2, frameon=True, framealpha=0.9)
    _subcap(ax, "(a) 2D shield projection", y=-0.22)

    # (b) Gradient conflict
    ax = axes[1]
    X, Y = np.meshgrid(lin, lin)
    qr = d["qr_field"][t_idx]
    bc = d["bc_field"][t_idx]
    cf = ax.contourf(X, Y, qr, levels=18, cmap="viridis", alpha=0.88)
    cb1 = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cb1.set_label("$Q_{r,1}$", fontsize=7.4, fontweight="normal")
    cb1.ax.tick_params(labelsize=6.8)
    cs0 = ax.contour(X, Y, bc, levels=[-0.18, -0.08, 0.0], colors=["#5DADE2", "#F4D03F", "#E74C3C"], linewidths=[1.0, 1.4, 1.8])
    ax.clabel(cs0, fmt={-0.18: "-0.18", -0.08: "-δ", 0.0: "B=0"}, fontsize=6.2)

    step = 4
    ur = d["ur_field"][t_idx]
    un_r = np.maximum(1e-8, np.linalg.norm(ur, axis=-1, keepdims=True))
    ub = d["ub_field"][t_idx]
    un_b = np.maximum(1e-8, np.linalg.norm(ub, axis=-1, keepdims=True))
    ax.quiver(X[::step, ::step], Y[::step, ::step], (ur / un_r)[::step, ::step, 0], (ur / un_r)[::step, ::step, 1],
              color="white", scale=18, width=0.0055, alpha=0.85, label="$\\hat{u}_r$")
    ax.quiver(X[::step, ::step], Y[::step, ::step], (ub / un_b)[::step, ::step, 0], (ub / un_b)[::step, ::step, 1],
              color="#FF5733", scale=18, width=0.0055, alpha=0.90, label="$\\hat{u}_b$")
    ax.scatter([d["a_exec"][t_idx, 0]], [d["a_exec"][t_idx, 1]], s=90, color="#C0392B", marker="*", edgecolors="white", lw=0.6, zorder=7)
    ax.set_xlabel("Action $a_{P,i}$")
    ax.set_ylabel("Action $a_{Q,i}$")
    ax.legend(loc="lower left", fontsize=6.3, frameon=True, framealpha=0.9)
    _subcap(ax, "(b) Normalized gradients", y=-0.22)

    # (c) Smooth E-M vector field
    ax = axes[2]
    b_norm = TwoSlopeNorm(vmin=min(-0.22, float(bc.min())), vcenter=0.0, vmax=max(0.08, float(bc.max())))
    cfb = ax.contourf(X, Y, bc, levels=18, cmap="RdYlGn_r", norm=b_norm, alpha=0.78)
    cb2 = fig.colorbar(cfb, ax=ax, fraction=0.046, pad=0.04)
    cb2.set_label("$B_{\\alpha,\\mathrm{eff}}$", fontsize=7.4, fontweight="normal")
    cb2.ax.tick_params(labelsize=6.8)
    ax.contour(X, Y, bc, levels=[-0.08, 0.0], colors=["#2C3E50", "#922B21"], linewidths=[1.2, 1.7], linestyles=["--", "-"])

    ds = d["dstar_field"][t_idx]
    rl = d["raw_lag_field"][t_idx]
    ax.streamplot(lin, lin, ds[:, :, 0], ds[:, :, 1], color="#1B4F72", density=1.1, linewidth=0.95, arrowsize=0.85)
    ax.quiver(X[::step, ::step], Y[::step, ::step], rl[::step, ::step, 0], rl[::step, ::step, 1],
              color="#7D3C98", scale=19, width=0.005, alpha=0.70, label="Raw Lagrangian")
    ax.plot([], [], color="#1B4F72", lw=1.4, label="E-M direction $d_i^*$")
    ax.scatter([d["a_exec"][t_idx, 0]], [d["a_exec"][t_idx, 1]], s=90, color="#C0392B", marker="*", edgecolors="white", lw=0.6, zorder=7, label="Action")
    ax.set_xlabel("Action $a_{P,i}$")
    ax.set_ylabel("Action $a_{Q,i}$")
    ax.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.9)
    _subcap(ax, "(c) E-M projected field", y=-0.22)

    return _save_fig(fig, out_dir, "fig3_pq_capability_shield_and_em_vector_field")


# ---------------------------------------------------------------------------
# Figure 4: Physics-Biased GAT Attention & Impedance Mismatch Sweep
# ---------------------------------------------------------------------------
def plot_fig4_gat_and_znoise(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    attn = np.load(os.path.join(tel_dir, "exp3a_gat_attention.npz"), allow_pickle=False)
    zsw = json.load(open(os.path.join(tel_dir, "exp3b_znoise_sweep.json"), "r", encoding="utf-8"))
    names = [str(x).replace("bus", "") for x in attn["entity_names"]]

    fig = plt.figure(figsize=(11.2, 6.5))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.12, 0.96], hspace=0.52, wspace=0.30, bottom=0.12)

    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(attn["kron_ratio_nom"], cmap="magma", vmin=0, vmax=1.0, aspect="auto")
    cb0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)
    cb0.ax.tick_params(labelsize=6.6)
    _subcap(ax0, "(a) Kron coupling", y=-0.28)

    ax1 = fig.add_subplot(gs[0, 1])
    if "pg_attn_nom" in attn:
        pg_a = attn["pg_attn_nom"].mean(axis=0)
        vmax_a = max(0.08, float(np.percentile(pg_a, 99)))
        im1 = ax1.imshow(pg_a, cmap="YlOrRd", vmin=0, vmax=vmax_a, aspect="auto")
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        cb1.ax.tick_params(labelsize=6.6)
    _subcap(ax1, "(b) PG-DVMARL attention", y=-0.28)

    ax2 = fig.add_subplot(gs[0, 2])
    if "plain_attn_nom" in attn:
        pl_a = attn["plain_attn_nom"].mean(axis=0)
        vmax_p = max(0.08, float(np.percentile(pl_a, 99)))
        im2 = ax2.imshow(pl_a, cmap="YlOrRd", vmin=0, vmax=vmax_p, aspect="auto")
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        cb2.ax.tick_params(labelsize=6.6)
        _subcap(ax2, "(c) Plain GAT attention", y=-0.28)
    elif "pg_attn_n1" in attn and "pg_attn_nom" in attn:
        diff = attn["pg_attn_n1"].mean(axis=0) - attn["pg_attn_nom"].mean(axis=0)
        im2 = ax2.imshow(diff, cmap="coolwarm", vmin=-0.05, vmax=0.05, aspect="auto")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        _subcap(ax2, "(c) $N-1$ attention shift", y=-0.28)

    tick_idx = np.arange(0, len(names), 3)
    tick_lbl = [names[i] for i in tick_idx]
    for axm in (ax0, ax1, ax2):
        axm.set_xticks(tick_idx)
        axm.set_xticklabels(tick_lbl, fontsize=6.5, rotation=45)
        axm.set_yticks(tick_idx)
        axm.set_yticklabels(tick_lbl, fontsize=6.5)
        axm.set_xlabel("Entity $j$")
        axm.set_ylabel("Entity $i$")
        axm.grid(False)

    ax3 = fig.add_subplot(gs[1, 0:2])
    eps = np.array(zsw["noise_levels_pct"], dtype=float)
    for m_name, res in zsw["results"].items():
        col = METHOD_COLORS.get(m_name, "#555555")
        sl = SHORT_LABEL.get(m_name, m_name)
        arr = np.array(res["vvr_pct"], dtype=float)
        mu, sd = arr.mean(axis=1), arr.std(axis=1)
        ax3.plot(eps, mu, marker="o", lw=1.9 if m_name == "PG-DVMARL" else 1.35, ms=4.8, color=col, label=sl)
        ax3.fill_between(eps, np.maximum(0, mu - sd), mu + sd, color=col, alpha=0.13)
    ax3.set_xlabel("Impedance error (%)")
    ax3.set_ylabel("VVR (%)")
    ax3.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.9)
    _subcap(ax3, "(d) VVR vs. impedance error", y=-0.28)

    ax4 = fig.add_subplot(gs[1, 2])
    for m_name, res in zsw["results"].items():
        col = METHOD_COLORS.get(m_name, "#555555")
        arr = np.array(res["cost_usd"], dtype=float)
        mu, sd = arr.mean(axis=1), arr.std(axis=1)
        ax4.plot(eps, mu, marker="s", lw=1.8 if m_name == "PG-DVMARL" else 1.3, ms=4.2, color=col)
        ax4.fill_between(eps, mu - sd, mu + sd, color=col, alpha=0.12)
    ax4.set_xlabel("Impedance error (%)")
    ax4.set_ylabel("Daily cost ($)")
    _subcap(ax4, "(e) Cost vs. impedance error", y=-0.28)

    return _save_fig(fig, out_dir, "fig4_physics_gat_attention_and_impedance_robustness")


# ---------------------------------------------------------------------------
# Figure 5: Cascading N-1 + Plug-and-Play & 7-Day Rolling Horizon
# ---------------------------------------------------------------------------
def plot_fig5_transient_and_7day(v4_dir: str, out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    cont = _unpack_nested_npz(os.path.join(tel_dir, "exp3c_contingency.npz"))
    trajs_p = os.path.join(v4_dir, "eval_ieee33_multiseason_7day/trajectories_24h_7day.json")
    trajs7 = json.load(open(trajs_p, "r", encoding="utf-8")) if os.path.exists(trajs_p) else {}
    hrs = np.arange(96) * 0.25

    fig = plt.figure(figsize=(10.6, 8.2))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1.05, 0.90, 1.12], hspace=0.52, bottom=0.09)

    ax0 = fig.add_subplot(gs[0])
    ax0.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.35)
    ax0.axhline(0.95, color="#2C3E50", ls="--", lw=0.85)
    ax0.axhline(1.05, color="#2C3E50", ls="--", lw=0.85)
    ax0.axvline(8.0, color="#00A6D6", ls="--", lw=1.25)
    ax0.axvspan(11.5, 16.0, color="#FDEBD0", alpha=0.45)
    ax0.text(8.15, 1.059, "$N-1$ switching", fontsize=6.8, color="#0E6251", fontweight="normal", va="top")
    ax0.text(13.75, 1.059, "25% DER dropout", ha="center", fontsize=6.8, color="#9C640C", fontweight="normal", va="top")
    for k in ("droop", "safety_layer", "pg_dvmarl"):
        if k not in cont:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        lw, alpha, zo = (0.85, 0.40, 1) if k == "droop" else ((1.9, 1.0, 5) if k == "pg_dvmarl" else (1.2, 0.90, 3))
        ax0.plot(hrs, cont[k]["v_min_env"], color=col, lw=lw, alpha=alpha, zorder=zo, label=lbl)
        ax0.plot(hrs, cont[k]["v_max_env"], color=col, lw=lw * 0.85, alpha=alpha * 0.9, zorder=zo)
    ax0.set_ylabel("Voltage (p.u.)")
    ax0.set_xlim(0, 23.75)
    ax0.set_ylim(0.912, 1.066)
    ax0.set_xticks(np.arange(0, 25, 2))
    ax0.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])
    ax0.legend(loc="lower left", ncol=3, fontsize=7.0, frameon=True, framealpha=0.9)
    _subcap(ax0, "(a) Voltage envelope under $N-1$ and dropout", y=-0.24)

    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax1.axvline(8.0, color="#00A6D6", ls="--", lw=1.25)
    ax1.axvspan(11.5, 16.0, color="#FDEBD0", alpha=0.45)
    q_pg = cont["pg_dvmarl"]["q_der_kvar"]
    amask = cont["pg_dvmarl"]["act_mask_hist"]
    dropped_idx = np.where(~amask[50])[0]
    surv_idx = np.where(amask[50])[0]
    ax1.plot(hrs, q_pg[:, dropped_idx].sum(axis=1), color="#95A5A6", lw=1.5, ls="--", label="Dropped DERs (25%)")
    ax1.plot(hrs, q_pg[:, surv_idx].sum(axis=1), color="#C0392B", lw=1.8, label="Surviving DERs (75%)")
    ax1.fill_between(hrs, 0, q_pg[:, surv_idx].sum(axis=1), color="#C0392B", alpha=0.13)
    ax1.axhline(0, color="#555", lw=0.7)
    ax1.set_ylabel("Reactive power (kVar)")
    ax1.set_xlabel("Time (h)")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True, framealpha=0.9)
    _subcap(ax1, "(b) Reactive power redistribution", y=-0.34)

    ax2 = fig.add_subplot(gs[2])
    t7 = np.arange(672) * 0.25
    season_labels = ["D1: Trap", "D2: Sum.", "D3: Cld.", "D4: Win.", "D5: Trap", "D6: Sum.", "D7: Cld."]
    for day in range(7):
        ax2.axvline(day * 24, color="#BDC3C7", lw=0.7, ls=":")
        ax2.text(day * 24 + 12, 1.064, season_labels[day], ha="center", va="top", fontsize=6.5, color="#34495E", fontweight="normal")
    ax2.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.35)
    ax2.axhline(0.95, color="#2C3E50", ls="--", lw=0.8)
    ax2.axhline(1.05, color="#2C3E50", ls="--", lw=0.8)
    if "Single-Step Safety Layer_7day" in trajs7:
        tr_sl = trajs7["Single-Step Safety Layer_7day"]
        n7 = min(len(t7), len(tr_sl["v_min"]))
        ax2.plot(t7[:n7], tr_sl["v_min"][:n7], color="#CC79A7", lw=1.0, alpha=0.85, label="Safety Layer")
        ax2.plot(t7[:n7], tr_sl["v_max"][:n7], color="#CC79A7", lw=0.9, alpha=0.75)
    if "PG-DVMARL_7day" in trajs7:
        tr_pg = trajs7["PG-DVMARL_7day"]
        n7 = min(len(t7), len(tr_pg["v_min"]))
        ax2.plot(t7[:n7], tr_pg["v_min"][:n7], color="#C0392B", lw=1.35, label="PG-DVMARL")
        ax2.plot(t7[:n7], tr_pg["v_max"][:n7], color="#C0392B", lw=1.2)
        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.plot(t7[:n7], np.array(tr_pg["soc_mean"][:n7]) * 100.0, color="#1F618D", lw=1.0, ls=":", alpha=0.82, label="PG SoC")
        ax2_r.set_ylabel("Mean SoC (%)", color="#1F618D", fontsize=8.0, fontweight="normal")
        ax2_r.set_ylim(5, 95)
        ax2_r.tick_params(axis="y", colors="#1F618D", labelsize=7.2)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower left", ncol=3, fontsize=6.8, frameon=True, framealpha=0.9)
    ax2.set_xlim(0, 168)
    ax2.set_xticks(np.arange(0, 169, 24))
    ax2.set_ylim(0.895, 1.072)
    ax2.set_xlabel("Time (h)")
    ax2.set_ylabel("Voltage (p.u.)")
    _subcap(ax2, "(c) Seven-day continuous rolling horizon", y=-0.30)

    return _save_fig(fig, out_dir, "fig5_transient_resilience_and_7day_rolling")


# ---------------------------------------------------------------------------
# Figure 6: Pareto Frontier, Raincloud, Ablation Attribution & Radar
# ---------------------------------------------------------------------------
def plot_fig6_pareto_raincloud_ablation_radar(v4_dir: str, out_dir: str) -> Dict[str, str]:
    ev_main = json.load(open(os.path.join(v4_dir, "eval_ieee33_full5seed/eval_summary.json"), "r", encoding="utf-8"))
    ev_ab = json.load(open(os.path.join(v4_dir, "eval_ieee33_full5seed/ablations/ablation_summary.json"), "r", encoding="utf-8"))
    res = ev_main["results"]
    opf_c = np.array(res["AC-OPF (Oracle)"]["viability_trap"]["daily_cost_usd"], dtype=float)
    opf_mu = float(opf_c.mean())

    fig = plt.figure(figsize=(11.2, 8.2))
    gs = gridspec.GridSpec(2, 2, hspace=0.50, wspace=0.34, bottom=0.11)

    # (a) Pareto frontier
    ax_a = fig.add_subplot(gs[0, 0])
    bubble_offsets = {
        "PG-DVMARL": (4, 13),
        "Distributed ADMM": (2, 16),
        "Single-Step Safety Layer": (34, -26),
        "MAPPO-Lagrangian": (4, 14),
        "DGPPO (5x)": (-12, 16),
        "DGPPO (1x)": (6, 15),
    }
    for m_name, d_sc in res.items():
        if m_name == "AC-OPF (Oracle)" or "viability_trap" not in d_sc:
            continue
        d = d_sc["viability_trap"]
        vvr = float(np.mean(d["vvr_pct"]))
        gap = float(np.mean(d["cost_gap_pct"])) if d.get("cost_gap_pct") else 100.0 * (float(np.mean(d["daily_cost_usd"])) - opf_mu) / opf_mu
        lat = float(np.mean(d["infer_ms"]))
        col = METHOD_COLORS.get(m_name, "#555555")
        sl = SHORT_LABEL.get(m_name, m_name)
        sz = 65.0 + 44.0 * np.log1p(max(0.0, lat)) * 3.8
        ax_a.scatter([gap], [vvr], s=sz, color=col, alpha=0.82, edgecolors="#111111", lw=0.8, zorder=4)
        ox, oy = bubble_offsets.get(m_name, (0, 15))
        ax_a.annotate(f"{sl}\n({lat:.2f} ms)", xy=(gap, vvr), xytext=(ox, oy), textcoords="offset points",
                      ha="center", fontsize=6.2, fontweight="normal", color=col if m_name == "PG-DVMARL" else "#2C3E50", zorder=6)
    ax_a.scatter([0.0], [0.0], s=110, marker="*", color=METHOD_COLORS["AC-OPF"], edgecolors="#111", zorder=5, label="AC-OPF (52 ms)")
    ax_a.set_xlabel("Cost gap (%)")
    ax_a.set_ylabel("VVR (%)")
    ax_a.set_xlim(-2, max(60, 1.12 * max(
        float(np.mean(d_sc["viability_trap"].get("cost_gap_pct", [100.0 * (np.mean(d_sc["viability_trap"]["daily_cost_usd"]) - opf_mu) / opf_mu])))
        for m_name, d_sc in res.items() if m_name != "AC-OPF (Oracle)"
    )))
    ax_a.set_ylim(-4, 72)
    ax_a.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.9)
    _subcap(ax_a, "(a) Pareto frontier", y=-0.22)

    # (b) Seed VVR distributions
    ax_b = fig.add_subplot(gs[0, 1])
    plot_methods = [m for m in ["PG-DVMARL", "Distributed ADMM", "Single-Step Safety Layer", "MAPPO-Lagrangian", "DGPPO (5x)", "DGPPO (1x)", "IEEE 1547 Droop"] if m in res]
    rng_j = np.random.default_rng(7)
    for idx, m_name in enumerate(plot_methods):
        vals = np.array(res[m_name]["viability_trap"]["vvr_pct"], dtype=float)
        col = METHOD_COLORS.get(m_name, "#555")
        if len(vals) >= 3 and np.std(vals) > 0.25:
            kde = gaussian_kde(vals, bw_method=0.65)
            xg = np.linspace(max(0, vals.min() - 4), min(100, vals.max() + 4), 120)
            dens = kde(xg)
            dens = 0.34 * dens / max(1e-8, dens.max())
            ax_b.fill_between(xg, idx + 0.05, idx + 0.05 + dens, color=col, alpha=0.33, lw=0)
            ax_b.plot(xg, idx + 0.05 + dens, color=col, lw=0.85)
        ax_b.boxplot([vals], positions=[idx - 0.12], vert=False, widths=0.18, patch_artist=True,
                     boxprops=dict(facecolor=col, alpha=0.52, edgecolor="#222", lw=0.75),
                     medianprops=dict(color="#111", lw=1.2), whiskerprops=dict(color="#333", lw=0.75),
                     capprops=dict(color="#333", lw=0.75), showfliers=False)
        jit = rng_j.uniform(-0.28, -0.02, size=len(vals))
        ax_b.scatter(vals, np.full_like(vals, idx) + jit, color=col, edgecolors="#111", lw=0.4, s=16, alpha=0.9, zorder=5)
    ax_b.set_yticks(np.arange(len(plot_methods)))
    ax_b.set_yticklabels([SHORT_LABEL.get(m, m) for m in plot_methods], fontsize=7.2)
    ax_b.set_xlabel("VVR (%)")
    ax_b.invert_yaxis()
    _subcap(ax_b, "(b) Multi-seed VVR distribution", y=-0.22)

    # (c) Component ablation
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

    ax_c.bar(xa - w, v_sh, width=w, yerr=e_sh, capsize=2, color="#C0392B", alpha=0.84, edgecolor="#78281F", lw=0.65, label="Shielded")
    ax_c.bar(xa, v_un, width=w, yerr=e_un, capsize=2, color="#E67E22", alpha=0.82, edgecolor="#935116", lw=0.65, label="Unshielded")
    ax_c.bar(xa + w, v_n1, width=w, yerr=e_n1, capsize=2, color="#2980B9", alpha=0.82, edgecolor="#1B4F72", lw=0.65, label="$N-1$")
    compact_ab = {
        "PG-DVMARL (Full)": "Full",
        "w/o Distributional CVaR": "w/o\nCVaR",
        "w/o Lower Truncation": "w/o\nTrunc.",
        "w/o E-M Projection": "w/o\nE-M",
        "w/o Impedance Bias": "w/o\nZ-Bias",
        "w/o Shield Penalty": "w/o\nShield",
    }
    ax_c.set_xticks(xa)
    ax_c.set_xticklabels([compact_ab.get(n, n) for n in ab_names], fontsize=7.0)
    ax_c.set_ylabel("VVR (%)")
    ax_c.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.9)
    _subcap(ax_c, "(c) Component ablation", y=-0.24)

    # (d) Normalized radar
    ax_d = fig.add_subplot(gs[1, 1], polar=True)
    axes_labels = ["Safety", "Economy", "Thermal", "Balance", "$N-1$", "Speed"]
    angles = np.linspace(0, 2 * np.pi, len(axes_labels), endpoint=False).tolist()
    angles += angles[:1]
    for m_name in [m for m in ["PG-DVMARL", "Distributed ADMM", "Single-Step Safety Layer", "MAPPO-Lagrangian", "DGPPO (5x)"] if m in res]:
        vt = res[m_name]["viability_trap"]
        n1 = res[m_name].get("n1_reconfig", vt)
        vvr_s = np.clip(1.0 - float(np.mean(vt["vvr_pct"])) / 60.0, 0.05, 1.0)
        gap_v = float(np.mean(vt["cost_gap_pct"])) if vt.get("cost_gap_pct") else 100.0 * (float(np.mean(vt["daily_cost_usd"])) - opf_mu) / opf_mu
        econ_s = np.clip(1.0 - gap_v / 60.0, 0.05, 1.0)
        th_s = np.clip((118.0 - float(np.mean(vt["max_theta_hs_c"]))) / 25.0, 0.05, 1.0)
        vuf_s = np.clip(1.0 - float(np.mean(vt["max_vuf_pct"])) / 2.5, 0.05, 1.0)
        n1_s = np.clip(1.0 - float(np.mean(n1["vvr_pct"])) / 60.0, 0.05, 1.0)
        lat = max(0.05, float(np.mean(vt["infer_ms"])))
        spd_s = np.clip(1.0 - np.log10(lat / 0.25) / 2.5, 0.08, 1.0)
        vals = [vvr_s, econ_s, th_s, vuf_s, n1_s, spd_s, vvr_s]
        col = METHOD_COLORS.get(m_name, "#555")
        ax_d.plot(angles, vals, color=col, lw=2.0 if m_name == "PG-DVMARL" else 1.25, label=SHORT_LABEL.get(m_name, m_name))
        ax_d.fill(angles, vals, color=col, alpha=0.13 if m_name == "PG-DVMARL" else 0.05)

    ax_d.set_theta_offset(np.pi / 2)
    ax_d.set_theta_direction(-1)
    ax_d.set_xticks(angles[:-1])
    ax_d.set_xticklabels(axes_labels, fontsize=7.2, fontweight="normal")
    ax_d.set_ylim(0, 1.05)
    ax_d.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_d.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=6.2)
    ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=3, fontsize=6.5, frameon=False)
    _subcap(ax_d, "(d) Normalized multi-criteria radar", y=-0.18)

    return _save_fig(fig, out_dir, "fig6_pareto_raincloud_ablation_and_radar")


# ---------------------------------------------------------------------------
# Figure 7: Hyperparameter Sensitivity U-Curves
# ---------------------------------------------------------------------------
def plot_fig7_sensitivity(out_dir: str) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    sens = json.load(open(os.path.join(tel_dir, "exp4_sensitivity.json"), "r", encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4), gridspec_kw={"hspace": 0.50, "wspace": 0.36, "bottom": 0.12})
    specs = [
        ("delta_cap", "$\\delta_{\\mathrm{cap}}$", "(a) Truncation cap $\\delta_{\\mathrm{cap}}$", 0.18, axes[0, 0]),
        ("alpha_cvar", "$\\alpha_{\\mathrm{CVaR}}$", "(b) Tail risk level $\\alpha_{\\mathrm{CVaR}}$", 0.95, axes[0, 1]),
        ("k_m", "$K_m$", "(c) E-M inner steps $K_m$", 3, axes[1, 0]),
        ("k_hop", "$k_{\\mathrm{hop}}$", "(d) Communication radius $k_{\\mathrm{hop}}$", 2, axes[1, 1]),
    ]

    for key, xl, cap, best_x, ax in specs:
        g = sens[key]
        x = np.array(g["x"], dtype=float)
        vm, vs = np.array(g["vvr_mean"], dtype=float), np.array(g["vvr_std"], dtype=float)
        cm, cs = np.array(g["cost_mean"], dtype=float), np.array(g["cost_std"], dtype=float)
        ok = np.isfinite(vm)
        x, vm, vs, cm, cs = x[ok], vm[ok], vs[ok], cm[ok], cs[ok]

        ax.errorbar(x, vm, yerr=vs, marker="o", ms=5.0, lw=1.8, capsize=2.8, color="#C0392B", label="VVR (%)")
        ax.fill_between(x, np.maximum(0, vm - vs), vm + vs, color="#C0392B", alpha=0.13)
        ax.axvline(best_x, color="#27AE60", ls="--", lw=1.1, alpha=0.85, label="Default")
        ax.set_xlabel(xl)
        ax.set_ylabel("VVR (%)", color="#C0392B", fontweight="normal")
        ax.tick_params(axis="y", colors="#C0392B")
        v_hi = float(np.max(vm + vs))
        ax.set_ylim(-0.04 * max(0.2, v_hi), v_hi * 1.28)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.errorbar(x, cm, yerr=cs, marker="s", ms=4.4, lw=1.4, ls="-.", capsize=2.8, color="#0072B2", label="Cost ($)")
        c_lo, c_hi = float(np.min(cm - cs)), float(np.max(cm + cs))
        span = max(50.0, c_hi - c_lo)
        ax2.set_ylim(c_lo - 0.08 * span, c_hi + 0.30 * span)
        ax2.set_ylabel("Daily cost ($)", color="#0072B2", fontweight="normal")
        ax2.tick_params(axis="y", colors="#0072B2")

        h1, lb1 = ax.get_legend_handles_labels()
        h2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, lb1 + lb2, loc="upper center", fontsize=6.5, ncol=3, frameon=True, framealpha=0.9)
        if key == "k_hop":
            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(["1 (~56 B)", "2 (~104 B)", "3 (~168 B)"], fontsize=7.2)
        _subcap(ax, cap, y=-0.27)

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

    fig = plt.figure(figsize=(11.2, 7.3))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.22, 1.0], hspace=0.58, wspace=0.25, bottom=0.10)

    base_key = "safety_layer" if "safety_layer" in runs else "droop"
    base_lbl = METHOD_KEY_TO_LABEL[base_key]
    ax_a = fig.add_subplot(gs[0, 0])
    nv_a = _draw_feeder_snapshot(
        ax_a, layout,
        runs[base_key]["v_bus_worst"][t_ev],
        runs[base_key]["br_enabled"][t_ev],
        runs[base_key]["br_loading_pct"][t_ev],
        cmap, norm, is_123=True,
    )
    _subcap(ax_a, f"(a) {base_lbl}, 19:45 ({nv_a}/121 violated)", y=-0.05)

    ax_b = fig.add_subplot(gs[0, 1])
    nv_b = _draw_feeder_snapshot(
        ax_b, layout,
        runs["pg_dvmarl"]["v_bus_worst"][t_ev],
        runs["pg_dvmarl"]["br_enabled"][t_ev],
        runs["pg_dvmarl"]["br_loading_pct"][t_ev],
        cmap, norm, is_123=True,
    )
    _subcap(ax_b, f"(b) PG-DVMARL, 19:45 ({nv_b}/121 violated)", y=-0.05)

    cax = fig.add_axes([0.30, 0.456, 0.40, 0.016])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Worst-phase voltage (p.u.)", fontsize=7.6, fontweight="normal")
    cb.ax.tick_params(labelsize=7.0)

    # (c) 24 h envelope
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.36)
    ax_c.axhline(0.95, color="#2C3E50", ls="--", lw=0.85)
    ax_c.axhline(1.05, color="#2C3E50", ls="--", lw=0.85)
    for k in ("droop", "safety_layer", "pg_dvmarl"):
        if k not in runs:
            continue
        lbl = METHOD_KEY_TO_LABEL[k]
        col = METHOD_COLORS[lbl]
        lw, alpha, zo = (0.85, 0.38, 1) if k == "droop" else ((1.85, 1.0, 5) if k == "pg_dvmarl" else (1.2, 0.90, 3))
        ax_c.plot(hrs, runs[k]["v_min_env"], color=col, lw=lw, alpha=alpha, zorder=zo, label=lbl)
        ax_c.plot(hrs, runs[k]["v_max_env"], color=col, lw=lw * 0.82, alpha=alpha * 0.9, zorder=zo)
    ax_c.plot(hrs, runs["pg_dvmarl"]["v_bus_worst"][:, b610_i], color="#6C3483", lw=1.5, ls=":", label="bus610 (PG)")
    ax_c.set_xlim(0, 23.75)
    ax_c.set_xticks(np.arange(0, 25, 4))
    ax_c.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 4)])
    ax_c.set_xlabel("Time (h)")
    ax_c.set_ylabel("Voltage (p.u.)")
    ax_c.legend(loc="lower left", fontsize=6.6, ncol=2, frameon=True, framealpha=0.9)
    _subcap(ax_c, "(c) Voltage envelope and bus610", y=-0.24)

    # (d) Learning curves
    ax_d = fig.add_subplot(gs[1, 1])
    for m_name, cdata in curves.items():
        if not cdata.get("episodes"):
            continue
        ep = np.array(cdata["episodes"], dtype=float)
        mu = np.array(cdata["vvr_mean"], dtype=float)
        sd = np.array(cdata["vvr_std"], dtype=float)
        col = METHOD_COLORS.get(m_name, "#555")
        ax_d.plot(ep, mu, lw=1.9 if m_name == "PG-DVMARL" else 1.3, color=col, label=SHORT_LABEL.get(m_name, m_name))
        ax_d.fill_between(ep, np.maximum(0, mu - sd), mu + sd, color=col, alpha=0.13)
    ax_d.set_xlabel("Training episodes")
    ax_d.set_ylabel("VVR (%)")
    ax_d.legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.9)
    _subcap(ax_d, "(d) Training convergence", y=-0.24)

    return _save_fig(fig, out_dir, "fig8_ieee123_multivoltage_scalability_atlas")


def render_all_tsg_figures(v4_dir: str, out_dir: str) -> Dict[str, Dict[str, str]]:
    setup_ieee_style()
    manifest: Dict[str, Dict[str, str]] = {}
    manifest["fig1"] = plot_fig1_ieee33_spatial(out_dir)
    manifest["fig2"] = plot_fig2_viability_trap(out_dir)
    manifest["fig3"] = plot_fig3_pq_and_em(out_dir)
    manifest["fig4"] = plot_fig4_gat_and_znoise(out_dir)
    manifest["fig5"] = plot_fig5_transient_and_7day(v4_dir, out_dir)
    manifest["fig6"] = plot_fig6_pareto_raincloud_ablation_radar(v4_dir, out_dir)
    manifest["fig7"] = plot_fig7_sensitivity(out_dir)
    manifest["fig8"] = plot_fig8_ieee123_atlas(out_dir)
    return manifest
