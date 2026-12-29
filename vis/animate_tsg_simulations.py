"""High-resolution dynamic power-grid simulation animations (.gif + H.264 .mp4).

Renders 4 synchronized 96-frame (15-min interval, 8 fps = 12 s) IEEE TSG simulations:
  1. `sim1_ieee33_24h_viability_trap`:  3-way live IEEE 33-bus digital twin + CVaR early-warning fan
  2. `sim2_ieee33_n1_fault_and_plug_play`: Live N-1 fault isolation, tie1 closure & 25% DER PnP
  3. `sim3_inverter_pq_shield_and_em_field`: Micro-level 2D (P, Q) KKT shield + E-M vector field
  4. `sim4_ieee123_multivoltage_24h`:  123-bus multi-voltage (4.16 kV / 0.48 kV) live comparison
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from PIL import Image

from .plot_tsg_suite import (
    METHOD_COLORS,
    METHOD_KEY_TO_LABEL,
    _draw_feeder_snapshot,
    _unpack_nested_npz,
    _voltage_cmap,
    setup_ieee_style,
)


def _encode_gif_and_mp4(
    frame_dir: str,
    n_frames: int,
    out_dir: str,
    stem: str,
    fps: int = 8,
    gif_max_colors: int = 128,
) -> Dict[str, str]:
    anim_dir = os.path.join(out_dir, "animations")
    os.makedirs(anim_dir, exist_ok=True)
    gif_p = os.path.join(anim_dir, f"{stem}.gif")
    mp4_p = os.path.join(anim_dir, f"{stem}.mp4")

    # 1. Encode palette-optimized GIF via Pillow (skipping every other frame only if huge; keep full 96 for <=1200px)
    pil_frames: List[Image.Image] = []
    for i in range(n_frames):
        fp = os.path.join(frame_dir, f"frame_{i:04d}.png")
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            # Moderate width for crisp yet shareable GIF (< 8-12 MB)
            if rgb.width > 1080:
                new_h = int(round(rgb.height * 1080.0 / rgb.width))
                rgb = rgb.resize((1080, new_h), Image.Resampling.LANCZOS)
            pil_frames.append(rgb.quantize(colors=gif_max_colors, method=Image.Quantize.FASTOCTREE))

    pil_frames[0].save(
        gif_p,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(1000.0 / float(fps))),
        loop=0,
        optimize=True,
    )

    # 2. Encode H.264 MP4 (yuv420p for universal playback) via ffmpeg
    ffmpeg_bin = shutil.which("ffmpeg")
    out_paths = {"gif": gif_p}
    if ffmpeg_bin:
        pattern = os.path.join(frame_dir, "frame_%04d.png")
        # Pad width/height to even pixels required by yuv420p
        cmd_h264 = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-framerate", str(fps),
            "-i", pattern,
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
            mp4_p,
        ]
        res = subprocess.run(cmd_h264, capture_output=True, text=True)
        if res.returncode != 0:
            # Fallback to mpeg4 if libx264 unavailable
            cmd_mp4 = [
                ffmpeg_bin, "-y", "-loglevel", "error",
                "-framerate", str(fps),
                "-i", pattern,
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "mpeg4", "-q:v", "5", "-pix_fmt", "yuv420p",
                mp4_p,
            ]
            res2 = subprocess.run(cmd_mp4, capture_output=True, text=True)
            if res2.returncode == 0:
                out_paths["mp4"] = mp4_p
        else:
            out_paths["mp4"] = mp4_p
    return out_paths


def _render_sequence(
    out_dir: str,
    stem: str,
    n_frames: int,
    draw_frame_fn: Callable[[int, str], None],
    fps: int = 8,
) -> Dict[str, str]:
    with tempfile.TemporaryDirectory(prefix=f"tsg_{stem}_") as tdir:
        for t in range(n_frames):
            fp = os.path.join(tdir, f"frame_{t:04d}.png")
            draw_frame_fn(t, fp)
        return _encode_gif_and_mp4(tdir, n_frames, out_dir, stem, fps=fps)


def _hhmm(t: int) -> str:
    mins = t * 15
    return f"{(mins // 60) % 24:02d}:{mins % 60:02d}"


def _draw_soc_bars(ax: plt.Axes, layout: Dict[str, Any], soc_vec: np.ndarray, has_bess: np.ndarray, act_mask: Optional[np.ndarray] = None) -> None:
    coords = layout["bus_coords"]
    for b, dinfo in layout["der_info"].items():
        idx = dinfo["act_idx"]
        if act_mask is not None and not bool(act_mask[idx]):
            x, y = coords[b]
            ax.scatter([x], [y], marker="x", s=160, color="#2C3E50", lw=2.0, zorder=9)
            continue
        if not bool(has_bess[idx]):
            continue
        x, y = coords[b]
        s_val = float(np.clip(soc_vec[idx], 0.0, 1.0))
        bw, bh = 0.30, 0.72
        bx, by = x + 0.36, y - 0.36
        ax.add_patch(plt.Rectangle((bx, by), bw, bh, fc="#ECF0F1", ec="#2C3E50", lw=0.6, zorder=7))
        fc = "#27AE60" if s_val > 0.35 else ("#F39C12" if s_val > 0.18 else "#C0392B")
        ax.add_patch(plt.Rectangle((bx, by), bw, bh * s_val, fc=fc, ec="none", zorder=8))


# ---------------------------------------------------------------------------
# Sim 1: 3-Way Live IEEE 33-Bus Digital Twin (24h Viability Trap)
# ---------------------------------------------------------------------------
def animate_sim1_ieee33_24h(out_dir: str, max_frames: int = 96, fps: int = 8) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    layout = json.load(open(os.path.join(tel_dir, "ieee33_layout.json"), "r", encoding="utf-8"))
    meta = json.load(open(os.path.join(tel_dir, "exp1_meta.json"), "r", encoding="utf-8"))
    runs = _unpack_nested_npz(os.path.join(tel_dir, "exp1_ieee33_24h.npz"))
    has_bess = np.array(meta["has_bess"], dtype=bool)
    n_f = min(max_frames, len(runs["pg_dvmarl"]["v_min_env"]))
    hrs = np.arange(len(runs["pg_dvmarl"]["v_min_env"])) * 0.25

    mid_key = "safety_layer" if "safety_layer" in runs else "admm"
    keys = ["droop", mid_key, "pg_dvmarl"]
    titles = [METHOD_KEY_TO_LABEL[k] for k in keys]
    cmap = _voltage_cmap()
    norm = TwoSlopeNorm(vmin=0.92, vcenter=1.00, vmax=1.06)

    # Precompute 64-quantile fan for PG-DVMARL
    z_q = runs["pg_dvmarl"]["z_quantiles"]
    b_cvar = runs["pg_dvmarl"]["b_cvar"].max(axis=1)
    worst_n = np.argmax(runs["pg_dvmarl"]["b_cvar"], axis=1)
    z_w = z_q[np.arange(len(b_cvar)), worst_n, :]
    q10, q90, q99 = np.percentile(z_w, [10, 90, 99], axis=1)
    pv_tot = runs["pg_dvmarl"]["p_pv_avail"].sum(axis=1) / 1000.0
    ev_tot = runs["pg_dvmarl"]["ev_total_kw"] / 1000.0
    ld_tot = runs["pg_dvmarl"]["load_total_kw"] / 1000.0

    def _draw(t: int, fp: str) -> None:
        fig = plt.figure(figsize=(13.2, 6.8), dpi=110)
        gs = gridspec.GridSpec(2, 3, height_ratios=[1.22, 0.95], hspace=0.33, wspace=0.20,
                               left=0.04, right=0.97, top=0.87, bottom=0.09)
        tou_t = float(runs["pg_dvmarl"]["tou_price"][t])
        regime = "PEAK TOU" if tou_t >= 0.25 else ("MIDDAY SOLAR" if 9 <= t * 0.25 <= 16 else "OFF-PEAK")
        fig.suptitle(
            f"PG-DVMARL Live Digital Twin — IEEE 33-Bus Inter-Temporal Viability Trap   |   Time: {_hhmm(t)}   |   TOU: ${tou_t:.2f}/kWh ({regime})",
            fontsize=11.5, fontweight="bold", y=0.965,
        )

        # Top row: 3 synchronized feeder maps
        for ci, (k, ttl) in enumerate(zip(keys, titles)):
            ax = fig.add_subplot(gs[0, ci])
            cum_v = int(np.sum(runs[k]["v_viol_flag"][: t + 1]))
            cum_c = float(np.sum(runs[k]["step_cost"][: t + 1]))
            _draw_feeder_snapshot(
                ax, layout,
                runs[k]["v_bus_worst"][t],
                runs[k]["br_enabled"][t],
                runs[k]["br_loading_pct"][t],
                cmap, norm,
                title=f"{ttl}  |  Viol: {cum_v}/{t+1}  |  ${cum_c:,.0f}",
                is_123=False,
                annotate_worst=True,
            )
            _draw_soc_bars(ax, layout, runs[k]["soc_all"][t], has_bess)

        # Bottom-left: Power profiles (PV, Base Load, EV)
        ax_p = fig.add_subplot(gs[1, 0])
        ax_p.plot(hrs, ld_tot, color="#2C3E50", lw=1.4, label="Total Load (MW)")
        ax_p.fill_between(hrs[: t + 1], 0, pv_tot[: t + 1], color="#F1C40F", alpha=0.45, label="Avail. PV (MW)")
        ax_p.plot(hrs[: t + 1], ev_tot[: t + 1], color="#8E44AD", lw=1.7, label="EV Surge (MW)")
        ax_p.axvline(hrs[t], color="#111", ls="--", lw=1.0)
        ax_p.set_xlim(0, 23.75)
        ax_p.set_xticks([0, 6, 12, 18, 23.75])
        ax_p.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
        ax_p.set_ylabel("Power (MW)")
        ax_p.set_title("Exogenous Load / Solar Cloud / EV Profiles")
        ax_p.legend(loc="upper left", fontsize=6.4)

        # Bottom-middle: Live voltage corridor [V_min, V_max]
        ax_v = fig.add_subplot(gs[1, 1])
        ax_v.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.42)
        ax_v.axhline(0.95, color="#2C3E50", ls="--", lw=0.9)
        ax_v.axhline(1.05, color="#2C3E50", ls="--", lw=0.9)
        for k, ttl in zip(keys, titles):
            col = METHOD_COLORS[ttl]
            lw = 2.0 if k == "pg_dvmarl" else 1.25
            ax_v.plot(hrs[: t + 1], runs[k]["v_min_env"][: t + 1], color=col, lw=lw, label=ttl)
            ax_v.plot(hrs[: t + 1], runs[k]["v_max_env"][: t + 1], color=col, lw=lw * 0.85, alpha=0.8)
        ax_v.axvline(hrs[t], color="#111", ls="--", lw=1.0)
        ax_v.set_xlim(0, 23.75)
        ax_v.set_ylim(0.905, 1.066)
        ax_v.set_xticks([0, 6, 12, 18, 23.75])
        ax_v.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
        ax_v.set_ylabel("Nodal $[V_{\\min}, V_{\\max}]$ (p.u.)")
        ax_v.set_title("Live Voltage Envelope (ANSI [0.95, 1.05])")
        ax_v.legend(loc="lower left", fontsize=6.2)

        # Bottom-right: Live 64-Quantile CVaR Early-Warning Fan & Transformer Thermal
        ax_q = fig.add_subplot(gs[1, 2])
        ax_q.fill_between(hrs[: t + 1], q10[: t + 1], q90[: t + 1], color="#C0392B", alpha=0.18, label="Quantiles [10%, 90%]")
        ax_q.fill_between(hrs[: t + 1], q90[: t + 1], q99[: t + 1], color="#E74C3C", alpha=0.34, label="Tail [90%, 99%]")
        ax_q.plot(hrs[: t + 1], b_cvar[: t + 1], color="#C0392B", lw=2.0, label="$\\max_j B_{0.95,j}(t)$")
        ax_q.axhline(0.0, color="#111", lw=1.0)
        ax_q.axhline(-0.08, color="#27AE60", ls="--", lw=0.9)
        ax_q.axvline(hrs[t], color="#111", ls="--", lw=1.0)
        ax_q.set_xlim(0, 23.75)
        ax_q.set_ylim(min(-0.26, float(q10.min()) - 0.02), max(0.08, float(q99.max()) + 0.03))
        ax_q.set_xticks([0, 6, 12, 18, 23.75])
        ax_q.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
        ax_q.set_ylabel("Viability Barrier $B(t)$")
        hs_now = float(runs["pg_dvmarl"]["theta_hs"][t])
        ax_q.set_title(f"PG 64-Quantile Fan  |  Tr. $\\theta_{{\\mathrm{{hs}}}}$: {hs_now:.1f}°C")
        ax_q.legend(loc="upper left", fontsize=6.0)

        fig.savefig(fp, dpi=110, facecolor="white")
        plt.close(fig)

    print(f"[Anim] Rendering Sim 1 ({n_f} frames)...")
    return _render_sequence(out_dir, "sim1_ieee33_24h_viability_trap", n_f, _draw, fps=fps)


# ---------------------------------------------------------------------------
# Sim 2: Live Cascading N-1 Fault + DER Plug-and-Play Contingency
# ---------------------------------------------------------------------------
def animate_sim2_n1_pnp(out_dir: str, max_frames: int = 96, fps: int = 8) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    layout = json.load(open(os.path.join(tel_dir, "ieee33_layout.json"), "r", encoding="utf-8"))
    meta = json.load(open(os.path.join(tel_dir, "exp1_meta.json"), "r", encoding="utf-8"))
    cont = _unpack_nested_npz(os.path.join(tel_dir, "exp3c_contingency.npz"))
    has_bess = np.array(meta["has_bess"], dtype=bool)
    n_f = min(max_frames, len(cont["pg_dvmarl"]["v_min_env"]))
    hrs = np.arange(len(cont["pg_dvmarl"]["v_min_env"])) * 0.25
    base_key = "safety_layer" if "safety_layer" in cont else "droop"
    cmap = _voltage_cmap()
    norm = TwoSlopeNorm(vmin=0.92, vcenter=1.00, vmax=1.06)

    q_pg = cont["pg_dvmarl"]["q_der_kvar"]
    drop_idx = np.where(~cont["pg_dvmarl"]["act_mask_hist"][50])[0]
    surv_idx = np.where(cont["pg_dvmarl"]["act_mask_hist"][50])[0]

    def _draw(t: int, fp: str) -> None:
        fig = plt.figure(figsize=(12.6, 6.4), dpi=110)
        gs = gridspec.GridSpec(2, 2, height_ratios=[1.25, 0.90], hspace=0.33, wspace=0.18,
                               left=0.05, right=0.97, top=0.87, bottom=0.09)
        if t < 32:
            ev_txt = "NOMINAL TOPOLOGY (100% DERs Online)"
            ev_col = "#1E8449"
        elif t < 46:
            ev_txt = "EVENT 1: N-1 FAULT L_7_8 OPEN  ->  tie1 (8-21) CLOSED"
            ev_col = "#0E6251"
        elif t < 64:
            ev_txt = "EVENT 2: N-1 + 25% DERs DROPPED (Plug-and-Play Outage)"
            ev_col = "#B9770E"
        else:
            ev_txt = "EVENT 3: HOT RECONNECT + EV SURGE (N-1 Topology Active)"
            ev_col = "#922B21"
        fig.suptitle(f"Live Zero-Shot Contingency — Time: {_hhmm(t)}   |   {ev_txt}",
                     fontsize=11.4, fontweight="bold", color=ev_col, y=0.965)

        for ci, k in enumerate((base_key, "pg_dvmarl")):
            ax = fig.add_subplot(gs[0, ci])
            ttl = METHOD_KEY_TO_LABEL[k]
            cv = int(np.sum(cont[k]["v_viol_flag"][: t + 1]))
            _draw_feeder_snapshot(
                ax, layout,
                cont[k]["v_bus_worst"][t],
                cont[k]["br_enabled"][t],
                cont[k]["br_loading_pct"][t],
                cmap, norm,
                title=f"{ttl}  |  Cum. Viol: {cv}/{t+1}",
                is_123=False,
                highlight_tie="tie1" if t >= 32 else None,
            )
            _draw_soc_bars(ax, layout, cont[k]["soc_all"][t], has_bess, act_mask=cont[k]["act_mask_hist"][t])

        ax_v = fig.add_subplot(gs[1, 0])
        ax_v.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.40)
        ax_v.axvline(8.0, color="#00A6D6", ls="--", lw=1.2)
        ax_v.axvspan(11.5, 16.0, color="#FDEBD0", alpha=0.45)
        for k in (base_key, "pg_dvmarl"):
            col = METHOD_COLORS[METHOD_KEY_TO_LABEL[k]]
            ax_v.plot(hrs[: t + 1], cont[k]["v_min_env"][: t + 1], color=col, lw=1.9 if k == "pg_dvmarl" else 1.25, label=METHOD_KEY_TO_LABEL[k])
            ax_v.plot(hrs[: t + 1], cont[k]["v_max_env"][: t + 1], color=col, lw=1.5 if k == "pg_dvmarl" else 1.0, alpha=0.8)
        ax_v.axvline(hrs[t], color="#111", ls="--", lw=1.0)
        ax_v.set_xlim(0, 23.75)
        ax_v.set_ylim(0.915, 1.064)
        ax_v.set_xticks([0, 6, 8, 11.5, 16, 20, 23.75])
        ax_v.set_xticklabels(["00:00", "06:00", "08:00", "11:30", "16:00", "20:00", "24:00"])
        ax_v.set_ylabel("Nodal $[V_{\\min}, V_{\\max}]$ (p.u.)")
        ax_v.set_title("Voltage Corridor Under Cascading Contingencies")
        ax_v.legend(loc="lower left", fontsize=6.8)

        ax_q = fig.add_subplot(gs[1, 1])
        ax_q.axvline(8.0, color="#00A6D6", ls="--", lw=1.2)
        ax_q.axvspan(11.5, 16.0, color="#FDEBD0", alpha=0.45)
        ax_q.plot(hrs[: t + 1], q_pg[: t + 1, drop_idx].sum(axis=1), color="#7F8C8D", ls="--", lw=1.5, label="Dropped DERs (25%) Q")
        ax_q.plot(hrs[: t + 1], q_pg[: t + 1, surv_idx].sum(axis=1), color="#C0392B", lw=1.9, label="Surviving DERs (75%) Q")
        ax_q.fill_between(hrs[: t + 1], 0, q_pg[: t + 1, surv_idx].sum(axis=1), color="#C0392B", alpha=0.15)
        ax_q.axvline(hrs[t], color="#111", ls="--", lw=1.0)
        ax_q.axhline(0, color="#555", lw=0.7)
        ax_q.set_xlim(0, 23.75)
        ax_q.set_ylim(float(q_pg.sum(axis=1).min()) * 1.15 - 60, float(q_pg.sum(axis=1).max()) * 1.15 + 60)
        ax_q.set_xticks([0, 6, 8, 11.5, 16, 20, 23.75])
        ax_q.set_xticklabels(["00:00", "06:00", "08:00", "11:30", "16:00", "20:00", "24:00"])
        ax_q.set_ylabel("Total Reactive Power $Q$ (kVar)")
        ax_q.set_title("PG-DVMARL Neighbor Reactive Power Compensation")
        ax_q.legend(loc="upper left", fontsize=6.8)

        fig.savefig(fp, dpi=110, facecolor="white")
        plt.close(fig)

    print(f"[Anim] Rendering Sim 2 ({n_f} frames)...")
    return _render_sequence(out_dir, "sim2_ieee33_n1_fault_and_plug_play", n_f, _draw, fps=fps)


# ---------------------------------------------------------------------------
# Sim 3: Micro-Level 2D (P, Q) Capability Shield & Smooth E-M Vector Field
# ---------------------------------------------------------------------------
def animate_sim3_pq_em(out_dir: str, max_frames: int = 96, fps: int = 8) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    p_npz = os.path.join(tel_dir, "exp2_pq_em_landscape.npz")
    if not os.path.exists(p_npz):
        return {}
    d = np.load(p_npz, allow_pickle=False)
    sm = float(d["s_max"])
    lin = d["lin"]
    bus_lbl = str(d["target_bus"])
    n_f = min(max_frames, len(d["p_min"]))
    gp = np.linspace(-sm * 1.12, sm * 1.12, 110)
    P, Q = np.meshgrid(gp, gp)
    X, Y = np.meshgrid(lin, lin)
    th = np.linspace(0, 2 * np.pi, 180)
    circ_x, circ_y = sm * np.cos(th), sm * np.sin(th)
    hrs = np.arange(len(d["p_min"])) * 0.25

    def _draw(t: int, fp: str) -> None:
        fig = plt.figure(figsize=(12.2, 5.2), dpi=110)
        gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.05, 0.72], wspace=0.30,
                               left=0.06, right=0.97, top=0.84, bottom=0.13)
        fig.suptitle(f"Live Inverter KKT Shield & Smooth $C^1$ E-M Projection — {bus_lbl} ($S_{{\\max}}={sm:.0f}$ kVA)   |   {_hhmm(t)}",
                     fontsize=11.0, fontweight="bold", y=0.955)

        # Left: Breathing physical (P, Q) feasible polygon
        ax0 = fig.add_subplot(gs[0, 0])
        p_lo, p_hi = float(d["p_min"][t]), float(d["p_max"][t])
        ac, bc, cc = d["a_coef"][t], d["b_coef"][t], d["c_coef"][t]
        feas = (P * P + Q * Q <= sm * sm) & (P >= p_lo) & (P <= p_hi)
        for k in range(len(ac)):
            feas &= (ac[k] * P + bc[k] * Q <= cc[k])
        ax0.contourf(P, Q, feas.astype(float), levels=[0.5, 1.5], colors=["#D5F5E3"], alpha=0.85)
        ax0.plot(circ_x, circ_y, color="#2C3E50", lw=1.6)
        ax0.axvline(p_lo, color="#2980B9", ls="--", lw=1.2)
        ax0.axvline(p_hi, color="#2980B9", ls="--", lw=1.2)
        for k in range(len(ac)):
            if abs(bc[k]) > 1e-12:
                ql = (cc[k] - ac[k] * gp) / bc[k]
                mk = np.abs(ql) <= sm * 1.3
                if np.any(mk):
                    ax0.plot(gp[mk], ql[mk], color="#E67E22" if k < len(ac) // 2 else "#8E44AD", lw=0.85, ls="-.", alpha=0.7)
        t0 = max(0, t - 16)
        ax0.plot(d["p_safe"][t0 : t + 1], d["q_safe"][t0 : t + 1], color="#C0392B", lw=1.4, alpha=0.55)
        ax0.scatter([d["p_safe"][t]], [d["q_safe"][t]], s=110, marker="*", color="#C0392B", edgecolors="#111", lw=0.6, zorder=6)
        ax0.set_xlim(-sm * 1.22, sm * 1.22)
        ax0.set_ylim(-sm * 1.22, sm * 1.22)
        ax0.set_aspect("equal", adjustable="box")
        ax0.set_xlabel("Active Power $P_i$ (kW)")
        ax0.set_ylabel("Reactive Power $Q_i$ (kVar)")
        ax0.set_title("Physical $(P, Q)$ Feasible Set $\\mathcal{C}_i \\cap \\mathcal{H}_i$")

        # Middle: Live B_0.95 barrier contour + C^1 E-M quiver
        ax1 = fig.add_subplot(gs[0, 1])
        bcf = d["bc_field"][t]
        bn = TwoSlopeNorm(vmin=min(-0.22, float(bcf.min())), vcenter=0.0, vmax=max(0.08, float(bcf.max())))
        ax1.contourf(X, Y, bcf, levels=14, cmap="RdYlGn_r", norm=bn, alpha=0.80)
        ax1.contour(X, Y, bcf, levels=[-0.08, 0.0], colors=["#2C3E50", "#922B21"], linewidths=[1.2, 1.7], linestyles=["--", "-"])
        ds = d["dstar_field"][t]
        st = 4
        ax1.quiver(X[::st, ::st], Y[::st, ::st], ds[::st, ::st, 0], ds[::st, ::st, 1], color="#1B4F72", scale=10.5, width=0.006)
        ax1.plot(d["a_exec"][t0 : t + 1, 0], d["a_exec"][t0 : t + 1, 1], color="#C0392B", lw=1.4, alpha=0.55)
        ax1.scatter([d["a_exec"][t, 0]], [d["a_exec"][t, 1]], s=110, marker="*", color="#C0392B", edgecolors="white", lw=0.7, zorder=6)
        ax1.set_xlim(-1.02, 1.02)
        ax1.set_ylim(-1.02, 1.02)
        ax1.set_aspect("equal", adjustable="box")
        ax1.set_xlabel("Normalized Action $a_{P,i}$")
        ax1.set_ylabel("Normalized Action $a_{Q,i}$")
        ax1.set_title("$\\mathrm{CVaR}_{0.95}$ Barrier & $C^1$ E-M Field $d_i^*$")

        # Right: Smooth gate timelines
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.plot(hrs[: t + 1], d["sigma"][: t + 1], color="#2980B9", lw=1.7, label="Risk $\\sigma_i(t)$")
        ax2.plot(hrs[: t + 1], d["eta"][: t + 1], color="#E67E22", lw=1.5, label="Conflict $\\eta_i(t)$")
        ax2.plot(hrs[: t + 1], d["lam"][: t + 1], color="#C0392B", lw=1.7, label="Restore $\\lambda_i(t)$")
        ax2.axvline(hrs[t], color="#111", ls="--", lw=1.0)
        ax2.set_xlim(0, 23.75)
        ax2.set_ylim(-0.05, 1.12)
        ax2.set_xticks([0, 6, 12, 18, 23.75])
        ax2.set_xticklabels(["00", "06", "12", "18", "24"])
        ax2.set_xlabel("Hour of Day")
        ax2.set_ylabel("Smooth Gate Value")
        ax2.set_title("Live E-Step Gates")
        ax2.legend(loc="upper left", fontsize=6.5)

        fig.savefig(fp, dpi=110, facecolor="white")
        plt.close(fig)

    print(f"[Anim] Rendering Sim 3 ({n_f} frames)...")
    return _render_sequence(out_dir, "sim3_inverter_pq_shield_and_em_field", n_f, _draw, fps=fps)


# ---------------------------------------------------------------------------
# Sim 4: IEEE 123-Bus Multi-Voltage (4.16 kV / 0.48 kV) 24h Live Animation
# ---------------------------------------------------------------------------
def animate_sim4_ieee123_24h(out_dir: str, max_frames: int = 96, fps: int = 8) -> Dict[str, str]:
    tel_dir = os.path.join(out_dir, "telemetry")
    layout = json.load(open(os.path.join(tel_dir, "ieee123_layout.json"), "r", encoding="utf-8"))
    runs = _unpack_nested_npz(os.path.join(tel_dir, "exp4_ieee123_24h.npz"))
    bus_names = layout["bus_names"]
    b610_i = bus_names.index("bus610") if "bus610" in bus_names else 0
    n_f = min(max_frames, len(runs["pg_dvmarl"]["v_min_env"]))
    hrs = np.arange(len(runs["pg_dvmarl"]["v_min_env"])) * 0.25
    base_key = "safety_layer" if "safety_layer" in runs else "droop"
    cmap = _voltage_cmap()
    norm = TwoSlopeNorm(vmin=0.92, vcenter=1.00, vmax=1.06)

    def _draw(t: int, fp: str) -> None:
        fig = plt.figure(figsize=(12.8, 6.8), dpi=110)
        gs = gridspec.GridSpec(2, 2, height_ratios=[1.30, 0.85], hspace=0.32, wspace=0.18,
                               left=0.05, right=0.97, top=0.87, bottom=0.09)
        fig.suptitle(f"IEEE 123-Bus Multi-Voltage Feeder (4.16 kV / 0.48 kV bus610) — Live 24h Control   |   {_hhmm(t)}",
                     fontsize=11.4, fontweight="bold", y=0.965)

        for ci, k in enumerate((base_key, "pg_dvmarl")):
            ax = fig.add_subplot(gs[0, ci])
            cv = int(np.sum(runs[k]["v_viol_flag"][: t + 1]))
            cc = float(np.sum(runs[k]["step_cost"][: t + 1]))
            _draw_feeder_snapshot(
                ax, layout,
                runs[k]["v_bus_worst"][t],
                runs[k]["br_enabled"][t],
                runs[k]["br_loading_pct"][t],
                cmap, norm,
                title=f"{METHOD_KEY_TO_LABEL[k]}  |  Viol: {cv}/{t+1}  |  ${cc:,.0f}",
                is_123=True,
            )

        ax_h = fig.add_subplot(gs[1, 0])
        bins = np.linspace(0.91, 1.07, 26)
        ax_h.axvspan(0.95, 1.05, color="#D5F5E3", alpha=0.45)
        ax_h.axvline(0.95, color="#C0392B", ls="--", lw=1.0)
        ax_h.axvline(1.05, color="#C0392B", ls="--", lw=1.0)
        ax_h.hist(runs[base_key]["v_bus_worst"][t], bins=bins, color=METHOD_COLORS[METHOD_KEY_TO_LABEL[base_key]], alpha=0.55, label=METHOD_KEY_TO_LABEL[base_key])
        ax_h.hist(runs["pg_dvmarl"]["v_bus_worst"][t], bins=bins, color=METHOD_COLORS["PG-DVMARL"], alpha=0.72, label="PG-DVMARL")
        ax_h.set_xlabel("Worst-Phase Bus Voltage (p.u.)")
        ax_h.set_ylabel("Bus Count")
        ax_h.set_title(f"Instantaneous 123-Bus Voltage Distribution ({_hhmm(t)})")
        ax_h.legend(loc="upper left", fontsize=6.8)

        ax_v = fig.add_subplot(gs[1, 1])
        ax_v.axhspan(0.95, 1.05, color="#D5F5E3", alpha=0.38)
        ax_v.axhline(0.95, color="#2C3E50", ls="--", lw=0.9)
        ax_v.axhline(1.05, color="#2C3E50", ls="--", lw=0.9)
        for k in (base_key, "pg_dvmarl"):
            col = METHOD_COLORS[METHOD_KEY_TO_LABEL[k]]
            ax_v.plot(hrs[: t + 1], runs[k]["v_min_env"][: t + 1], color=col, lw=1.9 if k == "pg_dvmarl" else 1.25, label=METHOD_KEY_TO_LABEL[k])
            ax_v.plot(hrs[: t + 1], runs[k]["v_max_env"][: t + 1], color=col, lw=1.4 if k == "pg_dvmarl" else 1.0, alpha=0.8)
        ax_v.plot(hrs[: t + 1], runs["pg_dvmarl"]["v_bus_worst"][: t + 1, b610_i], color="#6C3483", lw=1.5, ls=":", label="PG 0.48 kV bus610")
        ax_v.axvline(hrs[t], color="#111", ls="--", lw=1.0)
        ax_v.set_xlim(0, 23.75)
        ax_v.set_xticks([0, 6, 12, 18, 23.75])
        ax_v.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
        ax_v.set_ylabel("Nodal Voltage (p.u.)")
        hs_now = float(runs["pg_dvmarl"]["theta_hs"][t])
        ax_v.set_title(f"Voltage Corridor & 0.48 kV bus610  |  Tr. $\\theta_{{\\mathrm{{hs}}}}$: {hs_now:.1f}°C")
        ax_v.legend(loc="lower left", fontsize=6.4, ncol=2)

        fig.savefig(fp, dpi=110, facecolor="white")
        plt.close(fig)

    print(f"[Anim] Rendering Sim 4 ({n_f} frames)...")
    return _render_sequence(out_dir, "sim4_ieee123_multivoltage_24h", n_f, _draw, fps=fps)


def render_all_tsg_animations(out_dir: str, max_frames: int = 96, fps: int = 8) -> Dict[str, Dict[str, str]]:
    setup_ieee_style()
    manifest: Dict[str, Dict[str, str]] = {}
    manifest["sim1"] = animate_sim1_ieee33_24h(out_dir, max_frames=max_frames, fps=fps)
    manifest["sim2"] = animate_sim2_n1_pnp(out_dir, max_frames=max_frames, fps=fps)
    manifest["sim3"] = animate_sim3_pq_em(out_dir, max_frames=max_frames, fps=fps)
    manifest["sim4"] = animate_sim4_ieee123_24h(out_dir, max_frames=max_frames, fps=fps)
    return manifest
