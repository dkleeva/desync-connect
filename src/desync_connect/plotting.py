"""Publication-ready visualisations for CD-PSIICOS network and rank-sweep results."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.ticker import MaxNLocator
from nilearn import plotting

from .pipeline import PipelineResult

# Colour palette matching the NeuroImage 2026 figures
BURGUNDY = "#A83567"
PINK = "#B83E72"
BLUE = "#1565C0"

CMAP_SUBPOP = LinearSegmentedColormap.from_list("drv_res", [BLUE, "#DFE3E8", PINK])
CMAP_RES_LINES = LinearSegmentedColormap.from_list("burg", ["#E8AEC8", "#7A1E48"])
CMAP_DRV_LINES = LinearSegmentedColormap.from_list("blue", ["#9EC4E8", "#0B3D75"])
CMAP_DIS_LINES = LinearSegmentedColormap.from_list("dis", ["#F0A899", "#7F1D12"])


def _plot_mean_sem(
    ax: plt.Axes,
    times: np.ndarray,
    data: np.ndarray,
    color: str,
    label: str | None = None,
    lw: float = 2.5,
    alpha_band: float = 0.25,
) -> None:
    """Plot subject-level mean curve with ±SEM shading (gracefully handles N=1)."""
    mean = np.nanmean(data, axis=0)
    ax.plot(times, mean, color=color, lw=lw, label=label)
    if data.shape[0] > 1:
        se = np.nanstd(data, axis=0, ddof=1) / np.sqrt(data.shape[0])
        ax.fill_between(times, mean - se, mean + se, color=color, alpha=alpha_band, lw=0)


def plot_network_summary(
    result: PipelineResult,
    save_path: str | os.PathLike | None = None,
    dpi: int = 150,
) -> plt.Figure:
    """Generate Figure 1: distal network, local counterparts, and time courses.

    Panels:
      - A) Distal network glass brains (axial, coronal, left/right sagittal)
      - B) Local counterparts glass brains
      - C) Time courses (mean ± SEM across subjects): distal coupling,
           local counterparts coupling, and source power of network nodes
    """
    t = result.times
    t0, t1 = result.window
    cm = result.coords_mni
    IND = result.IND
    n_src = cm.shape[0]

    fig = plt.figure(figsize=(22, 12))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.30, wspace=0.20)

    def _draw_brains(slot, pair_idx: np.ndarray, cmap_name: str, title: str, marker_color: str) -> None:
        conn = np.zeros((n_src, n_src), dtype=np.float64)
        for q in pair_idx:
            i, j = IND[q]
            conn[i, j] = conn[j, i] = 1.0
        involved = np.where(np.abs(conn).sum(axis=0) > 0)[0]
        sg = GridSpecFromSubplotSpec(2, 2, subplot_spec=slot, hspace=0.02, wspace=0.02)
        for k, mode in enumerate(["z", "y", "l", "r"]):
            ax = fig.add_subplot(sg[k // 2, k % 2])
            ax.set_axis_off()
            disp = plotting.plot_connectome(
                conn,
                cm,
                node_size=3,
                edge_cmap=cmap_name,
                display_mode=mode,
                axes=ax,
                colorbar=False,
                alpha=0.5,
                edge_kwargs={"linewidth": 2.0},
            )
            if mode in ("l", "r") and len(involved) > 0:
                disp.add_markers(cm[involved], marker_color=marker_color, marker_size=12)
        bbox = slot.get_position(fig)
        fig.text(
            bbox.x0 + bbox.width / 2.0,
            bbox.y1 + 0.012,
            title,
            ha="center",
            va="bottom",
            fontsize=20,
            fontweight="bold",
        )

    _draw_brains(
        gs[0, 0],
        result.top_pairs,
        "Reds",
        f"A) Distal network \u2014 {len(result.top_pairs)} pairs",
        "darkred",
    )
    _draw_brains(
        gs[0, 1],
        result.local_pairs,
        "Greens",
        f"B) Local counterparts \u2014 {len(result.local_pairs)} pairs",
        "darkgreen",
    )

    bot = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :], wspace=0.32)
    bbox_bot = gs[1, :].get_position(fig)
    fig.text(
        bbox_bot.x0 - 0.02,
        bbox_bot.y1 + 0.012,
        "C)",
        ha="left",
        va="bottom",
        fontsize=20,
        fontweight="bold",
    )

    win_label = f"{t0:.1f}\u2013{t1:.1f} s"
    u_coup = "Coupling change (prestim SD of each pair)"
    u_pow = "Power change (prestim SD of each source)"

    panels = [
        (result.ts_distal_subj, "#D32F2F", f"Distal network\nWindow: {win_label}", u_coup),
        (result.ts_local_subj, "#2E7D32", f"Local counterparts\nWindow: {win_label}", u_coup),
        (result.ts_power_subj, "#7B1FA2", f"Source power of its nodes\nWindow: {win_label}", u_pow),
    ]
    for col, (data, color, title, ylabel) in enumerate(panels):
        ax = fig.add_subplot(bot[col])
        _plot_mean_sem(ax, t, data, color=color, lw=2.5, alpha_band=0.25)
        ax.axvline(0.0, color="k", ls="--", lw=1.0, alpha=0.5)
        ax.axvspan(t0, t1, color="gray", alpha=0.20, lw=0)
        ax.axhline(0.0, color="k", lw=0.7, alpha=0.45)
        ax.set_xlim(float(t[0]), float(t[-1]))
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(labelsize=12)
        ax.set_xlabel("Time (s)", fontsize=14)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_title(title, fontsize=16, fontweight="bold")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig


def plot_rank_sweep(
    result: PipelineResult,
    save_path: str | os.PathLike | None = None,
    dpi: int = 150,
) -> plt.Figure:
    """Generate Figure 2: rank-sweep strips and leakage-resistant vs leakage-driven subpopulations.

    Panels:
      - A) Distal pairs across projection ranks
      - B) Local pairs across projection ranks
      - C) Per-pair rank profiles (distal, leakage-resistant local, leakage-driven local)
           plus paired boxplot of per-recording slopes
      - D) Local pairs on glass brains coloured by subpopulation (pink = resistant, blue = driven)
      - E) Subpopulation time courses at the reference projection rank
    """
    t = result.times
    t0, t1 = result.window
    ranks = result.ranks
    n_ranks = len(ranks)
    x = np.arange(n_ranks)
    nd = len(result.top_pairs)
    lp = result.local_pairs
    st = result.subpop_stats
    gd = result.gd_across_ranks
    gl = result.gl_across_ranks
    gvd = result.gvd_window
    gv = result.gv_local_norm

    fig = plt.figure(figsize=(21, 20))
    outer = fig.add_gridspec(
        2, 3, height_ratios=[2.95, 1.0], width_ratios=[1.0, 1.0, 0.88], hspace=0.20, wspace=0.24
    )

    # ── Panels A & B: stacked per-rank time courses ──────────────────────────
    cmap_dist = plt.cm.OrRd(np.linspace(0.42, 1.0, n_ranks))
    cmap_loc = plt.cm.Greens(np.linspace(0.40, 1.0, n_ranks))
    yl = 1.08 * max(float(np.nanmax(np.abs(gd))), float(np.nanmax(np.abs(gl))), 1.0)
    ytick_step = max(1, int(round(yl / 2.0)))

    for col, (dat, cmap_cols, ttl) in enumerate(
        [
            (gd, cmap_dist, "A)  Distal pairs across ranks"),
            (gl, cmap_loc, "B)  Local pairs across ranks"),
        ]
    ):
        inner = GridSpecFromSubplotSpec(n_ranks, 1, subplot_spec=outer[0, col], hspace=0.0)
        for j in range(n_ranks):
            ax = fig.add_subplot(inner[j])
            ax.plot(t, dat[j], color=cmap_cols[j], lw=1.5)
            ax.axvline(0.0, color="k", ls="--", lw=0.8)
            ax.axvspan(t0, t1, color="gray", alpha=0.28, lw=0)
            ax.axhline(0.0, color="k", lw=0.5, alpha=0.5)
            ax.set_ylim(-yl, yl)
            ax.set_yticks([-ytick_step, 0, ytick_step])
            ax.set_yticklabels([str(-ytick_step), "0", str(ytick_step)], fontsize=6.5)
            ax.set_ylabel(f"r{ranks[j]}", fontsize=8, rotation=0, ha="right", va="center", labelpad=14)
            ax.set_xlim(float(t[0]), float(t[-1]))
            if j < n_ranks - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Time (s)   |   y: coupling in prestim SD", fontsize=10)
                ax.tick_params(labelsize=8)
            if j == 0:
                ax.set_title(ttl, fontsize=16, fontweight="bold", pad=10, loc="left")

    # ── Panel C: right column (distal, resistant, driven, paired boxplot) ────
    inner_r = GridSpecFromSubplotSpec(
        4, 1, subplot_spec=outer[0, 2], hspace=0.62, height_ratios=[1.0, 1.0, 1.0, 0.9]
    )

    axd = fig.add_subplot(inner_r[0])
    cols_d = CMAP_DIS_LINES(np.linspace(0.15, 0.95, max(nd, 1)))
    for q in range(nd):
        axd.plot(x, gvd[:, q], color=cols_d[q], lw=1.1, alpha=0.85)
    axd.plot(x, gvd.mean(axis=1), color="k", lw=2.6, zorder=5)
    axd.axhline(0.0, color="k", lw=0.8)
    axd.set_xticks(x)
    axd.set_xticklabels([str(r) for r in ranks], rotation=60, fontsize=8)
    axd.set_xlabel("Rank", fontsize=11)
    axd.set_ylabel("Distal coupling (prestim SD)", fontsize=10)
    axd.set_title(f"C)  Distal pairs, n = {nd}", fontsize=14, fontweight="bold", loc="left")
    axd.grid(alpha=0.25)

    for row_idx, (mask, name, cmap_base) in enumerate(
        [(st.resistant_mask, "Leakage-resistant", CMAP_RES_LINES), (st.driven_mask, "Leakage-driven", CMAP_DRV_LINES)]
    ):
        ax = fig.add_subplot(inner_r[row_idx + 1])
        idx = np.where(mask)[0]
        if len(idx) > 0:
            cols = cmap_base(np.linspace(0.15, 0.95, len(idx)))
            for q, qq in enumerate(idx):
                ax.plot(x, gv[:, qq], color=cols[q], lw=1.1, alpha=0.85)
            ax.plot(x, gv[:, idx].mean(axis=1), color="k", lw=2.6, zorder=5)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([str(r) for r in ranks], rotation=60, fontsize=8)
        ax.set_xlabel("Rank", fontsize=11)
        ax.set_ylabel("Local coupling (normalised)", fontsize=10)
        ax.set_title(
            f"Local pairs, {name.lower()}, n = {len(idx)}",
            fontsize=14,
            fontweight="bold",
            loc="left",
        )
        ax.grid(alpha=0.25)

    axb = fig.add_subplot(inner_r[3])
    n_rec = len(result.recording_names)
    if st.n_resistant > 0 and st.n_driven > 0:
        axb.boxplot(
            [st.m_resistant, st.m_driven],
            tick_labels=["resistant", "driven"],
            widths=0.55,
            showfliers=False,
            medianprops=dict(color="k", lw=2.0),
        )
        for sj in range(n_rec):
            axb.plot(
                [1, 2],
                [st.m_resistant[sj], st.m_driven[sj]],
                color="#9AA0AA",
                lw=0.8,
                alpha=0.75,
                zorder=2,
            )
        for vals, xpos, col in ((st.m_resistant, 1, BURGUNDY), (st.m_driven, 2, BLUE)):
            axb.scatter(
                np.full(n_rec, xpos),
                vals,
                s=44,
                color=col,
                zorder=3,
                edgecolor="w",
                linewidth=0.8,
            )
    axb.axhline(0.0, color="k", lw=0.9, ls="--")
    unit_lbl = "subject" if len(result.recording_names) == len(result.unique_subjects) else "recording"
    axb.set_ylabel(f"mean slope per {unit_lbl}", fontsize=10)
    if np.isfinite(st.p_paired):
        p_txt = f"Paired: p = {st.p_paired:.3f}" if st.p_paired >= 0.001 else f"Paired: p < 0.001"
    else:
        p_txt = "Paired: N/A"
    axb.set_title(p_txt, fontsize=14, fontweight="bold", loc="left")
    axb.grid(alpha=0.25)

    # ── Panels D & E: bottom row (local subpopulation brains + time courses) ─
    dg = GridSpecFromSubplotSpec(
        1, 6, subplot_spec=outer[1, :], wspace=0.04, width_ratios=[1, 1, 1, 1, 0.18, 1.25]
    )
    if len(lp) > 0:
        P_nodes = np.unique(result.IND[lp])
        node_to_local = {int(n): i for i, n in enumerate(P_nodes)}
        M = np.zeros((len(P_nodes), len(P_nodes)), dtype=np.float64)
        for q, pp in enumerate(lp):
            i = node_to_local[int(result.IND[pp, 0])]
            j = node_to_local[int(result.IND[pp, 1])]
            M[i, j] = M[j, i] = 1.0 if st.resistant_mask[q] else -1.0
        coords_sub = result.coords_mni[P_nodes]
    else:
        M = np.zeros((1, 1), dtype=np.float64)
        coords_sub = result.coords_mni[:1]

    for i, mode in enumerate(["z", "y", "l", "r"]):
        ax = fig.add_subplot(dg[i])
        ax.set_axis_off()
        plotting.plot_connectome(
            M,
            coords_sub,
            axes=ax,
            display_mode=mode,
            node_size=11 if len(lp) > 0 else 0,
            edge_cmap=CMAP_SUBPOP,
            edge_vmin=-1.0,
            edge_vmax=1.0,
            colorbar=False,
            annotate=False,
            node_color="k",
            edge_kwargs={"linewidth": 2.4},
        )

    bbox_d = outer[1, :].get_position(fig)
    fig.text(
        bbox_d.x0,
        bbox_d.y1 + 0.012,
        f"D)  Local pairs: pink = resistant ({st.n_resistant}), blue = driven ({st.n_driven})",
        ha="left",
        fontsize=16,
        fontweight="bold",
    )

    axt = fig.add_subplot(dg[5])
    if st.n_resistant > 0:
        _plot_mean_sem(
            axt, t, result.ts_local_resistant_subj, color=BURGUNDY, label="leakage-resistant", lw=2.4, alpha_band=0.22
        )
    if st.n_driven > 0:
        _plot_mean_sem(
            axt, t, result.ts_local_driven_subj, color=BLUE, label="leakage-driven", lw=2.4, alpha_band=0.22
        )
    axt.axvspan(
        result.config.baseline_window[0],
        result.config.baseline_window[1],
        color="#9AA0AA",
        alpha=0.16,
        lw=0,
    )
    axt.axvspan(t0, t1, color="gray", alpha=0.28, lw=0)
    axt.axhline(0.0, color="k", lw=0.9)
    axt.axvline(0.0, color="k", lw=0.9, ls=":")
    axt.set_xlim(float(t[0]), float(t[-1]))
    axt.tick_params(labelsize=12)
    if st.n_resistant > 0 or st.n_driven > 0:
        axt.legend(fontsize=11, frameon=False)
    axt.set_xlabel("Time (s)", fontsize=13)
    axt.set_ylabel("Local coupling (prestim SD)", fontsize=12)
    axt.set_title("E)  Subpopulation time courses", fontsize=14, fontweight="bold", loc="left", pad=10)
    for spine in ("top", "right"):
        axt.spines[spine].set_visible(False)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")

    return fig
