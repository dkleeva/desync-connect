"""ICA-free CD-PSIICOS time-resolved connectivity and rank-sweep analysis pipeline.

Core forward reduction, cross-spectrum, CD-PSIICOS projection, MNE power mapping, and
scanning are imported directly from the ``dkleeva/CD-PSIICOS`` repository via
:mod:`desync_connect.cd_psiicos_bridge`.
"""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mne
import numpy as np

from .cd_psiicos_bridge import (
    apply_psiicos_projection,
    compute_sensor_cs_safe,
    load_cd_psiicos,
    make_psiicos_projector,
    power_map_mne_both,
    power_map_mne_timeseries,
    prepare_fwd_2d,
    scan_fast,
    scan_selected_pairs,
)
from .forward_utils import (
    build_fsaverage_forward,
    extract_source_coords,
    preprocess_epochs,
    reduce_sensor_space,
)

DEFAULT_RANKS: tuple[int, ...] = (1, 5, 10, 20, 50, 100, 200, 300, 400, 500, 600, 750, 1000)


@dataclass
class PipelineConfig:
    """Configuration for the CD-PSIICOS connectivity and rank-sweep pipeline."""

    fmin: float = 8.0
    fmax: float = 13.0
    analysis_window: tuple[float, float] | None = (0.3, 0.5)
    baseline_window: tuple[float, float] = (-0.5, 0.0)
    crop_window: tuple[float, float] = (-0.5, 3.5)
    resample_sfreq: float | None = 100.0
    time_step: int = 5
    subtract_evoked: bool = True
    picks: str | list[str] | None = None

    # Forward & virtual-sensor compression (via CD-PSIICOS::spm_svd)
    energy_threshold: float = 1e-3
    n_virtual_sensors: int | None = None
    max_virtual_sensors: int | None = 65
    mne_lambda: float = 10.0

    # CD-PSIICOS & ICA-free network selection
    ref_rank: int = 300
    ranks: Sequence[int] = DEFAULT_RANKS
    top_n_distal: int = 30
    distal_min_m: float = 0.07
    local_max_m: float = 0.03
    local_mode: str = "both"          # "both" (paper Fig. 11/12) or "any"
    selection_score_units: str = "sd" # "sd" (prestim SD) or "raw" (delta c)
    part: str = "real"

    # Statistics
    max_exact_subjects: int = 12
    n_mc_permutations: int = 10000
    n_bootstrap: int = 5000
    random_seed: int = 0


@dataclass
class RecordingData:
    """Per-recording intermediate arrays computed once from MNE Epochs."""

    name: str
    subject_id: str
    CT: np.ndarray          # (n_vs**2, n_times) complex128
    pm_t: np.ndarray        # (n_src, n_times) float64
    Uw_prestim: np.ndarray  # (n_vs**2, max_rank) float64
    c_ref: np.ndarray       # (n_pairs, n_times) float64 at ref_rank


@dataclass
class SubpopulationStats:
    """Statistics for the rank-sweep leakage-resistant vs leakage-driven split."""

    n_local: int
    n_resistant: int
    n_driven: int
    resistant_mask: np.ndarray    # (n_local,) bool
    driven_mask: np.ndarray       # (n_local,) bool
    group_slopes: np.ndarray      # (n_local,) float
    per_rec_slopes: np.ndarray    # (n_rec, n_local) float
    m_resistant: np.ndarray       # (n_rec,) float
    m_driven: np.ndarray          # (n_rec,) float
    p_paired: float
    p_floor: float
    p_method: str
    rank_biserial: float
    hodges_lehmann: float
    hl_ci_95: tuple[float, float]
    loso_p_paired: float | None = None
    loso_rank_biserial: float | None = None
    loso_hodges_lehmann: float | None = None
    loso_split_range: tuple[int, int] | None = None

    def to_summary_dict(self) -> dict:
        def _opt(val):
            return None if (val is None or np.isnan(val)) else float(val)

        return {
            "n_local": int(self.n_local),
            "n_resistant": int(self.n_resistant),
            "n_driven": int(self.n_driven),
            "p_paired": _opt(self.p_paired),
            "p_floor": _opt(self.p_floor),
            "p_method": self.p_method,
            "rank_biserial": _opt(self.rank_biserial),
            "hodges_lehmann": _opt(self.hodges_lehmann),
            "hl_ci_95": [_opt(self.hl_ci_95[0]), _opt(self.hl_ci_95[1])],
            "loso_p_paired": _opt(self.loso_p_paired),
            "loso_rank_biserial": _opt(self.loso_rank_biserial),
            "loso_hodges_lehmann": _opt(self.loso_hodges_lehmann),
            "loso_split_range": list(self.loso_split_range) if self.loso_split_range is not None else None,
        }


@dataclass
class PipelineResult:
    """Complete output of the CD-PSIICOS pipeline, ready for plotting and saving."""

    config: PipelineConfig
    times: np.ndarray
    baseline_mask: np.ndarray
    window: tuple[float, float]
    window_mask: np.ndarray
    recording_names: list[str]
    subject_ids: list[str]
    unique_subjects: list[str]

    IND: np.ndarray
    source_coords: np.ndarray
    coords_mni: np.ndarray
    pair_distances_m: np.ndarray
    n_virtual_sensors: int

    top_pairs: np.ndarray
    local_pairs: np.ndarray
    nodes: np.ndarray

    ts_distal_subj: np.ndarray
    ts_local_subj: np.ndarray
    ts_power_subj: np.ndarray
    ts_distal_rec: np.ndarray
    ts_local_rec: np.ndarray
    ts_power_rec: np.ndarray

    ranks: np.ndarray
    ref_rank_used: int
    D_raw: np.ndarray
    D_norm: np.ndarray
    gd_across_ranks: np.ndarray
    gl_across_ranks: np.ndarray
    gvd_window: np.ndarray
    gv_local_norm: np.ndarray
    subpop_stats: SubpopulationStats

    ts_local_resistant_subj: np.ndarray
    ts_local_driven_subj: np.ndarray

    def save(self, out_dir: str | os.PathLike, prefix: str = "desync") -> dict[str, Path]:
        """Save all computed arrays (.npz) and summary statistics (.json)."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        npz_path = out_path / f"{prefix}_results.npz"
        np.savez_compressed(
            npz_path,
            times=self.times,
            window=np.array(self.window),
            IND=self.IND,
            source_coords=self.source_coords,
            coords_mni=self.coords_mni,
            top_pairs=self.top_pairs,
            local_pairs=self.local_pairs,
            nodes=self.nodes,
            ts_distal_subj=self.ts_distal_subj,
            ts_local_subj=self.ts_local_subj,
            ts_power_subj=self.ts_power_subj,
            ts_distal_rec=self.ts_distal_rec,
            ts_local_rec=self.ts_local_rec,
            ts_power_rec=self.ts_power_rec,
            ranks=self.ranks,
            D_raw=self.D_raw,
            D_norm=self.D_norm,
            gd_across_ranks=self.gd_across_ranks,
            gl_across_ranks=self.gl_across_ranks,
            gvd_window=self.gvd_window,
            gv_local_norm=self.gv_local_norm,
            resistant_mask=self.subpop_stats.resistant_mask,
            m_resistant=self.subpop_stats.m_resistant,
            m_driven=self.subpop_stats.m_driven,
            ts_local_resistant_subj=self.ts_local_resistant_subj,
            ts_local_driven_subj=self.ts_local_driven_subj,
        )

        wm = self.window_mask
        d_win = self.ts_distal_subj[:, wm].mean(axis=1)
        l_win = self.ts_local_subj[:, wm].mean(axis=1)
        p_win = self.ts_power_subj[:, wm].mean(axis=1)

        summary = {
            "band_hz": [float(self.config.fmin), float(self.config.fmax)],
            "window_s": [float(self.window[0]), float(self.window[1])],
            "baseline_s": [float(self.config.baseline_window[0]), float(self.config.baseline_window[1])],
            "n_recordings": len(self.recording_names),
            "n_subjects": len(self.unique_subjects),
            "recording_names": self.recording_names,
            "subject_ids": self.subject_ids,
            "n_sources": int(self.coords_mni.shape[0]),
            "n_virtual_sensors": int(self.n_virtual_sensors),
            "ref_rank": int(self.ref_rank_used),
            "ranks": [int(r) for r in self.ranks],
            "n_distal_pairs": int(len(self.top_pairs)),
            "n_local_pairs": int(len(self.local_pairs)),
            "n_nodes": int(len(self.nodes)),
            "window_means_prestim_sd": {
                "distal_mean": float(d_win.mean()),
                "local_mean": float(l_win.mean()),
                "power_mean": float(p_win.mean()),
                "distal_per_subject": [float(x) for x in d_win],
                "local_per_subject": [float(x) for x in l_win],
                "power_per_subject": [float(x) for x in p_win],
            },
            "subpopulations": self.subpop_stats.to_summary_dict(),
        }

        json_path = out_path / f"{prefix}_summary.json"
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        return {"npz": npz_path, "json": json_path}


# ── Grouping, normalisation, and statistical helpers ─────────────────────────


def _subject_groups(subject_ids: Sequence[str]) -> tuple[list[str], list[np.ndarray]]:
    seen: dict[str, list[int]] = {}
    for idx, sid in enumerate(subject_ids):
        seen.setdefault(sid, []).append(idx)
    unique_subjects = list(seen.keys())
    groups = [np.asarray(seen[sid], dtype=int) for sid in unique_subjects]
    return unique_subjects, groups


def subject_average(arr: np.ndarray, subject_ids: Sequence[str]) -> np.ndarray:
    """Average axis 0 within each unique subject (preserving subject order)."""
    _, groups = _subject_groups(subject_ids)
    return np.stack([arr[g].mean(axis=0) for g in groups], axis=0)


def normalize_prestim_sd(arr: np.ndarray, baseline_mask: np.ndarray) -> np.ndarray:
    """Subtract prestim mean and divide by prestim SD along the last axis."""
    mu = arr[..., baseline_mask].mean(axis=-1, keepdims=True)
    centered = arr - mu
    n_bl = int(baseline_mask.sum())
    ddof = 1 if n_bl > 1 else 0
    sd = centered[..., baseline_mask].std(axis=-1, ddof=ddof, keepdims=True)
    safe_sd = np.where(sd > 0, sd, np.inf)
    return centered / safe_sd


def _paired_signflip_test(
    diff_per_rec: np.ndarray,
    subject_ids: Sequence[str],
    max_exact_subjects: int = 12,
    n_mc: int = 10000,
    seed: int = 0,
) -> tuple[float, float, str]:
    """Two-sided paired sign-flip test where all sessions of a subject flip together."""
    v = np.asarray(diff_per_rec, dtype=np.float64)
    _, groups = _subject_groups(subject_ids)
    n_subj = len(groups)
    if n_subj < 2:
        return np.nan, np.nan, "insufficient_subjects"

    rec_to_subj = np.empty(len(v), dtype=int)
    for s_idx, g in enumerate(groups):
        rec_to_subj[g] = s_idx

    if n_subj <= max_exact_subjects:
        flips_subj = np.array(list(itertools.product([1.0, -1.0], repeat=n_subj)))
        flips_rec = flips_subj[:, rec_to_subj]
        null_abs = np.abs((flips_rec * v[None, :]).mean(axis=1))
        p_val = float((null_abs >= null_abs[0] - 1e-12).mean())
        return p_val, 1.0 / len(flips_subj), f"exact_subject_signflip (n={n_subj})"

    rng = np.random.default_rng(seed)
    obs = abs(float(v.mean()))
    flips_subj = rng.choice([-1.0, 1.0], size=(n_mc, n_subj))
    flips_rec = flips_subj[:, rec_to_subj]
    null_abs = np.abs((flips_rec * v[None, :]).mean(axis=1))
    p_val = float((1 + np.sum(null_abs >= obs - 1e-12)) / (1 + n_mc))
    return p_val, 1.0 / (n_mc + 1), f"mc_subject_signflip (n={n_subj}, B={n_mc})"


def _rank_biserial_and_hl(
    diff: np.ndarray,
    subject_ids: Sequence[str],
    n_bootstrap: int = 5000,
    seed: int = 0,
) -> tuple[float, float, tuple[float, float]]:
    """Matched-pairs rank-biserial correlation, Hodges-Lehmann median, and subject-bootstrap CI."""
    v = np.asarray(diff, dtype=np.float64)
    n = len(v)
    if n == 0 or np.all(v == 0):
        return np.nan, 0.0, (np.nan, np.nan)

    ranks = np.argsort(np.argsort(np.abs(v))) + 1
    rb = float((ranks[v > 0].sum() - ranks[v < 0].sum()) / ranks.sum())

    pair_avgs = [0.5 * (v[i] + v[j]) for i in range(n) for j in range(i, n)]
    hl = float(np.median(pair_avgs))

    _, groups = _subject_groups(subject_ids)
    n_subj = len(groups)
    if n_subj < 2:
        return rb, hl, (np.nan, np.nan)

    rng = np.random.default_rng(seed)
    bs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        chosen = rng.integers(0, n_subj, size=n_subj)
        idx = np.concatenate([groups[c] for c in chosen])
        bs[b] = np.median(v[idx])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return rb, hl, (float(lo), float(hi))


# ── Core pipeline steps ───────────────────────────────────────────────────────


def compute_recording_features(
    epochs: mne.BaseEpochs,
    UP: np.ndarray,
    G2dU: np.ndarray,
    config: PipelineConfig,
    name: str,
    subject_id: str,
) -> tuple[RecordingData, np.ndarray, np.ndarray]:
    """Preprocess one recording, build its prestim CD-PSIICOS projector, and scan at ``ref_rank``."""
    ep = preprocess_epochs(
        epochs,
        fmin=config.fmin,
        fmax=config.fmax,
        resample_sfreq=config.resample_sfreq,
        subtract_evoked=config.subtract_evoked,
        picks=config.picks,
    )
    times_full = ep.times
    CT_full, _, _ = compute_sensor_cs_safe(ep, UP=UP)

    t0_crop, t1_crop = config.crop_window
    crop_mask = (times_full >= t0_crop - 1e-9) & (times_full <= t1_crop + 1e-9)
    if not np.any(crop_mask):
        raise ValueError(
            f"Crop window {config.crop_window} has no overlap with epoch times "
            f"[{times_full[0]:.3f}, {times_full[-1]:.3f}]."
        )
    step = max(int(config.time_step), 1)
    times = times_full[crop_mask][::step]
    CT = CT_full[:, crop_mask][:, ::step]

    bl_mask = (times >= config.baseline_window[0] - 1e-9) & (
        times <= config.baseline_window[1] + 1e-9
    )
    if int(bl_mask.sum()) < 2:
        raise ValueError(
            f"Baseline window {config.baseline_window} contains fewer than 2 samples "
            f"on the cropped time grid [{times[0]:.3f}, {times[-1]:.3f}]."
        )

    n_vs = G2dU.shape[0]
    # Time-resolved unnormalised MNE source power
    pm_t = power_map_mne_timeseries(G2dU, CT, lambd=config.mne_lambda)

    # Prestim-weighted CD-PSIICOS projector via CD-PSIICOS::power_map_mne & make_psiicos_projector
    CT_bl = np.real(CT[:, bl_mask]).mean(axis=1).reshape(n_vs, n_vs)
    pm_bl_norm, _ = power_map_mne_both(G2dU, CT_bl, lambd=config.mne_lambda)
    _, Uw = make_psiicos_projector(G2dU, weights=pm_bl_norm)

    # Reference-rank coupling across all source pairs via CD-PSIICOS::apply_psiicos_projection & scan_fast
    ref_rank = min(int(config.ref_rank), Uw.shape[1])
    CT_proj = apply_psiicos_projection(CT, Uw, ref_rank)

    c_slices = []
    IND = None
    for t_idx in range(CT_proj.shape[1]):
        c_vec, IND = scan_fast(G2dU, CT_proj[:, t_idx], part=config.part)
        c_slices.append(np.real(c_vec).ravel())
    c_ref = np.asarray(c_slices, dtype=np.float64).T
    assert IND is not None

    rec = RecordingData(
        name=name,
        subject_id=subject_id,
        CT=CT,
        pm_t=pm_t,
        Uw_prestim=Uw,
        c_ref=c_ref,
    )
    return rec, times, np.asarray(IND, dtype=np.int64)


def select_distal_network(
    recordings: Sequence[RecordingData],
    times: np.ndarray,
    baseline_mask: np.ndarray,
    distal_mask: np.ndarray,
    subject_ids: Sequence[str],
    config: PipelineConfig,
    custom_top_pairs: Sequence[int] | None = None,
) -> tuple[np.ndarray, tuple[float, float], np.ndarray]:
    """Select the distal network without ICA (window-based top-N or custom pair indices)."""
    C_all = np.stack([r.c_ref for r in recordings], axis=0)
    if config.selection_score_units == "sd":
        S_all = normalize_prestim_sd(C_all, baseline_mask)
    elif config.selection_score_units == "raw":
        S_all = C_all - C_all[..., baseline_mask].mean(axis=-1, keepdims=True)
    else:
        raise ValueError('selection_score_units must be "sd" or "raw".')

    S_subj = subject_average(S_all, subject_ids)
    S_ga = S_subj.mean(axis=0)  # (n_pairs, n_times)

    if config.analysis_window is not None:
        t0, t1 = float(config.analysis_window[0]), float(config.analysis_window[1])
    else:
        post_mask = times > 0
        if not np.any(post_mask):
            raise ValueError("Cannot infer post-stimulus window: no times > 0.")
        dist_post = S_ga[distal_mask][:, post_mask]
        top_k = min(50, dist_post.shape[0])
        peak_curve = np.sort(dist_post, axis=0)[-top_k:].mean(axis=0)
        peak_t = float(times[post_mask][int(np.argmax(peak_curve))])
        t0 = max(float(times[post_mask][0]), round(peak_t - 0.1, 3))
        t1 = min(float(times[-1]), round(peak_t + 0.1, 3))

    wm = (times >= t0 - 1e-9) & (times <= t1 + 1e-9)
    if not np.any(wm):
        raise ValueError(
            f"Analysis window ({t0}, {t1}) has no samples on time axis "
            f"[{times[0]:.3f}, {times[-1]:.3f}]."
        )

    if custom_top_pairs is not None:
        top_pairs = np.asarray(custom_top_pairs, dtype=np.int64)
        return top_pairs, (t0, t1), wm

    win_score = S_ga[:, wm].mean(axis=1)
    cand = np.where(distal_mask)[0]
    if len(cand) == 0:
        raise ValueError(
            f"No distal pairs satisfy distance >= {config.distal_min_m * 1000:.1f} mm."
        )
    n_keep = min(int(config.top_n_distal), len(cand))
    order = np.argsort(-win_score[cand])[:n_keep]
    top_pairs = cand[order]
    return top_pairs, (t0, t1), wm


def find_local_counterparts(
    IND: np.ndarray,
    top_pairs: np.ndarray,
    pair_distances_m: np.ndarray,
    local_max_m: float = 0.03,
    mode: str = "both",
) -> tuple[np.ndarray, np.ndarray]:
    """Find local counterpart pairs (< ``local_max_m``) on the nodes of ``top_pairs``."""
    nodes = np.unique(IND[top_pairs])
    in0 = np.isin(IND[:, 0], nodes)
    in1 = np.isin(IND[:, 1], nodes)
    is_local = pair_distances_m < local_max_m

    if mode == "both":
        lp = np.where(in0 & in1 & is_local)[0]
    elif mode == "any":
        lp = np.where((in0 | in1) & is_local)[0]
    else:
        raise ValueError('local_mode must be "both" or "any".')

    return nodes, lp


def analyze_rank_subpopulations(
    D_norm: np.ndarray,
    ranks: np.ndarray,
    n_distal: int,
    window_mask: np.ndarray,
    subject_ids: Sequence[str],
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, SubpopulationStats]:
    """Separate local counterparts into leakage-resistant vs leakage-driven via rank slopes."""
    n_rec = D_norm.shape[0]
    n_ranks = len(ranks)
    n_local = D_norm.shape[2] - n_distal

    G = subject_average(D_norm, subject_ids)
    gd = G[:, :, :n_distal, :].mean(axis=(0, 2))
    gvd = G[:, :, :n_distal, :][..., window_mask].mean(axis=3).mean(axis=0)

    if n_local == 0:
        empty_t = np.zeros_like(gd)
        empty_m = np.zeros((n_ranks, 0), dtype=np.float64)
        stats = SubpopulationStats(
            n_local=0,
            n_resistant=0,
            n_driven=0,
            resistant_mask=np.zeros(0, dtype=bool),
            driven_mask=np.zeros(0, dtype=bool),
            group_slopes=np.zeros(0, dtype=np.float64),
            per_rec_slopes=np.zeros((n_rec, 0), dtype=np.float64),
            m_resistant=np.full(n_rec, np.nan),
            m_driven=np.full(n_rec, np.nan),
            p_paired=np.nan,
            p_floor=np.nan,
            p_method="no_local_pairs",
            rank_biserial=np.nan,
            hodges_lehmann=np.nan,
            hl_ci_95=(np.nan, np.nan),
        )
        return gd, empty_t, gvd, empty_m, stats

    gl = G[:, :, n_distal:, :].mean(axis=(0, 2))

    V_subj = G[:, :, n_distal:, :][..., window_mask].mean(axis=3)
    V_rec = D_norm[:, :, n_distal:, :][..., window_mask].mean(axis=3)

    nrm = np.abs(V_rec.mean(axis=0)).max(axis=1)
    nrm = np.where(nrm > 0, nrm, 1.0)
    V_subj_norm = V_subj / nrm[None, :, None]
    V_rec_norm = V_rec / nrm[None, :, None]

    gv = V_subj_norm.mean(axis=0)
    x = np.arange(n_ranks, dtype=np.float64)

    group_slopes = np.polyfit(x, gv, 1)[0]
    res_mask = group_slopes > 0
    drv_mask = ~res_mask

    per_rec_slopes = np.stack(
        [np.polyfit(x, V_rec_norm[i], 1)[0] for i in range(n_rec)], axis=0
    )

    n_res = int(res_mask.sum())
    n_drv = int(drv_mask.sum())
    m_res = per_rec_slopes[:, res_mask].mean(axis=1) if n_res > 0 else np.full(n_rec, np.nan)
    m_drv = per_rec_slopes[:, drv_mask].mean(axis=1) if n_drv > 0 else np.full(n_rec, np.nan)

    if n_res > 0 and n_drv > 0:
        dif = m_res - m_drv
        p_val, p_floor, p_method = _paired_signflip_test(
            dif,
            subject_ids,
            max_exact_subjects=config.max_exact_subjects,
            n_mc=config.n_mc_permutations,
            seed=config.random_seed,
        )
        rb, hl, ci = _rank_biserial_and_hl(
            dif,
            subject_ids,
            n_bootstrap=config.n_bootstrap,
            seed=config.random_seed,
        )
    else:
        p_val, p_floor, p_method = np.nan, np.nan, "single_subpopulation"
        rb, hl, ci = np.nan, np.nan, (np.nan, np.nan)

    # Leave-one-subject-out (LOSO) validation when n_subjects >= 3
    unique_subjects, groups = _subject_groups(subject_ids)
    loso_p = None
    loso_rb = None
    loso_hl = None
    loso_range = None
    if len(unique_subjects) >= 3 and n_res > 0 and n_drv > 0:
        loso_res = np.full(n_rec, np.nan)
        loso_drv = np.full(n_rec, np.nan)
        fold_counts = []
        all_idx = np.arange(n_rec)
        for g in groups:
            train_idx = np.setdiff1d(all_idx, g)
            train_gv = V_rec_norm[train_idx].mean(axis=0)
            r_fold = np.polyfit(x, train_gv, 1)[0] > 0
            fold_counts.append(int(r_fold.sum()))
            if r_fold.any() and (~r_fold).any():
                loso_res[g] = per_rec_slopes[g][:, r_fold].mean(axis=1)
                loso_drv[g] = per_rec_slopes[g][:, ~r_fold].mean(axis=1)
        if np.all(np.isfinite(loso_res)) and np.all(np.isfinite(loso_drv)):
            loso_dif = loso_res - loso_drv
            loso_p, _, _ = _paired_signflip_test(
                loso_dif,
                subject_ids,
                max_exact_subjects=config.max_exact_subjects,
                n_mc=config.n_mc_permutations,
                seed=config.random_seed,
            )
            loso_rb, loso_hl, _ = _rank_biserial_and_hl(
                loso_dif,
                subject_ids,
                n_bootstrap=config.n_bootstrap,
                seed=config.random_seed,
            )
            loso_range = (min(fold_counts), max(fold_counts))

    stats = SubpopulationStats(
        n_local=n_local,
        n_resistant=n_res,
        n_driven=n_drv,
        resistant_mask=res_mask,
        driven_mask=drv_mask,
        group_slopes=group_slopes,
        per_rec_slopes=per_rec_slopes,
        m_resistant=m_res,
        m_driven=m_drv,
        p_paired=p_val,
        p_floor=p_floor,
        p_method=p_method,
        rank_biserial=rb,
        hodges_lehmann=hl,
        hl_ci_95=ci,
        loso_p_paired=loso_p,
        loso_rank_biserial=loso_rb,
        loso_hodges_lehmann=loso_hl,
        loso_split_range=loso_range,
    )
    return gd, gl, gvd, gv, stats


def run_pipeline(
    epochs_list: Sequence[mne.BaseEpochs],
    fwd: mne.Forward | None = None,
    subject_ids: Sequence[str] | None = None,
    recording_names: Sequence[str] | None = None,
    config: PipelineConfig | None = None,
    custom_top_pairs: Sequence[int] | None = None,
    source_subject: str | None = "fsaverage",
    subjects_dir: str | os.PathLike | None = None,
    cd_psiicos_dir: str | os.PathLike | None = None,
    verbose: bool = True,
) -> PipelineResult:
    """Run the ICA-free CD-PSIICOS network and rank-sweep pipeline on arbitrary MNE ``Epochs``."""
    if len(epochs_list) == 0:
        raise ValueError("epochs_list must contain at least one mne.Epochs object.")

    # Ensure CD-PSIICOS repository is resolvable right at the start
    load_cd_psiicos(cd_psiicos_dir)

    cfg = config or PipelineConfig()
    n_rec = len(epochs_list)
    rec_names = (
        list(recording_names)
        if recording_names is not None
        else [f"rec_{i + 1:02d}" for i in range(n_rec)]
    )
    subj_ids = (
        list(subject_ids)
        if subject_ids is not None
        else [f"sub_{i + 1:02d}" for i in range(n_rec)]
    )
    if len(rec_names) != n_rec or len(subj_ids) != n_rec:
        raise ValueError("recording_names and subject_ids must match len(epochs_list).")

    # Build template forward if not supplied
    if fwd is None:
        if verbose:
            print("Building template fsaverage (ico2) forward model...")
        ep_tmp = epochs_list[0][:1].copy()
        if cfg.picks is not None:
            ep_tmp.pick(cfg.picks, verbose=False)
        info_ref = ep_tmp.info
        has_meg = len(mne.pick_types(info_ref, meg=True, eeg=False)) > 0
        has_eeg = len(mne.pick_types(info_ref, meg=False, eeg=True)) > 0
        fwd, subjects_dir = build_fsaverage_forward(
            info_ref,
            spacing="ico2",
            meg=has_meg,
            eeg=has_eeg,
            subjects_dir=subjects_dir,
        )
        source_subject = "fsaverage"

    # Align forward channels with epochs
    ep_probe = epochs_list[0][:1].copy()
    if cfg.picks is not None:
        ep_probe.pick(cfg.picks, verbose=False)
    common_ch = [ch for ch in ep_probe.ch_names if ch in fwd.ch_names]
    if len(common_ch) == 0:
        raise ValueError("No overlapping channels between epochs and forward solution.")
    fwd_aligned = mne.pick_channels_forward(fwd, include=common_ch, ordered=True, verbose=False)

    G2d, _ = prepare_fwd_2d(fwd_aligned, normalize=True)
    UP, G2dU = reduce_sensor_space(
        G2d,
        energy_threshold=cfg.energy_threshold,
        n_virtual_sensors=cfg.n_virtual_sensors,
        max_virtual_sensors=cfg.max_virtual_sensors,
    )
    n_vs, n_cols = G2dU.shape
    n_src = n_cols // 2
    source_coords, coords_mni = extract_source_coords(
        fwd_aligned, subject=source_subject, subjects_dir=subjects_dir
    )

    if verbose:
        print(
            f"Forward ready: {len(common_ch)} sensors -> {n_vs} virtual sensors, "
            f"{n_src} sources."
        )

    # Step 1: Per-recording features via CD-PSIICOS
    recordings: list[RecordingData] = []
    times_ref: np.ndarray | None = None
    IND: np.ndarray | None = None
    for idx, ep in enumerate(epochs_list):
        ep_use = ep.copy()
        if cfg.picks is not None:
            ep_use.pick(cfg.picks, verbose=False)
        ep_use.pick(common_ch, verbose=False)
        cfg_no_pick = PipelineConfig(**{**cfg.__dict__, "picks": None})
        rec, times, ind_rec = compute_recording_features(
            ep_use,
            UP=UP,
            G2dU=G2dU,
            config=cfg_no_pick,
            name=rec_names[idx],
            subject_id=subj_ids[idx],
        )
        if times_ref is None:
            times_ref = times
            IND = ind_rec
        elif not np.allclose(times, times_ref, atol=1e-6):
            raise ValueError(f"Recording {rec_names[idx]} has a different time axis.")
        recordings.append(rec)
        if verbose:
            print(f"  [{idx + 1}/{n_rec}] {rec.name} ({rec.subject_id}): computed coupling and power.")

    assert times_ref is not None and IND is not None
    pair_dist = np.linalg.norm(
        source_coords[IND[:, 0]] - source_coords[IND[:, 1]], axis=1
    )
    distal_mask = pair_dist >= cfg.distal_min_m
    bl_mask = (times_ref >= cfg.baseline_window[0] - 1e-9) & (
        times_ref <= cfg.baseline_window[1] + 1e-9
    )

    # Step 2: ICA-free distal network selection + local counterparts
    top_pairs, window, wm = select_distal_network(
        recordings=recordings,
        times=times_ref,
        baseline_mask=bl_mask,
        distal_mask=distal_mask,
        subject_ids=subj_ids,
        config=cfg,
        custom_top_pairs=custom_top_pairs,
    )
    nodes, local_pairs = find_local_counterparts(
        IND=IND,
        top_pairs=top_pairs,
        pair_distances_m=pair_dist,
        local_max_m=cfg.local_max_m,
        mode=cfg.local_mode,
    )
    if verbose:
        print(
            f"Selected network in {window[0]:.2f}–{window[1]:.2f} s: "
            f"{len(top_pairs)} distal pairs, {len(local_pairs)} local counterparts "
            f"on {len(nodes)} nodes."
        )

    # Step 3: Figure 1 time courses (prestim SD of each pair / source)
    C_ref_all = np.stack([r.c_ref for r in recordings], axis=0)
    P_all = np.stack([r.pm_t for r in recordings], axis=0)
    C_ref_norm = normalize_prestim_sd(C_ref_all, bl_mask)
    P_norm = normalize_prestim_sd(P_all, bl_mask)

    ts_distal_rec = C_ref_norm[:, top_pairs, :].mean(axis=1)
    ts_local_rec = (
        C_ref_norm[:, local_pairs, :].mean(axis=1)
        if len(local_pairs) > 0
        else np.zeros_like(ts_distal_rec)
    )
    ts_power_rec = P_norm[:, nodes, :].mean(axis=1)

    ts_distal_subj = subject_average(ts_distal_rec, subj_ids)
    ts_local_subj = subject_average(ts_local_rec, subj_ids)
    ts_power_subj = subject_average(ts_power_rec, subj_ids)

    # Step 4: Fast rank sweep on selected distal + local pairs
    max_rank = min(r.Uw_prestim.shape[1] for r in recordings)
    ref_rank_used = min(int(cfg.ref_rank), max_rank)
    valid_ranks = sorted({min(int(r), max_rank) for r in cfg.ranks if int(r) > 0} | {ref_rank_used})
    ranks_arr = np.asarray(valid_ranks, dtype=int)

    sel_pairs = np.concatenate([top_pairs, local_pairs])
    sel_IND = IND[sel_pairs]
    D_raw = np.empty((n_rec, len(ranks_arr), len(sel_pairs), len(times_ref)), dtype=np.float64)

    if verbose:
        print(f"Running rank sweep across {len(ranks_arr)} ranks on {len(sel_pairs)} pairs...")
    for r_idx, rec in enumerate(recordings):
        for j, rank in enumerate(ranks_arr):
            if rank == ref_rank_used:
                D_raw[r_idx, j] = rec.c_ref[sel_pairs]
            else:
                CT_p = apply_psiicos_projection(rec.CT, rec.Uw_prestim, int(rank))
                D_raw[r_idx, j] = scan_selected_pairs(G2dU, CT_p, sel_IND, part=cfg.part)

    D_norm = normalize_prestim_sd(D_raw, bl_mask)

    # Step 5: Rank-sweep leakage subpopulation analysis (Figure 2)
    gd, gl, gvd, gv, subpop_stats = analyze_rank_subpopulations(
        D_norm=D_norm,
        ranks=ranks_arr,
        n_distal=len(top_pairs),
        window_mask=wm,
        subject_ids=subj_ids,
        config=cfg,
    )

    ref_rank_pos = int(np.where(ranks_arr == ref_rank_used)[0][0])
    loc_ref_norm = D_norm[:, ref_rank_pos, len(top_pairs) :, :]
    if subpop_stats.n_resistant > 0:
        ts_res_subj = subject_average(
            loc_ref_norm[:, subpop_stats.resistant_mask, :].mean(axis=1), subj_ids
        )
    else:
        ts_res_subj = np.full_like(ts_local_subj, np.nan)

    if subpop_stats.n_driven > 0:
        ts_drv_subj = subject_average(
            loc_ref_norm[:, subpop_stats.driven_mask, :].mean(axis=1), subj_ids
        )
    else:
        ts_drv_subj = np.full_like(ts_local_subj, np.nan)

    unique_subjects, _ = _subject_groups(subj_ids)
    if verbose and subpop_stats.n_local > 0:
        print(
            f"Subpopulations: {subpop_stats.n_resistant} leakage-resistant / "
            f"{subpop_stats.n_driven} leakage-driven "
            f"(paired p = {subpop_stats.p_paired:.4f}, floor = {subpop_stats.p_floor:.4f})."
        )

    return PipelineResult(
        config=cfg,
        times=times_ref,
        baseline_mask=bl_mask,
        window=window,
        window_mask=wm,
        recording_names=rec_names,
        subject_ids=subj_ids,
        unique_subjects=unique_subjects,
        IND=IND,
        source_coords=source_coords,
        coords_mni=coords_mni,
        pair_distances_m=pair_dist,
        n_virtual_sensors=n_vs,
        top_pairs=top_pairs,
        local_pairs=local_pairs,
        nodes=nodes,
        ts_distal_subj=ts_distal_subj,
        ts_local_subj=ts_local_subj,
        ts_power_subj=ts_power_subj,
        ts_distal_rec=ts_distal_rec,
        ts_local_rec=ts_local_rec,
        ts_power_rec=ts_power_rec,
        ranks=ranks_arr,
        ref_rank_used=ref_rank_used,
        D_raw=D_raw,
        D_norm=D_norm,
        gd_across_ranks=gd,
        gl_across_ranks=gl,
        gvd_window=gvd,
        gv_local_norm=gv,
        subpop_stats=subpop_stats,
        ts_local_resistant_subj=ts_res_subj,
        ts_local_driven_subj=ts_drv_subj,
    )
