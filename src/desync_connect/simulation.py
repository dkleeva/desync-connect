"""Realistic multi-subject MEG simulation for demonstrating the CD-PSIICOS pipeline.

Simulates induced sensor-space MEG epochs on the ``fsaverage`` ``ico2`` cortex (324 sources,
204 planar gradiometers) exhibiting the core phenomenon of Kleeva & Ossadtchi (2026):
  1. Strong bilateral sensorimotor alpha/mu event-related desynchronisation (ERD) across
     0.1–2.4 s (local source power and local coupling drop smoothly below baseline).
  2. A transient, induced interhemispheric distal phase-coupling burst in 0.3–0.5 s between
     the two desynchronised sensorimotor patches — implemented by redirecting a fraction of
     each node's ongoing amplitude into a cross-hemispheric near-zero-lag oscillator so total
     node power continues dropping smoothly without any power rebound.
  3. Two local subpopulations inside the patches: most local pairs are leakage-driven
     (tracking the local power drop), while a small subset carries genuine local phase coupling
     that resists high-rank CD-PSIICOS leakage suppression.
"""

from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np

from .forward_utils import (
    build_fsaverage_forward,
    extract_source_coords,
    make_synthetic_meg_info,
)


@dataclass
class SimulationOutput:
    """Simulated multi-subject MEG dataset ready for :func:`run_pipeline`."""

    epochs_list: list[mne.EpochsArray]
    fwd: mne.Forward
    subjects_dir: str
    subject_ids: list[str]
    recording_names: list[str]
    lh_patch_idx: np.ndarray
    rh_patch_idx: np.ndarray
    true_resistant_local_pairs: list[tuple[int, int]]


def _select_patch(
    coords_mni: np.ndarray, center_mm: tuple[float, float, float], n_nodes: int
) -> np.ndarray:
    d = np.linalg.norm(coords_mni - np.asarray(center_mm)[None, :], axis=1)
    return np.argsort(d)[:n_nodes]


def _narrowband_noise_fft(
    rng: np.random.Generator,
    shape: tuple[int, ...],
    sfreq: float,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    """Fast zero-phase Gaussian band-pass noise along the last axis via rFFT."""
    n_t = shape[-1]
    x = rng.standard_normal(shape)
    xf = np.fft.rfft(x, axis=-1)
    freqs = np.fft.rfftfreq(n_t, d=1.0 / sfreq)
    # Smooth cosine-tapered band-pass mask
    trans = 1.0
    mask = np.zeros_like(freqs)
    inside = (freqs >= fmin) & (freqs <= fmax)
    mask[inside] = 1.0
    lo = (freqs >= fmin - trans) & (freqs < fmin)
    hi = (freqs > fmax) & (freqs <= fmax + trans)
    mask[lo] = 0.5 * (1.0 - np.cos(np.pi * (freqs[lo] - (fmin - trans)) / trans))
    mask[hi] = 0.5 * (1.0 + np.cos(np.pi * (freqs[hi] - fmax) / trans))
    y = np.fft.irfft(xf * mask, n=n_t, axis=-1)
    # Unit variance normalisation
    sd = np.std(y, axis=-1, keepdims=True)
    return y / np.where(sd > 0, sd, 1.0)


def simulate_desync_meg_dataset(
    n_subjects: int = 10,
    n_sessions: int = 1,
    n_trials: int = 75,
    sfreq: float = 100.0,
    tmin: float = -1.0,
    tmax: float = 4.0,
    f0: float = 10.5,
    n_nodes_per_patch: int = 8,
    seed: int = 42,
    verbose: bool = True,
) -> SimulationOutput:
    """Generate realistic multi-subject sensor-space MEG ``mne.Epochs`` with ERD + distal burst.

    Parameters
    ----------
    n_subjects : int, default 10
        Number of simulated participants.
    n_sessions : int, default 1
        Number of sessions per participant (default 1, i.e., one recording per subject).
    n_trials : int, default 75
        Number of trials per recording.
    sfreq : float, default 100.0
        Sampling frequency in Hz.
    tmin, tmax : float, default -1.0, 4.0
        Epoch start and end time in seconds.
    f0 : float, default 10.5
        Carrier frequency (Hz) inside the 8–13 Hz alpha band.
    n_nodes_per_patch : int, default 8
        Number of cortical sources in each bilateral sensorimotor patch.
    seed : int, default 42
        Random seed for reproducibility.
    verbose : bool, default True
        Print simulation progress.

    Returns
    -------
    SimulationOutput
        Contains ``epochs_list``, ``fwd``, ``subject_ids``, ``recording_names``, and ground truth.
    """
    rng = np.random.default_rng(seed)
    if verbose:
        print("Setting up fsaverage (ico2) MEG forward model for simulation...")

    info = make_synthetic_meg_info(sfreq=sfreq)
    fwd, subjects_dir = build_fsaverage_forward(info, spacing="ico2", meg=True, eeg=False)
    _, coords_mni = extract_source_coords(fwd, subject="fsaverage", subjects_dir=subjects_dir)

    fwd_fixed = mne.convert_forward_solution(
        fwd, surf_ori=True, force_fixed=True, copy=True, verbose=False
    )
    G_sim = np.asarray(fwd_fixed["sol"]["data"], dtype=np.float64)
    col_norms = np.linalg.norm(G_sim, axis=0, keepdims=True)
    col_norms = np.where(col_norms > 0, col_norms, 1.0)
    G_unit = G_sim / col_norms
    n_ch, n_src = G_unit.shape

    # Bilateral sensorimotor patches (left & right central sulcus)
    lh_patch = _select_patch(coords_mni, (-40.0, -18.0, 52.0), n_nodes_per_patch)
    rh_patch = _select_patch(coords_mni, (40.0, -18.0, 52.0), n_nodes_per_patch)

    # Align dipole polarities within each patch so opposing sulcal banks do not cancel
    # the coherent patch field at the MEG sensors.
    for patch in (lh_patch, rh_patch):
        ref_col = G_unit[:, patch[0]].copy()
        for node in patch[1:]:
            if float(np.dot(G_unit[:, node], ref_col)) < 0.0:
                G_unit[:, node] *= -1.0

    # Designate 2 local pairs per hemisphere (4 total) as genuine locally phase-coupled
    # (leakage-resistant subpopulation) with 15–29 mm separation.
    resistant_pairs: list[tuple[int, int]] = []
    resistant_node_pairs: dict[int, list[int]] = {}
    for hemi_patch in (lh_patch, rh_patch):
        cand_pairs = []
        for a in range(len(hemi_patch)):
            for b in range(a + 1, len(hemi_patch)):
                s1, s2 = int(hemi_patch[a]), int(hemi_patch[b])
                dist_mm = float(np.linalg.norm(coords_mni[s1] - coords_mni[s2]))
                if 15.0 <= dist_mm <= 29.0:
                    cand_pairs.append((dist_mm, s1, s2))
        cand_pairs.sort(reverse=True)
        for _, s1, s2 in cand_pairs[:2]:
            resistant_pairs.append((s1, s2))
            resistant_node_pairs.setdefault(s1, []).append(len(resistant_pairs) - 1)
            resistant_node_pairs.setdefault(s2, []).append(len(resistant_pairs) - 1)

    n_times = int(round((tmax - tmin) * sfreq)) + 1
    times = tmin + np.arange(n_times) / sfreq

    # Smooth ERD envelope matching real MEG motor desynchronisation:
    # baseline ~1.0, descending smoothly through 0.3–0.5 s (~0.75), trough ~0.40 at 0.8–1.5 s,
    # gradual recovery back toward baseline by ~3.0 s.
    erd_drop = (
        0.60
        * (1.0 / (1.0 + np.exp(-(times - 0.38) / 0.14)))
        * (1.0 / (1.0 + np.exp((times - 2.15) / 0.35)))
    )

    # Variance-preserving coupling fractions peaking in 0.3–0.5 s:
    # At baseline, local coherence is high (~0.85) while distal coherence is 0.
    # During 0.3–0.5 s, w_dist = 0.42 produces a strong distal peak above zero baseline
    # while total local coherence (e_erd^2 * w_dist^2 ~ 0.10) remains far below baseline (~0.85),
    # so local coupling and node power both stay smoothly negative during ERD.
    w_dist = 0.50 * np.exp(-0.5 * ((times - 0.40) / 0.085) ** 2)
    w_loc_res = 0.32 * np.exp(-0.5 * ((times - 0.40) / 0.10) ** 2)

    epochs_list: list[mne.EpochsArray] = []
    subject_ids: list[str] = []
    recording_names: list[str] = []

    amp_scale = 1e-11  # realistic MEG gradiometer magnitude (T/m)

    for s_idx in range(n_subjects):
        sid = f"Sub_{s_idx + 1}"
        subj_erd_scale = float(rng.uniform(0.90, 1.10))
        subj_dist_scale = float(rng.uniform(0.85, 1.15))
        subj_f0 = f0 + float(rng.uniform(-0.5, 0.5))
        subj_scale = float(rng.uniform(0.75, 1.35))

        for ses_idx in range(n_sessions):
            rec_name = sid if n_sessions == 1 else f"{sid}_ses_{ses_idx + 1}"
            e_erd_s = np.clip(1.0 - subj_erd_scale * erd_drop, 0.25, 1.05)

            # Incoherent whole-cortex alpha background
            src_data = 0.16 * _narrowband_noise_fft(
                rng, (n_trials, n_src, n_times), sfreq=sfreq, fmin=7.5, fmax=13.5
            )

            # Random per-trial carrier phase -> purely induced (zero evoked average)
            f_trial = subj_f0 + rng.normal(0.0, 0.35, size=(n_trials, 1))
            base_phase = 2.0 * np.pi * f_trial * times[None, :]

            # Two independent interhemispheric sub-channels (half of each patch per channel,
            # near-zero lag pi/8):
            #   - Produces 2 * (4 x 4) = 32 strong bilateral distal pairs in 0.3–0.5 s.
            #   - Local pairs within the same sub-channel retain genuine phase coupling
            #     (leakage-resistant, rising across ranks), whereas cross-sub-channel local
            #     pairs have no shared burst and are purely leakage-driven (falling across ranks).
            phi_d0 = rng.uniform(0.0, 2.0 * np.pi, size=(n_trials, 1))
            phi_d1 = rng.uniform(0.0, 2.0 * np.pi, size=(n_trials, 1))
            osc_dist_lh = (
                np.sqrt(2.0) * np.cos(base_phase + phi_d0),
                np.sqrt(2.0) * np.cos(base_phase + phi_d1),
            )
            osc_dist_rh = (
                np.sqrt(2.0) * np.cos(base_phase + phi_d0 + np.pi / 8.0),
                np.sqrt(2.0) * np.cos(base_phase + phi_d1 + np.pi / 8.0),
            )

            # Dedicated local-resistant pair oscillators (independent phase per pair)
            pair_oscs = []
            for _ in resistant_pairs:
                phi_p = rng.uniform(0.0, 2.0 * np.pi, size=(n_trials, 1))
                pair_oscs.append(
                    (
                        np.sqrt(2.0) * np.cos(base_phase + phi_p),
                        np.sqrt(2.0) * np.cos(base_phase + phi_p + np.pi / 10.0),
                    )
                )

            # Build variance-preserving node signals inside each bilateral patch:
            # total variance at every time t strictly follows e_erd_s(t)^2!
            w_d_t = np.clip(subj_dist_scale * w_dist, 0.0, 0.72)
            half = len(lh_patch) // 2
            for patch, osc_dist_pair in ((lh_patch, osc_dist_lh), (rh_patch, osc_dist_rh)):
                phi_hemi = rng.uniform(0.0, 2.0 * np.pi, size=(n_trials, 1))
                for m_idx, node in enumerate(patch):
                    osc_dist = osc_dist_pair[0] if m_idx < half else osc_dist_pair[1]
                    v_off = rng.uniform(-0.22, 0.22)
                    # Local patch-coherent oscillator + independent vertex noise (unit variance)
                    osc_loc = np.sqrt(2.0) * np.cos(base_phase + phi_hemi + v_off)
                    incoh = _narrowband_noise_fft(
                        rng, (n_trials, n_times), sfreq=sfreq, fmin=7.5, fmax=13.5
                    )
                    # During ERD, local patch coherence drops (phase dispersion) while
                    # independent vertex activity takes over — still scaled by e_erd_s(t).
                    c_coh = np.clip(0.92 * e_erd_s, 0.20, 0.92)
                    base_unit = c_coh[None, :] * osc_loc + np.sqrt(1.0 - c_coh ** 2)[None, :] * incoh

                    # Mix in interhemispheric oscillator WITHOUT increasing node variance
                    sig_unit = (
                        np.sqrt(1.0 - w_d_t ** 2)[None, :] * base_unit
                        + w_d_t[None, :] * osc_dist
                    )

                    # If node participates in a leakage-resistant local pair, redirect a small
                    # fraction of its variance into that pair's shared local oscillator
                    if int(node) in resistant_node_pairs:
                        p_ids = resistant_node_pairs[int(node)]
                        loc_mix = np.zeros_like(sig_unit)
                        for pid in p_ids:
                            s1, s2 = resistant_pairs[pid]
                            loc_mix += pair_oscs[pid][0] if int(node) == s1 else pair_oscs[pid][1]
                        loc_mix /= np.sqrt(len(p_ids))
                        sig_unit = (
                            np.sqrt(1.0 - w_loc_res ** 2)[None, :] * sig_unit
                            + w_loc_res[None, :] * loc_mix
                        )

                    # Scale by smooth ERD amplitude envelope (power drops smoothly through 0.3-0.5 s)
                    src_data[:, node, :] += 1.65 * e_erd_s[None, :] * sig_unit

            # Project to 204 planar gradiometers + realistic sensor noise
            sensor_data = np.einsum("cs,est->ect", G_unit, src_data)
            sensor_noise = 0.25 * rng.standard_normal((n_trials, n_ch, n_times))
            sensor_data = (sensor_data + sensor_noise) * (amp_scale * subj_scale)

            ep = mne.EpochsArray(
                sensor_data,
                info=info.copy(),
                tmin=tmin,
                verbose=False,
            )
            epochs_list.append(ep)
            subject_ids.append(sid)
            recording_names.append(rec_name)

        if verbose:
            ses_lbl = f"{n_sessions} sessions x " if n_sessions > 1 else ""
            print(f"  Simulated {sid} ({ses_lbl}{n_trials} trials).")

    return SimulationOutput(
        epochs_list=epochs_list,
        fwd=fwd,
        subjects_dir=subjects_dir,
        subject_ids=subject_ids,
        recording_names=recording_names,
        lh_patch_idx=lh_patch,
        rh_patch_idx=rh_patch,
        true_resistant_local_pairs=resistant_pairs,
    )
