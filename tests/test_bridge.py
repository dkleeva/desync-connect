"""Sanity tests verifying exact numerical agreement with dkleeva/CD-PSIICOS."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from desync_connect.cd_psiicos_bridge import (
    load_cd_psiicos,
    power_map_mne_both,
    power_map_mne_timeseries,
    scan_fast,
    scan_selected_pairs,
)


def test_scan_selected_pairs_matches_cd_psiicos():
    rng = np.random.default_rng(123)
    n_ch, n_src, n_times = 16, 20, 4
    G2d = rng.standard_normal((n_ch, 2 * n_src))
    # Build random Hermitian-like complex cross-spectra
    A = rng.standard_normal((n_ch, 30, n_times)) + 1j * rng.standard_normal((n_ch, 30, n_times))
    CT = np.empty((n_ch * n_ch, n_times), dtype=np.complex128)
    for t in range(n_times):
        cs = (A[:, :, t] @ A[:, :, t].conj().T) / 30.0
        CT[:, t] = cs.ravel()

    _, IND = scan_fast(G2d, CT[:, 0], part="real")
    sel = np.array([0, 5, 17, 42, len(IND) - 1])

    for part in ("real", "imag", "full"):
        ref = np.column_stack([np.real(scan_fast(G2d, CT[:, t], part=part)[0]).ravel()[sel] for t in range(n_times)])
        fast = scan_selected_pairs(G2d, CT, IND[sel], part=part)
        rel_err = np.max(np.abs(ref - fast)) / (np.max(np.abs(ref)) + 1e-30)
        assert rel_err < 1e-11, f"Mismatch for part={part}: rel_err={rel_err}"


def test_power_map_matches_cd_psiicos():
    rng = np.random.default_rng(456)
    n_ch, n_src, n_times = 14, 18, 3
    G2d = rng.standard_normal((n_ch, 2 * n_src))
    A = rng.standard_normal((n_ch, 25, n_times))
    CT = np.empty((n_ch * n_ch, n_times), dtype=np.complex128)
    for t in range(n_times):
        CT[:, t] = ((A[:, :, t] @ A[:, :, t].T) / 25.0).ravel()

    mods = load_cd_psiicos()
    pm_ts = power_map_mne_timeseries(G2d, CT, lambd=10.0)
    for t in range(n_times):
        ct_sq = np.real(CT[:, t]).reshape(n_ch, n_ch)
        orig = mods["inv"].power_map_mne(G2d, ct_sq, lambd=10.0)
        orig_norm = orig[0] if isinstance(orig, tuple) else orig
        norm_b, raw_b = power_map_mne_both(G2d, ct_sq, lambd=10.0)
        assert np.allclose(norm_b, orig_norm, rtol=1e-10, atol=1e-12)
        assert np.allclose(raw_b, pm_ts[:, t], rtol=1e-10, atol=1e-12)
        assert np.allclose(pm_ts[:, t] / pm_ts[:, t].max(), orig_norm, rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    test_scan_selected_pairs_matches_cd_psiicos()
    test_power_map_matches_cd_psiicos()
    print("All CD-PSIICOS equivalence tests PASSED.")
