"""Bridge to import core CD-PSIICOS routines from the external dkleeva/CD-PSIICOS repository.

Search order for ``CD-PSIICOS/src``:
  1. Explicit ``cd_psiicos_dir`` argument or ``CD_PSIICOS_DIR`` environment variable
  2. Bundled git submodule ``<repo>/external/CD-PSIICOS/src``
  3. Sibling clone ``<repo>/../CD-PSIICOS/src`` or ``./CD-PSIICOS/src``
"""

from __future__ import annotations

import importlib
import inspect
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_LOADED_MODULES: dict[str, Any] = {}
_RESOLVED_SRC_DIR: Path | None = None


def locate_cd_psiicos_src(cd_psiicos_dir: str | os.PathLike | None = None) -> Path:
    """Locate the ``src/`` directory of the ``dkleeva/CD-PSIICOS`` repository."""
    candidates: list[Path] = []

    env_dir = cd_psiicos_dir or os.environ.get("CD_PSIICOS_DIR")
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        candidates.extend([p / "src", p])

    # Package root: <repo>/src/desync_connect/cd_psiicos_bridge.py -> <repo>
    repo_root = Path(__file__).resolve().parents[2]
    candidates.extend(
        [
            repo_root / "external" / "CD-PSIICOS" / "src",
            repo_root.parent / "CD-PSIICOS" / "src",
            Path.cwd() / "external" / "CD-PSIICOS" / "src",
            Path.cwd() / "CD-PSIICOS" / "src",
        ]
    )

    required = ("fwd.py", "conn.py", "inv.py", "psiicos.py")
    for cand in candidates:
        if cand.is_dir() and all((cand / f).is_file() for f in required):
            return cand

    raise FileNotFoundError(
        "Could not locate the CD-PSIICOS repository (fwd.py, conn.py, inv.py, psiicos.py).\n"
        "Initialize the git submodule:\n"
        "    git submodule update --init --recursive\n"
        "or clone https://github.com/dkleeva/CD-PSIICOS and set:\n"
        "    export CD_PSIICOS_DIR=/path/to/CD-PSIICOS"
    )


def load_cd_psiicos(cd_psiicos_dir: str | os.PathLike | None = None) -> dict[str, Any]:
    """Import ``fwd``, ``conn``, ``inv``, and ``psiicos`` directly from ``CD-PSIICOS/src``."""
    global _RESOLVED_SRC_DIR
    src_dir = locate_cd_psiicos_src(cd_psiicos_dir)

    if _LOADED_MODULES and _RESOLVED_SRC_DIR == src_dir:
        return _LOADED_MODULES

    src_str = str(src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    _LOADED_MODULES.clear()
    for mod_name in ("fwd", "conn", "inv", "psiicos"):
        _LOADED_MODULES[mod_name] = importlib.import_module(mod_name)
    _RESOLVED_SRC_DIR = src_dir
    return _LOADED_MODULES


def prepare_fwd_2d(fwd, normalize: bool = True):
    """Delegate to ``CD-PSIICOS/src/fwd.py::prepare_fwd_2d``."""
    mods = load_cd_psiicos()
    return mods["fwd"].prepare_fwd_2d(fwd, normalize=normalize)


def spm_svd(X: np.ndarray, U: float = 1e-6):
    """Delegate to ``CD-PSIICOS/src/fwd.py::spm_svd``."""
    import warnings
    from scipy.sparse import SparseEfficiencyWarning

    mods = load_cd_psiicos()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SparseEfficiencyWarning)
        return mods["fwd"].spm_svd(X, U=U)


def make_psiicos_projector(
    G2d: np.ndarray,
    weights: np.ndarray | None = None,
    rank: int | None = None,
):
    """Delegate to ``CD-PSIICOS/src/psiicos.py::make_psiicos_projector``."""
    mods = load_cd_psiicos()
    return mods["psiicos"].make_psiicos_projector(G2d, weights=weights, rank=rank)


def apply_psiicos_projection(CT: np.ndarray, U: np.ndarray, rank: int) -> np.ndarray:
    """Delegate to ``CD-PSIICOS/src/psiicos.py::apply_psiicos_projection`` (clamping rank)."""
    mods = load_cd_psiicos()
    r = min(int(rank), U.shape[1])
    if r <= 0:
        return CT.copy()
    return mods["psiicos"].apply_psiicos_projection(CT, U, r)


def scan_fast(G2d: np.ndarray, Cp: np.ndarray, part: str = "real"):
    """Delegate to ``CD-PSIICOS/src/inv.py::scan_fast``."""
    mods = load_cd_psiicos()
    return mods["inv"].scan_fast(G2d, Cp, part=part)


def compute_sensor_cs_safe(epochs, UP: np.ndarray | None = None):
    """Call ``CD-PSIICOS/src/conn.py::compute_sensor_cs`` compatibly with both API versions.

    Passes ``return_epochs=False`` if supported; otherwise drops the per-epoch array immediately
    so memory is not retained across recordings.
    """
    mods = load_cd_psiicos()
    fn = mods["conn"].compute_sensor_cs
    sig = inspect.signature(fn)
    if "return_epochs" in sig.parameters:
        CT, _, X, phase = fn(epochs, UP=UP, return_epochs=False)
    else:
        CT, cs_ep, X, phase = fn(epochs, UP=UP)
        del cs_ep
    return CT, X, phase


def power_map_mne_both(
    G2d: np.ndarray,
    CT_avg: np.ndarray,
    lambd: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(power_norm, power_raw)`` using ``CD-PSIICOS/src/inv.py::power_map_mne``.

    The published ``dkleeva/CD-PSIICOS`` ``power_map_mne`` returns only the max-normalised
    power map (for weighting the CD-PSIICOS projector). For time-resolved node power curves
    (Figure 1C), we also need unnormalised source power across time; if ``power_map_mne``
    returns a single array, we compute the identical unnormalised MNE power here.
    """
    mods = load_cd_psiicos()
    res = mods["inv"].power_map_mne(G2d, CT_avg, lambd=lambd)
    if isinstance(res, tuple) and len(res) == 2:
        return np.asarray(res[0], dtype=np.float64), np.asarray(res[1], dtype=np.float64)

    power_norm = np.asarray(res, dtype=np.float64)
    # Recover exact scale using the same L2-regularised MNE formula as CD-PSIICOS/src/inv.py
    n_ch = G2d.shape[0]
    n_src = G2d.shape[1] // 2
    GGT = G2d @ G2d.T
    lam2 = lambd * np.trace(GGT) / n_ch
    W = G2d.T @ np.linalg.inv(GGT + lam2 * np.eye(n_ch))
    ct_real = np.real(CT_avg)
    pm_raw = np.empty(n_src, dtype=np.float64)
    for s in range(n_src):
        ai = W[2 * s : 2 * s + 2, :]
        cs = ai @ ct_real @ ai.T
        pm_raw[s] = float(np.linalg.svd(cs, compute_uv=False)[0])
    return power_norm, pm_raw


def power_map_mne_timeseries(
    G2d: np.ndarray,
    CT: np.ndarray,
    lambd: float = 10.0,
) -> np.ndarray:
    """Fast time-resolved unnormalised MNE source power matching ``CD-PSIICOS/src/inv.py::power_map_mne``."""
    n_ch = G2d.shape[0]
    n_src = G2d.shape[1] // 2
    n_times = CT.shape[1]
    GGT = G2d @ G2d.T
    lam2 = lambd * np.trace(GGT) / n_ch
    W = G2d.T @ np.linalg.inv(GGT + lam2 * np.eye(n_ch))

    pm_t = np.empty((n_src, n_times), dtype=np.float64)
    for t_idx in range(n_times):
        ct_sq = np.real(CT[:, t_idx]).reshape(n_ch, n_ch)
        W_ct = W @ ct_sq
        for s in range(n_src):
            ai = W[2 * s : 2 * s + 2, :]
            cs = W_ct[2 * s : 2 * s + 2, :] @ ai.T
            pm_t[s, t_idx] = float(np.linalg.svd(cs, compute_uv=False)[0])
    return pm_t


def scan_selected_pairs(
    G2d: np.ndarray,
    CT_proj: np.ndarray,
    pair_indices: np.ndarray,
    part: str = "real",
) -> np.ndarray:
    """Evaluate exact CD-PSIICOS ``scan_fast`` values on a subset of source pairs across time.

    Mathematically identical to calling ``CD-PSIICOS/src/inv.py::scan_fast`` and indexing
    ``[sel]``, while avoiding scanning all ~50,000 unselected pairs during multi-rank sweeps.
    """
    n_ch = G2d.shape[0]
    n_times = CT_proj.shape[1]
    j_idx = pair_indices[:, 0]
    i_idx = pair_indices[:, 1]
    out = np.empty((len(pair_indices), n_times), dtype=np.float64)

    for t_idx in range(n_times):
        cp_sq = CT_proj[:, t_idx].reshape(n_ch, n_ch)
        if part == "real":
            cp_part = np.real(cp_sq)
        elif part == "imag":
            cp_part = np.imag(cp_sq)
        else:
            cp_part = cp_sq

        M = (G2d.T @ cp_part) @ G2d
        b00 = M[2 * i_idx, 2 * j_idx]
        b01 = M[2 * i_idx, 2 * j_idx + 1]
        b10 = M[2 * i_idx + 1, 2 * j_idx]
        b11 = M[2 * i_idx + 1, 2 * j_idx + 1]

        if np.iscomplexobj(M):
            r11 = np.real(b00 * np.conj(b00) + b01 * np.conj(b01))
            r22 = np.real(b10 * np.conj(b10) + b11 * np.conj(b11))
            r12 = b00 * np.conj(b10) + b01 * np.conj(b11)
            det = r11 * r22 - np.real(r12 * np.conj(r12))
        else:
            r11 = b00 * b00 + b01 * b01
            r22 = b10 * b10 + b11 * b11
            r12 = b00 * b10 + b01 * b11
            det = r11 * r22 - r12 * r12

        tr = r11 + r22
        disc = np.maximum(0.25 * tr * tr - det, 0.0)
        out[:, t_idx] = 0.5 * tr + np.sqrt(disc)

    return out
