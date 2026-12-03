"""Forward-model helpers (template fsaverage setup, MNI coordinates, epoch preprocessing)."""

from __future__ import annotations

import os

import mne
import numpy as np
from mne._fiff.constants import FIFF

from .cd_psiicos_bridge import spm_svd


def reduce_sensor_space(
    G2d: np.ndarray,
    energy_threshold: float = 1e-3,
    n_virtual_sensors: int | None = None,
    max_virtual_sensors: int | None = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute virtual-sensor projection ``UP`` and reduced forward ``G2dU`` using ``CD-PSIICOS::spm_svd``."""
    ug, _, _ = spm_svd(G2d @ G2d.T, U=energy_threshold)
    if n_virtual_sensors is not None:
        k = int(np.clip(n_virtual_sensors, 1, ug.shape[1]))
        ug = ug[:, :k]
    elif max_virtual_sensors is not None and ug.shape[1] > max_virtual_sensors:
        ug = ug[:, : int(max_virtual_sensors)]
    UP = ug.T
    G2dU = UP @ G2d
    return UP, G2dU


def extract_source_coords(
    fwd: mne.Forward,
    subject: str | None = "fsaverage",
    subjects_dir: str | os.PathLike | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract source positions in head space (m) and MNI coordinates (mm)."""
    source_coords = np.concatenate(
        [s["rr"][s["vertno"]] for s in fwd["src"]], axis=0
    ).astype(np.float64)

    if subject is not None:
        try:
            coords_mni = mne.head_to_mni(
                source_coords,
                subject=subject,
                mri_head_t=fwd["mri_head_t"],
                subjects_dir=subjects_dir,
                verbose=False,
            )
            return source_coords, np.asarray(coords_mni, dtype=np.float64)
        except Exception:
            pass

    return source_coords, source_coords * 1000.0


def build_fsaverage_forward(
    info: mne.Info,
    spacing: str = "ico2",
    meg: bool | str = True,
    eeg: bool = False,
    mindist: float = 5.0,
    subjects_dir: str | os.PathLike | None = None,
) -> tuple[mne.Forward, str]:
    """Build a template ``fsaverage`` forward model for any MEG or EEG ``mne.Info``."""
    if subjects_dir is None:
        fs_dir = str(mne.datasets.fetch_fsaverage(verbose=False))
        subjects_dir = os.path.dirname(fs_dir)
    else:
        subjects_dir = str(subjects_dir)
        fs_dir = os.path.join(subjects_dir, "fsaverage")

    src = mne.setup_source_space(
        "fsaverage",
        spacing=spacing,
        subjects_dir=subjects_dir,
        verbose=False,
    )

    if eeg:
        bem_sol_path = os.path.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
        if os.path.exists(bem_sol_path):
            bem = mne.read_bem_solution(bem_sol_path, verbose=False)
        else:
            model = mne.make_bem_model(
                "fsaverage",
                ico=4,
                conductivity=[0.3, 0.006, 0.3],
                subjects_dir=subjects_dir,
                verbose=False,
            )
            bem = mne.make_bem_solution(model, verbose=False)
    else:
        inner_bem_path = os.path.join(fs_dir, "bem", "fsaverage-inner_skull-bem.fif")
        if os.path.exists(inner_bem_path):
            surfaces = mne.read_bem_surfaces(inner_bem_path, verbose=False)
            bem = mne.make_bem_solution(surfaces, verbose=False)
        else:
            model = mne.make_bem_model(
                "fsaverage",
                ico=4,
                conductivity=[0.3],
                subjects_dir=subjects_dir,
                verbose=False,
            )
            bem = mne.make_bem_solution(model, verbose=False)

    fwd = mne.make_forward_solution(
        info,
        trans="fsaverage",
        src=src,
        bem=bem,
        meg=meg,
        eeg=eeg,
        mindist=mindist,
        n_jobs=1,
        verbose=False,
    )
    fwd = mne.convert_forward_solution(
        fwd,
        surf_ori=True,
        force_fixed=False,
        use_cps=True,
        verbose=False,
    )
    return fwd, subjects_dir


def make_synthetic_meg_info(
    sfreq: float = 100.0,
    n_sites: int = 102,
) -> mne.Info:
    """Create a 204-channel planar-gradiometer MEG ``mne.Info`` on an ellipsoidal helmet."""
    idx = np.arange(n_sites, dtype=np.float64) + 0.5
    cos_t = np.linspace(0.995, -0.25, n_sites)
    sin_t = np.sqrt(1.0 - cos_t ** 2)
    phi = np.pi * (1.0 + np.sqrt(5.0)) * idx

    r_x, r_y, r_z = 0.115, 0.130, 0.120
    center = np.array([0.0, 0.005, 0.040])

    ch_names = [f"MEG {i + 1:04d}" for i in range(2 * n_sites)]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="grad")

    for k in range(n_sites):
        pos = center + np.array(
            [
                r_x * sin_t[k] * np.cos(phi[k]),
                r_y * sin_t[k] * np.sin(phi[k]),
                r_z * cos_t[k],
            ]
        )
        ez = pos - center
        ez /= np.linalg.norm(ez)
        ref = np.array([0.0, 0.0, 1.0]) if abs(ez[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        ex = np.cross(ref, ez)
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        ey /= np.linalg.norm(ey)

        for j, (u1, u2) in enumerate(((ex, ey), (ey, -ex))):
            ch = info["chs"][2 * k + j]
            ch["coil_type"] = FIFF.FIFFV_COIL_VV_PLANAR_T1
            ch["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
            ch["loc"] = np.concatenate([pos, u1, u2, ez])

    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
        info["description"] = "Synthetic 204 planar-gradiometer MEG helmet"

    return info


def preprocess_epochs(
    epochs: mne.BaseEpochs,
    fmin: float,
    fmax: float,
    resample_sfreq: float | None = 100.0,
    subtract_evoked: bool = True,
    picks: str | list[str] | None = None,
) -> mne.BaseEpochs:
    """Band-pass filter, optionally resample, and subtract the evoked response."""
    ep = epochs.copy()
    if not ep.preload:
        ep.load_data()
    if picks is not None:
        ep.pick(picks, verbose=False)
    ep.filter(fmin, fmax, fir_design="firwin", verbose=False)
    if resample_sfreq is not None and not np.isclose(ep.info["sfreq"], resample_sfreq):
        ep.resample(resample_sfreq, verbose=False)
    if subtract_evoked:
        ep.subtract_evoked()
    return ep
