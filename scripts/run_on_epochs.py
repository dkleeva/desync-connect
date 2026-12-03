#!/usr/bin/env python3
"""Run the ICA-free CD-PSIICOS connectivity and rank-sweep pipeline on your own MEG/EEG epochs.

Supports any MNE-compatible epoched ``-epo.fif`` files (single subject, multi-subject, or
multi-session), with either a user-supplied forward solution (``--fwd``) or an automatic
template ``fsaverage`` forward model.

Examples
--------
1. Multi-subject epoched MEG gradiometer data with template fsaverage forward:
    python scripts/run_on_epochs.py \\
        --epochs data/sub1_ses1-epo.fif data/sub1_ses2-epo.fif data/sub2_ses1-epo.fif data/sub2_ses2-epo.fif \\
        --subjects sub1 sub1 sub2 sub2 \\
        --picks grad --fmin 8 --fmax 13 --window 0.3 0.5 \\
        --out-dir outputs/my_study

2. EEG epochs with custom forward model and auto-detected post-stimulus peak window:
    python scripts/run_on_epochs.py \\
        --epochs data/*-epo.fif --fwd data/study-fwd.fif \\
        --picks eeg --fmin 15 --fmax 25 --auto-window \\
        --out-dir outputs/my_eeg_beta
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from desync_connect import (
    DEFAULT_RANKS,
    PipelineConfig,
    plot_network_summary,
    plot_rank_sweep,
    run_pipeline,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the ICA-free CD-PSIICOS pipeline on MNE -epo.fif files."
    )
    p.add_argument(
        "--epochs",
        nargs="+",
        type=Path,
        required=True,
        help="One or more paths to MNE Epochs (.fif) files.",
    )
    p.add_argument(
        "--subjects",
        nargs="+",
        type=str,
        default=None,
        help="Optional subject ID per file (for grouping sessions within subjects).",
    )
    p.add_argument(
        "--fwd",
        type=Path,
        default=None,
        help="Optional path to an MNE Forward solution (-fwd.fif). If omitted, uses template fsaverage ico2.",
    )
    p.add_argument(
        "--source-subject",
        type=str,
        default="fsaverage",
        help="FreeSurfer subject name for MNI projection (default: fsaverage).",
    )
    p.add_argument(
        "--subjects-dir",
        type=Path,
        default=None,
        help="Optional FreeSurfer SUBJECTS_DIR.",
    )
    p.add_argument(
        "--picks",
        type=str,
        default=None,
        help="Channel type to pick (e.g. 'grad', 'mag', 'meg', 'eeg'). Default: use channels as stored.",
    )
    p.add_argument("--fmin", type=float, default=8.0, help="Low cut-off frequency (Hz).")
    p.add_argument("--fmax", type=float, default=13.0, help="High cut-off frequency (Hz).")
    p.add_argument(
        "--window",
        nargs=2,
        type=float,
        default=[0.3, 0.5],
        metavar=("T0", "T1"),
        help="Target time window in seconds (default: 0.3 0.5).",
    )
    p.add_argument(
        "--auto-window",
        action="store_true",
        help="Automatically select a 0.2 s window around the peak post-stimulus distal coupling.",
    )
    p.add_argument(
        "--baseline",
        nargs=2,
        type=float,
        default=[-0.5, 0.0],
        metavar=("B0", "B1"),
        help="Baseline window in seconds (default: -0.5 0.0).",
    )
    p.add_argument(
        "--crop",
        nargs=2,
        type=float,
        default=[-0.5, 3.5],
        metavar=("C0", "C1"),
        help="Display/analysis crop window in seconds (default: -0.5 3.5).",
    )
    p.add_argument("--resample", type=float, default=100.0, help="Resample sfreq (Hz).")
    p.add_argument("--time-step", type=int, default=5, help="Downsampling stride for cross-spectrum.")
    p.add_argument("--top-n", type=int, default=30, help="Number of top distal pairs to select.")
    p.add_argument("--ref-rank", type=int, default=300, help="Reference CD-PSIICOS projection rank.")
    p.add_argument(
        "--ranks",
        nargs="+",
        type=int,
        default=list(DEFAULT_RANKS),
        help="Projection ranks for the rank sweep.",
    )
    p.add_argument("--distal-min-mm", type=float, default=70.0, help="Min distal pair distance (mm).")
    p.add_argument("--local-max-mm", type=float, default=30.0, help="Max local pair distance (mm).")
    p.add_argument(
        "--keep-evoked",
        action="store_true",
        help="Do not subtract the trial-averaged evoked response before cross-spectrum estimation.",
    )
    p.add_argument(
        "--cd-psiicos-dir",
        type=Path,
        default=None,
        help="Optional path to a local clone of dkleeva/CD-PSIICOS.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/custom"),
        help="Output directory for figures, JSON summary, and NPZ arrays.",
    )
    p.add_argument("--dpi", type=int, default=150, help="Output PNG DPI.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    epochs_list = []
    rec_names = []
    for path in args.epochs:
        ep = mne.read_epochs(path, preload=True, verbose=False)
        epochs_list.append(ep)
        rec_names.append(path.stem)

    fwd = None
    if args.fwd is not None:
        fwd = mne.read_forward_solution(args.fwd, verbose=False)
        fwd = mne.convert_forward_solution(
            fwd, surf_ori=True, force_fixed=False, use_cps=True, verbose=False
        )

    cfg = PipelineConfig(
        fmin=args.fmin,
        fmax=args.fmax,
        analysis_window=None if args.auto_window else (args.window[0], args.window[1]),
        baseline_window=(args.baseline[0], args.baseline[1]),
        crop_window=(args.crop[0], args.crop[1]),
        resample_sfreq=args.resample,
        time_step=args.time_step,
        subtract_evoked=not args.keep_evoked,
        picks=args.picks,
        ref_rank=args.ref_rank,
        ranks=args.ranks,
        top_n_distal=args.top_n,
        distal_min_m=args.distal_min_mm / 1000.0,
        local_max_m=args.local_max_mm / 1000.0,
    )

    result = run_pipeline(
        epochs_list=epochs_list,
        fwd=fwd,
        subject_ids=args.subjects,
        recording_names=rec_names,
        config=cfg,
        source_subject=args.source_subject,
        subjects_dir=args.subjects_dir,
        cd_psiicos_dir=args.cd_psiicos_dir,
        verbose=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    saved = result.save(args.out_dir, prefix="desync")

    fig1_path = args.out_dir / "fig1_network_summary.png"
    fig2_path = args.out_dir / "fig2_rank_sweep.png"
    fig1 = plot_network_summary(result, save_path=fig1_path, dpi=args.dpi)
    plt.close(fig1)
    fig2 = plot_rank_sweep(result, save_path=fig2_path, dpi=args.dpi)
    plt.close(fig2)

    print("\nSaved outputs:")
    print(f"  Figure 1 (network summary): {fig1_path}")
    print(f"  Figure 2 (rank sweep):      {fig2_path}")
    print(f"  Arrays (.npz):              {saved['npz']}")
    print(f"  Summary (.json):            {saved['json']}")


if __name__ == "__main__":
    main()
