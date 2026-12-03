"""Command-line entry points for desync-connect."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .pipeline import DEFAULT_RANKS, PipelineConfig, run_pipeline
from .plotting import plot_network_summary, plot_rank_sweep
from .simulation import simulate_desync_meg_dataset


def run_demo_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Simulate a multi-subject MEG dataset (bilateral ERD + distal coupling burst) "
            "and run the ICA-free CD-PSIICOS connectivity and rank-sweep pipeline."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/demo"),
        help="Directory where figures, summary JSON, and result arrays will be saved.",
    )
    parser.add_argument("--n-subjects", type=int, default=10, help="Number of simulated subjects.")
    parser.add_argument("--n-sessions", type=int, default=1, help="Sessions per subject.")
    parser.add_argument("--n-trials", type=int, default=75, help="Trials per recording.")
    parser.add_argument("--top-n", type=int, default=30, help="Number of top distal pairs.")
    parser.add_argument("--ref-rank", type=int, default=300, help="Reference CD-PSIICOS rank.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--cd-psiicos-dir",
        type=Path,
        default=None,
        help="Optional path to a local clone of dkleeva/CD-PSIICOS.",
    )
    parser.add_argument("--dpi", type=int, default=150, help="Output PNG DPI.")
    args = parser.parse_args(argv)

    sim = simulate_desync_meg_dataset(
        n_subjects=args.n_subjects,
        n_sessions=args.n_sessions,
        n_trials=args.n_trials,
        seed=args.seed,
        verbose=True,
    )

    cfg = PipelineConfig(
        fmin=8.0,
        fmax=13.0,
        analysis_window=(0.3, 0.5),
        baseline_window=(-0.5, 0.0),
        crop_window=(-0.5, 3.5),
        ref_rank=args.ref_rank,
        ranks=DEFAULT_RANKS,
        top_n_distal=args.top_n,
        random_seed=args.seed,
    )

    result = run_pipeline(
        epochs_list=sim.epochs_list,
        fwd=sim.fwd,
        subject_ids=sim.subject_ids,
        recording_names=sim.recording_names,
        config=cfg,
        source_subject="fsaverage",
        subjects_dir=sim.subjects_dir,
        cd_psiicos_dir=args.cd_psiicos_dir,
        verbose=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    saved = result.save(args.out_dir, prefix="demo")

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
