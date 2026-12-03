"""Reproduce the linear regression studies from the project root."""

import argparse
import os
from pathlib import Path

from .config import DATASET_PATH, STUDY_DIR, study_settings


def main():
    # select the backend before importing any study that uses pyplot
    os.environ.setdefault("MPLBACKEND", "Agg")
    phases = {name[6:8]: name for name in study_settings()}
    phases["09"] = "phase_09_final_bounded_model"
    groups = ("baseline", *phases, "bounded-sweep", "unbounded-sweep", "loss")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("all", *groups))
    parser.add_argument("--csv-path", type=Path, default=DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=STUDY_DIR / "reproduced_outputs")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes for phases 01-07.")
    parser.add_argument(
        "--skip-phase-plots", action="store_true",
        help="Skip residual plots and their source CSVs in phases 01-07 and 09.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    from . import lean_linear_study

    selected_groups = groups if args.study == "all" else (args.study,)
    for study in selected_groups:
        print(f"Running {study}", flush=True)
        if study == "baseline":
            from . import plot_columns, plot_residuals, train_linear_suite

            model_dir = args.output_dir / "baseline_model_suite"
            plot_columns.main(args.csv_path, args.output_dir / "baseline_feature_screening")
            train_linear_suite.train_and_score_suite(args.csv_path, model_dir)
            plot_residuals.main(
                args.csv_path, model_dir / "best_model.joblib",
                args.output_dir / "baseline_residual_diagnostics",
            )
        elif study == "08":
            lean_linear_study.test_feature_bounds(args.csv_path, args.output_dir / phases[study])
        elif study == "09":
            lean_linear_study.train_single_bounded_model(
                args.csv_path, args.output_dir / phases[study], plots=not args.skip_phase_plots,
            )
        elif study in phases:
            lean_linear_study.run_feature_study(
                args.csv_path, args.output_dir / phases[study], phases[study],
                workers=args.workers, plots=not args.skip_phase_plots,
            )
        elif study == "loss":
            from .linear_regression_loss_study import run_loss_comparison

            run_loss_comparison(args.csv_path, args.output_dir / "followup_loss_comparison")
        else:
            from .linear_regression_training_size_sweep import run_training_size_sweep

            bounded = study == "bounded-sweep"
            kind = "bounded" if bounded else "unbounded"
            run_training_size_sweep(
                args.csv_path, args.output_dir / f"followup_training_size_{kind}",
                bounded=bounded,
            )


if __name__ == "__main__":
    main()
