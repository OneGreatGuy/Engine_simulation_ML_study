#!/usr/bin/env python3
"""
Random Forest tuning suite for tabular regression with target column `brake_torque`.

Usage
-----
python random_forest_tuning.py --csv_path ../../data/processed/merged_out.csv --target_col brake_torque --output_dir outputs/random_forest_tuning_out
"""


import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils

import argparse
import os

import pandas as pd
from sklearn.ensemble import RandomForestRegressor


build_pipeline = partial(model_utils.build_regression_pipeline, model_class=RandomForestRegressor)


fit_and_score = partial(model_utils.fit_and_score, build_pipeline=build_pipeline)


plot_1d_sweep = partial(model_utils.plot_1d_sweep, model_title='Random Forest')


run_1d_sweep = partial(
    model_utils.run_1d_sweep,
    fit_and_score=fit_and_score,
    model_name='random_forest',
    plot_1d_sweep=plot_1d_sweep,
)


run_2d_sweep = partial(
    model_utils.run_2d_sweep,
    fit_and_score=fit_and_score,
    model_name='random_forest',
    model_title='Random Forest',
    plot_heatmap=model_utils.plot_sweep_heatmap,
)


def run_random_forest_sweeps(
    csv_path,
    target_col,
    output_dir,
    metric_to_plot,
    test_size,
    val_size,
    random_state,
    n_jobs,
):
    model_utils.ensure_dir(output_dir)
    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Data shape: {df.shape}")

    split = model_utils.split_dataset(df, target_col, test_size, val_size, random_state)

    meta = {
        "csv_path": csv_path,
        "target_col": target_col,
        "metric_to_plot": metric_to_plot,
        "test_size": test_size,
        "val_size": val_size,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "train_rows": int(split.X_train.shape[0]),
        "val_rows": int(split.X_val.shape[0]),
        "test_rows": int(split.X_test.shape[0]),
    }
    model_utils.save_json(os.path.join(output_dir, "run_metadata.json"), meta)

    base_params = model_utils.random_forest_defaults(random_state, n_jobs)
    sweeps = {
        "n_estimators": [50, 100, 200, 300, 500, 800],
        "max_depth": [4, 6, 8, 10, 12, 16, None],
        "min_samples_leaf": [1, 2, 4, 6, 8, 10],
        "min_samples_split": [2, 4, 6, 8, 10, 15, 20],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0],
    }

    summary_rows = []
    for sweep_name, values in sweeps.items():
        _, best = run_1d_sweep(split, sweep_name, values, base_params, output_dir, metric_to_plot)
        summary_rows.append({"model": "random_forest", "sweep": sweep_name, **best})

    _, best_2d = run_2d_sweep(
        split,
        row_param="max_depth",
        row_values=sweeps["max_depth"],
        col_param="n_estimators",
        col_values=[50, 100, 200, 300, 500],
        base_params=base_params,
        output_dir=output_dir,
        metric_to_plot=metric_to_plot,
    )
    summary_rows.append({"model": "random_forest", "sweep": "max_depth_vs_n_estimators", **best_2d})

    summary_path = os.path.join(output_dir, "best_validation_settings_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Tune a RandomForestRegressor.")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV file containing tabular data.")
    parser.add_argument("--target_col", type=str, default="brake_torque", help="Target column to predict.")
    parser.add_argument("--output_dir", type=str, default="random_forest_tuning_out", help="Directory to save CSVs and plots.")
    parser.add_argument("--metric_to_plot", type=str, choices=["rmse", "mae", "r2"], default="rmse", help="Metric used on saved sweep plots.")
    parser.add_argument("--test_size", type=float, default=0.15, help="Fraction of data reserved for final test set.")
    parser.add_argument("--val_size", type=float, default=0.15, help="Fraction of data reserved for validation set.")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--n_jobs", type=int, default=-1, help="CPU workers for RandomForest.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_random_forest_sweeps(
        csv_path=args.csv_path,
        target_col=args.target_col,
        output_dir=args.output_dir,
        metric_to_plot=args.metric_to_plot,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
