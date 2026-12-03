#!/usr/bin/env python3
"""
Decision Tree tuning suite for tabular regression with target column `brake_torque`.
Cheap way to see what changing a single parameter does
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils

import pandas as pd
from sklearn.tree import DecisionTreeRegressor


build_pipeline = partial(
    model_utils.build_regression_pipeline,
    model_class=DecisionTreeRegressor,
)


fit_and_score = partial(
    model_utils.fit_and_score,
    build_pipeline=build_pipeline,
)


plot_1d_sweep = partial(
    model_utils.plot_1d_sweep,
    model_title='Decision Tree',
)


run_1d_sweep = partial(
    model_utils.run_1d_sweep,
    fit_and_score=fit_and_score,
    model_name='decision_tree',
    plot_1d_sweep=plot_1d_sweep,
)


def run_decision_tree_sweeps(
    csv_path,
    target_col,
    output_dir,
    metric_to_plot,
    test_size,
    val_size,
    random_state,
):
    model_utils.ensure_dir(output_dir)
    df = pd.read_csv(csv_path)

    split = model_utils.split_dataset(df, target_col, test_size, val_size, random_state)

    meta = {
        "csv_path": csv_path,
        "target_col": target_col,
        "metric_to_plot": metric_to_plot,
        "test_size": test_size,
        "val_size": val_size,
        "random_state": random_state,
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "train_rows": int(split.X_train.shape[0]),
        "val_rows": int(split.X_val.shape[0]),
        "test_rows": int(split.X_test.shape[0]),
    }
    model_utils.save_json(os.path.join(output_dir, "run_metadata.json"), meta)

    base_params = model_utils.decision_tree_defaults(random_state)
    sweeps = {
        "max_depth": [2, 3, 4, 5, 6, 8, 10, 12, 16, None],
        "min_samples_leaf": [1, 2, 4, 6, 8, 10, 15, 20],
        "min_samples_split": [2, 4, 6, 8, 10, 15, 20, 30],
        "ccp_alpha": [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2],
    }

    summary_rows: List[Dict[str, Any]] = []
    for sweep_name, values in sweeps.items():
        _, best = run_1d_sweep(split, sweep_name, values, base_params, output_dir, metric_to_plot)
        summary_rows.append({"model": "decision_tree", "sweep": sweep_name, **best})

    summary_path = os.path.join(output_dir, "best_validation_settings_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune a DecisionTreeRegressor.")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV file containing tabular data.")
    parser.add_argument("--target_col", type=str, default="brake_torque", help="Target column to predict.")
    parser.add_argument("--output_dir", type=str, default="decision_tree_tuning_out", help="Directory to save CSVs and plots.")
    parser.add_argument("--metric_to_plot", type=str, choices=["rmse", "mae", "r2"], default="rmse", help="Metric used on saved sweep plots.")
    parser.add_argument("--test_size", type=float, default=0.15, help="Fraction of data reserved for final test set.")
    parser.add_argument("--val_size", type=float, default=0.15, help="Fraction of data reserved for validation set.")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


args = parse_args()
run_decision_tree_sweeps(
    csv_path=args.csv_path,
    target_col=args.target_col,
    output_dir=args.output_dir,
    metric_to_plot=args.metric_to_plot,
    test_size=args.test_size,
    val_size=args.val_size,
    random_state=args.random_state,
)
