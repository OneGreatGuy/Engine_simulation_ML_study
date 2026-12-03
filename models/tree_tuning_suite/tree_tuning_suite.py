#!/usr/bin/env python3
"""
Tree-model tuning suite for tabular regression with target column `brake_torque`.

What it does
------------
1. Loads a CSV file.
2. Splits the data into train / validation / test sets.
3. Builds a preprocessing pipeline that:
   - median-imputes numeric columns
   - most-frequent-imputes categorical columns
   - one-hot encodes categorical columns
4. Runs hyperparameter sweeps for:
   - DecisionTreeRegressor
   - RandomForestRegressor
   - GradientBoostingRegressor
5. Saves:
   - one CSV per sweep with train / val / test metrics
   - one plot per sweep for a selected metric
   - a compact summary CSV listing the best validation setting per sweep
   - a couple of useful 2D heatmaps for interaction effects

Usage
-----
python tree_tuning_suite.py --csv_path ../../data/processed/merged_out.csv --target_col brake_torque --output_dir outputs/tree_tuning_out

Notes
-----
- The validation split is used for hyperparameter comparison.
- The test split is reported for visibility, but should not be used to choose hyperparameters.
- If your dataset is very large, RandomForest and especially GradientBoosting sweeps can take a while.
"""

from __future__ import annotations

import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils

import argparse
import os
from dataclasses import dataclass
from typing import Any, Dict, Sequence

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor


@dataclass
class SweepConfig:
    model_name: str
    sweep_name: str
    values: Sequence[Any]
    base_params: Dict[str, Any]


def make_model(model_name, params):
    if model_name == "decision_tree":
        return DecisionTreeRegressor(**params)
    if model_name == "random_forest":
        return RandomForestRegressor(**params)
    if model_name == "gradient_boosting":
        return GradientBoostingRegressor(**params)
    raise ValueError(f"Unknown model_name: {model_name}")


build_pipeline = partial(model_utils.build_named_pipeline, make_model=make_model)


fit_and_score = partial(model_utils.fit_named_and_score, build_pipeline=build_pipeline)


run_1d_sweep = partial(
    model_utils.run_named_1d_sweep,
    fit_and_score=fit_and_score,
    plot_1d_sweep=model_utils.plot_named_1d_sweep,
)


run_2d_sweep = partial(
    model_utils.run_named_2d_sweep,
    fit_and_score=fit_and_score,
    plot_heatmap=model_utils.plot_sweep_heatmap,
)


def run_model_sweeps(
    split, model_name, model_title, sweeps, base_params, output_dir, metric_to_plot
):
    summary_rows = []
    for sweep_name, values in sweeps.items():
        _, best = run_1d_sweep(
            split=split,
            model_name=model_name,
            model_title=model_title,
            sweep_name=sweep_name,
            values=values,
            base_params=base_params,
            output_dir=output_dir,
            metric_to_plot=metric_to_plot,
        )
        summary_rows.append({"model": model_name, "sweep": sweep_name, **best})
    return summary_rows


def run_all_sweeps(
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

    split = model_utils.split_dataset(
        df=df,
        target_col=target_col,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )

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

    summary_rows = []

    # ----- Decision Tree -----
    dt_out = os.path.join(output_dir, "decision_tree")
    model_utils.ensure_dir(dt_out)
    dt_base = model_utils.decision_tree_defaults(random_state)

    dt_sweeps = {
        "max_depth": [2, 3, 4, 5, 6, 8, 10, 12, 16, None],
        "min_samples_leaf": [1, 2, 4, 6, 8, 10, 15, 20],
        "min_samples_split": [2, 4, 6, 8, 10, 15, 20, 30],
        "ccp_alpha": [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 5e-2],
    }

    summary_rows.extend(
        run_model_sweeps(
            split=split,
            model_name="decision_tree",
            model_title="Decision Tree Regressor",
            sweeps=dt_sweeps,
            base_params=dt_base,
            output_dir=dt_out,
            metric_to_plot=metric_to_plot,
        )
    )

    # ----- Random Forest -----
    rf_out = os.path.join(output_dir, "random_forest")
    model_utils.ensure_dir(rf_out)
    rf_base = model_utils.random_forest_defaults(random_state, n_jobs)

    rf_sweeps = {
        "n_estimators": [50, 100, 200, 300, 500, 800],
        "max_depth": [4, 6, 8, 10, 12, 16, None],
        "min_samples_leaf": [1, 2, 4, 6, 8, 10],
        "min_samples_split": [2, 4, 6, 8, 10, 15, 20],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0],
    }

    summary_rows.extend(
        run_model_sweeps(
            split=split,
            model_name="random_forest",
            model_title="Random Forest Regressor",
            sweeps=rf_sweeps,
            base_params=rf_base,
            output_dir=rf_out,
            metric_to_plot=metric_to_plot,
        )
    )

    # A useful RF interaction heatmap
    _, best_rf_2d = run_2d_sweep(
        split=split,
        model_name="random_forest",
        model_title="Random Forest Regressor",
        row_param="max_depth",
        row_values=rf_sweeps["max_depth"],
        col_param="n_estimators",
        col_values=[50, 100, 200, 300, 500],
        base_params=rf_base,
        output_dir=rf_out,
        metric_to_plot=metric_to_plot,
    )
    summary_rows.append({"model": "random_forest", "sweep": "max_depth_vs_n_estimators", **best_rf_2d})

    # ----- Gradient Boosting -----
    gb_out = os.path.join(output_dir, "gradient_boosting")
    model_utils.ensure_dir(gb_out)
    gb_base = model_utils.gradient_boosting_defaults(random_state)

    gb_sweeps = {
        "n_estimators": [50, 100, 200, 300, 500, 800],
        "learning_rate": [0.01, 0.02, 0.05, 0.1, 0.2, 0.3],
        "max_depth": [2, 3, 4, 5, 6, 8],
        "min_samples_leaf": [1, 2, 4, 6, 8, 10],
        "min_samples_split": [2, 4, 6, 8, 10, 15, 20],
        "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    }

    summary_rows.extend(
        run_model_sweeps(
            split=split,
            model_name="gradient_boosting",
            model_title="Gradient Boosting Regressor",
            sweeps=gb_sweeps,
            base_params=gb_base,
            output_dir=gb_out,
            metric_to_plot=metric_to_plot,
        )
    )

    # A particularly important GB interaction heatmap
    _, best_gb_2d = run_2d_sweep(
        split=split,
        model_name="gradient_boosting",
        model_title="Gradient Boosting Regressor",
        row_param="learning_rate",
        row_values=gb_sweeps["learning_rate"],
        col_param="n_estimators",
        col_values=gb_sweeps["n_estimators"],
        base_params=gb_base,
        output_dir=gb_out,
        metric_to_plot=metric_to_plot,
    )
    summary_rows.append({"model": "gradient_boosting", "sweep": "learning_rate_vs_n_estimators", **best_gb_2d})

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(output_dir, "best_validation_settings_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Tune decision tree, random forest, and gradient boosting regressors.")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV file containing tabular data.")
    parser.add_argument("--target_col", type=str, default="brake_torque", help="Target column to predict.")
    parser.add_argument("--output_dir", type=str, default="tree_tuning_out", help="Directory to save CSVs and plots.")
    parser.add_argument("--metric_to_plot", type=str, choices=["rmse", "mae", "r2"], default="rmse", help="Metric used on saved sweep plots.")
    parser.add_argument("--test_size", type=float, default=0.15, help="Fraction of data reserved for final test set.")
    parser.add_argument("--val_size", type=float, default=0.15, help="Fraction of data reserved for validation set.")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--n_jobs", type=int, default=-1, help="CPU workers for RandomForest.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all_sweeps(
        csv_path=args.csv_path,
        target_col=args.target_col,
        output_dir=args.output_dir,
        metric_to_plot=args.metric_to_plot,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
