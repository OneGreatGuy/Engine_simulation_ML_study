#!/usr/bin/env python3
"""
Exhaustive candidate-grid tuning for DecisionTreeRegressor on a brake_torque target.
Usage
-----
python decision_tree_full_grid.py --csv_path ../../data/processed/merged_out.csv --target_col brake_torque --output_dir outputs/decision_tree_full_grid_out
"""

from __future__ import annotations

import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils

import argparse
import itertools
import os
from typing import Any, Dict, List

import pandas as pd
from sklearn.model_selection import ParameterGrid
from sklearn.tree import DecisionTreeRegressor


GRID_PROFILES: Dict[str, Dict[str, List[Any]]] = {
    'quick':
        {'max_depth': [3, 5, 8, None],
         'min_samples_leaf': [1, 2, 4],
         'min_samples_split': [2, 4, 8],
         'ccp_alpha': [0.0, 0.0001, 0.001]},
    'default':
        {'max_depth': [2, 3, 4, 5, 6, 8, 10, 12, None],
         'min_samples_leaf': [1, 2, 4, 8, 12],
         'min_samples_split': [2, 4, 8, 12, 20],
         'ccp_alpha': [0.0, 1e-05, 0.0001, 0.001, 0.01]},
    'wide':
        {'max_depth': [2, 3, 4, 5, 6, 8, 10, 12, 16, None],
         'min_samples_leaf': [1, 2, 3, 4, 6, 8, 12, 16],
         'min_samples_split': [2, 3, 4, 6, 8, 12, 16, 24],
         'ccp_alpha': [0.0, 1e-06, 1e-05, 0.0001, 0.001, 0.01]}
}

OPTIMIZE_DIRECTION = {
    "mae": "min",
    "rmse": "min",
    "r2": "max",
}

ALL_METRICS = ["mae", "rmse", "r2"]


build_pipeline = partial(
    model_utils.build_regression_pipeline,
    model_class=DecisionTreeRegressor,
)


fit_and_score = partial(
    model_utils.fit_and_score,
    build_pipeline=build_pipeline,
)


def run_full_grid_search(split, param_grid, base_params):
    records: List[Dict[str, Any]] = []
    grid = ParameterGrid(param_grid)
    total = len(grid)
    progress_interval = max(1, total // 20)
    print(f"Running {total} configurations for Decision Tree...")

    for config_id, grid_params in enumerate(grid, start=1):
        params = dict(base_params)
        params.update(grid_params)
        scores = fit_and_score(params, split)
        records.append({"config_id": config_id, **params, **scores})

        if config_id == 1 or config_id == total or config_id % progress_interval == 0:
            print(
                f"[decision_tree] {config_id}/{total} "
                f"val_rmse={scores['val_rmse']:.4f} "
                f"val_mae={scores['val_mae']:.4f} "
                f"val_r2={scores['val_r2']:.4f}"
            )

    return pd.DataFrame(records)


build_best_profile = partial(
    model_utils.build_best_profile,
    score_prefixes=('train', 'val', 'test'),
)


plot_parameter_profile = partial(
    model_utils.plot_parameter_profile,
    model_title='Decision Tree',
    score_prefixes=('train', 'val', 'test'),
)


plot_heatmap = partial(
    model_utils.plot_grid_heatmap,
    model_title='Decision Tree',
)


save_json = partial(
    model_utils.save_json,
    numpy_values=True,
)


def run_search(
    csv_path,
    target_col,
    output_dir,
    grid_profile,
    test_size,
    val_size,
    random_state,
    top_k,
    pairwise_heatmaps,
):
    profiles_dir = os.path.join(output_dir, "parameter_profiles")
    heatmaps_dir = os.path.join(output_dir, "pairwise_heatmaps")
    model_utils.ensure_dir(output_dir)
    model_utils.ensure_dir(profiles_dir)
    model_utils.ensure_dir(heatmaps_dir)

    df = pd.read_csv(csv_path)
    split = model_utils.split_dataset(df, target_col, test_size, val_size, random_state)
    param_grid = GRID_PROFILES[grid_profile]
    base = model_utils.decision_tree_defaults(random_state)

    meta = {
        "csv_path": csv_path,
        "target_col": target_col,
        "output_dir": output_dir,
        "grid_profile": grid_profile,
        "param_grid": param_grid,
        "base_params": base,
        "test_size": test_size,
        "val_size": val_size,
        "random_state": random_state,
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "train_rows": int(split.X_train.shape[0]),
        "val_rows": int(split.X_val.shape[0]),
        "test_rows": int(split.X_test.shape[0]),
        "total_configurations": len(ParameterGrid(param_grid)),
    }

    save_json(os.path.join(output_dir, "run_metadata.json"), meta)

    results = run_full_grid_search(split, param_grid, base)

    results_sorted = results.sort_values(by=["val_rmse", "val_mae"], ascending=[True, True]).reset_index(drop=True)
    results_sorted.to_csv(os.path.join(output_dir, "full_grid_results.csv"), index=False)
    model_utils.save_top_configs(results, output_dir, top_k)

    best_overall = {}
    for metric in ALL_METRICS:
        idx = model_utils.choose_best_index(results, f"val_{metric}")
        best_overall[metric] = results.loc[idx].to_dict()
    save_json(os.path.join(output_dir, "best_overall.json"), best_overall)

    for param_name, ordered_values in param_grid.items():
        for metric in ALL_METRICS:
            profile = build_best_profile(results, param_name, ordered_values, metric)
            profile_path = os.path.join(profiles_dir, f"{param_name}__{metric}__best_profile")
            profile.to_csv(profile_path + ".csv", index=False)
            plot_parameter_profile(profile, param_name, metric, profile_path + ".png")

    if pairwise_heatmaps:
        for row_param, col_param in itertools.combinations(param_grid, 2):
            row_values = param_grid[row_param]
            col_values = param_grid[col_param]
            for metric in ALL_METRICS:
                pair_df = model_utils.build_pairwise_best_table(results, row_param, row_values, col_param, col_values, metric)
                heatmap_path = os.path.join(heatmaps_dir, f"{row_param}__vs__{col_param}__{metric}")
                pair_df.to_csv(heatmap_path + ".csv", index=False)
                plot_heatmap(pair_df, row_param, col_param, row_values, col_values, metric, heatmap_path + ".png")

    print(f"Finished. Results saved to: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exhaustive candidate-grid tuning for Decision Tree.")
    parser.add_argument("--csv_path", type=str, required=True, help="Path to CSV file containing tabular data.")
    parser.add_argument("--target_col", type=str, default="brake_torque", help="Target column to predict.")
    parser.add_argument("--output_dir", type=str, default="decision_tree_full_grid_out", help="Directory to save CSVs and plots.")
    parser.add_argument("--grid_profile", type=str, choices=sorted(GRID_PROFILES.keys()), default="default", help="Candidate grid profile to search exhaustively.")
    parser.add_argument("--test_size", type=float, default=0.15, help="Fraction of data reserved for final test set.")
    parser.add_argument("--val_size", type=float, default=0.15, help="Fraction of data reserved for validation set.")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--top_k", type=int, default=25, help="How many top configs to save for each metric.")
    parser.add_argument("--pairwise_heatmaps", action="store_true", help="Generate validation heatmaps for every hyperparameter pair and every metric.")
    return parser.parse_args()



args = parse_args()
run_search(
    csv_path=args.csv_path,
    target_col=args.target_col,
    output_dir=args.output_dir,
    grid_profile=args.grid_profile,
    test_size=args.test_size,
    val_size=args.val_size,
    random_state=args.random_state,
    top_k=args.top_k,
    pairwise_heatmaps=args.pairwise_heatmaps,
)
