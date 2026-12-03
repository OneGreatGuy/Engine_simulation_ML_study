#!/usr/bin/env python3
"""
Faster RandomForestRegressor grid search for a brake_torque target.

Redesigns versus the old version:
- Preprocess once, outside the hyperparameter loop
- Transform train / val / test once
- Score only on validation during the search
- Parallelize across hyperparameter configurations
- Fit the final chosen model once, then compute train / val / test metrics once
- Keep most of the old outputs, but avoid repeated expensive work

Outputs
-------
- full_grid_results.csv
- top_configs_by_metric.csv
- parameter_profile CSVs + plots for MAE / RMSE / R2
- pairwise heatmaps for validation MAE / RMSE / R2
- best_overall.json
- final_model_metrics.json
- run_metadata.json

Usage
-----
python random_forest_full_grid.py --csv_path ../../data/processed/merged_out.csv --target_col brake_torque --output_dir outputs/random_forest_fast_grid_out
"""


import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils

import itertools
import os

import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid


GRID_PROFILES = {
    "quick": {
        "n_estimators": [100, 300, 600],
        "max_depth": [6, 10, None],
        "min_samples_leaf": [1, 2, 4],
        "min_samples_split": [2, 4, 8],
        "max_features": ["sqrt", 0.5, 1.0],
    },
    "default": {
        "n_estimators": [100, 200, 400, 800],
        "max_depth": [4, 6, 8, 12, None],
        "min_samples_leaf": [1, 2, 4, 8],
        "min_samples_split": [2, 4, 8, 16],
        "max_features": ["sqrt", "log2", 0.5, 1.0],
    },
    "wide": {
        "n_estimators": [100, 200, 300, 400, 600, 800],
        "max_depth": [4, 6, 8, 10, 12, 16, None],
        "min_samples_leaf": [1, 2, 3, 4, 6, 8],
        "min_samples_split": [2, 4, 6, 8, 12, 16],
        "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0],
    },
    "refined": {
        "n_estimators": [300, 400, 500, 600],
        "max_depth": [12, 16, 20, 24, 32, None],
        "min_samples_leaf": [1, 2, 3],
        "min_samples_split": [2, 3, 4, 5, 6],
        "max_features": ["sqrt", "log2"],
    },
}

OPTIMIZE_DIRECTION = {
    "mae": "min",
    "rmse": "min",
    "r2": "max",
}

ALL_METRICS = ["mae", "rmse", "r2"]


def default_params(random_state):
    return {
        "criterion": "squared_error",
        "random_state": random_state,
        # Important: keep this at 1 when parallelizing across configs
        "n_jobs": 1,
    }


evaluate_single_config = partial(
    model_utils.evaluate_single_config,
    model_class=RandomForestRegressor,
)


def run_full_grid_search(
    prepared,
    param_grid,
    base_params,
    outer_jobs,
    verbose_every=0,
    parallel_verbose=10,
):
    grid = list(ParameterGrid(param_grid))
    total = len(grid)
    print(f"Running {total} configurations for Random Forest...")

    if verbose_every <= 0:
        verbose_every = max(1, total // 20)

    delayed_jobs = [
        delayed(evaluate_single_config)(config_id, config, base_params, prepared)
        for config_id, config in enumerate(grid, start=1)
    ]

    results = Parallel(
        n_jobs=outer_jobs,
        backend="loky",
        verbose=parallel_verbose,
    )(delayed_jobs)

    progress_indices = list(range(0, total, verbose_every))
    if progress_indices and progress_indices[-1] != total - 1:
        progress_indices.append(total - 1)

    for index in progress_indices:
        row = results[index]
        print(
            f"[random_forest] {row['config_id']}/{total} "
            f"val_rmse={row['val_rmse']:.4f} "
            f"val_mae={row['val_mae']:.4f} "
            f"val_r2={row['val_r2']:.4f}"
        )

    return pd.DataFrame(results)


fit_final_model_and_score = partial(
    model_utils.fit_final_model_and_score,
    model_class=RandomForestRegressor,
)


build_best_profile = partial(model_utils.build_best_profile, score_prefixes=('val',))


plot_parameter_profile = partial(
    model_utils.plot_parameter_profile,
    model_title='Random Forest',
    score_prefixes=('val',),
)


plot_heatmap = partial(model_utils.plot_grid_heatmap, model_title='Random Forest')


save_json = partial(model_utils.save_json, numpy_values=True)


def run_search(
    csv_path,
    target_col,
    output_dir,
    grid_profile,
    test_size,
    val_size,
    random_state,
    search_jobs,
    top_k,
    pairwise_heatmaps,
    cast_float32,
    parallel_verbose,
):
    profiles_dir = os.path.join(output_dir, "parameter_profiles")
    heatmaps_dir = os.path.join(output_dir, "pairwise_heatmaps")
    model_utils.ensure_dir(output_dir)
    model_utils.ensure_dir(profiles_dir)
    model_utils.ensure_dir(heatmaps_dir)

    print(f"Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Data shape: {df.shape}")

    split = model_utils.split_dataset(df, target_col, test_size, val_size, random_state)
    prepared = model_utils.prepare_data(split, cast_float32=cast_float32)

    param_grid = GRID_PROFILES[grid_profile]
    base = default_params(random_state)

    total_configs = len(ParameterGrid(param_grid))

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
        "search_jobs": search_jobs,
        "cast_float32": cast_float32,
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "train_rows": int(split.X_train.shape[0]),
        "val_rows": int(split.X_val.shape[0]),
        "test_rows": int(split.X_test.shape[0]),
        "preprocessed_train_shape": tuple(int(v) for v in prepared.X_train_t.shape),
        "preprocessed_val_shape": tuple(int(v) for v in prepared.X_val_t.shape),
        "preprocessed_test_shape": tuple(int(v) for v in prepared.X_test_t.shape),
        "total_configurations": total_configs,
    }
    save_json(os.path.join(output_dir, "run_metadata.json"), meta)

    results = run_full_grid_search(
        prepared=prepared,
        param_grid=param_grid,
        base_params=base,
        outer_jobs=search_jobs,
        parallel_verbose=parallel_verbose,
    )

    results_sorted = results.sort_values(by=["val_rmse", "val_mae"], ascending=[True, True]).reset_index(drop=True)
    results_sorted.to_csv(os.path.join(output_dir, "full_grid_results.csv"), index=False)
    model_utils.save_top_configs(results, output_dir, top_k)

    best_overall = {}
    for metric in ALL_METRICS:
        idx = model_utils.choose_best_index(results, f"val_{metric}")
        best_overall[metric] = results.loc[idx].to_dict()
    save_json(os.path.join(output_dir, "best_overall.json"), best_overall)

    # fit one final model using best validation RMSE config
    grid = list(ParameterGrid(param_grid))

    best_final_idx = model_utils.choose_best_index(results, "val_rmse")
    best_config_id = int(results.loc[best_final_idx, "config_id"])

    winning_combo = grid[best_config_id - 1]  # config_id started at 1

    final_params = dict(base)
    final_params.update(winning_combo)
    # for the final fit, it's fine to use all cores inside one fit
    final_params["n_jobs"] = -1

    _, final_metrics = fit_final_model_and_score(final_params, prepared)
    final_payload = {
        "selection_metric": "val_rmse",
        "final_params": final_params,
        "final_metrics": final_metrics,
    }
    save_json(os.path.join(output_dir, "final_model_metrics.json"), final_payload)

    for param_name, ordered_values in param_grid.items():
        for metric in ALL_METRICS:
            profile = build_best_profile(results, param_name, ordered_values, metric)
            profile_path = os.path.join(profiles_dir, f"{param_name}__{metric}__best_profile")
            profile_csv = f"{profile_path}.csv"
            profile_png = f"{profile_path}.png"
            profile.to_csv(profile_csv, index=False)
            plot_parameter_profile(profile, param_name, metric, profile_png)

    if pairwise_heatmaps:
        for row_param, col_param in itertools.combinations(param_grid, 2):
            row_values = param_grid[row_param]
            col_values = param_grid[col_param]
            for metric in ALL_METRICS:
                pair_df = model_utils.build_pairwise_best_table(results, row_param, row_values, col_param, col_values, metric)
                pair_path = os.path.join(heatmaps_dir, f"{row_param}__vs__{col_param}__{metric}")
                pair_csv = f"{pair_path}.csv"
                pair_png = f"{pair_path}.png"
                pair_df.to_csv(pair_csv, index=False)
                plot_heatmap(pair_df, row_param, col_param, row_values, col_values, metric, pair_png)

    print(f"Finished. Results saved to: {output_dir}")


if __name__ == "__main__":
    run_search(
        csv_path="../../data/processed/merged_out.csv",
        target_col="brake_torque",
        output_dir="outputs/random_forest_fast_grid_out_refined",
        grid_profile="refined",
        test_size=0.15,
        val_size=0.15,
        random_state=42,
        search_jobs=14,
        top_k=25,
        pairwise_heatmaps=True,
        cast_float32=False,
        parallel_verbose=10,
    )
