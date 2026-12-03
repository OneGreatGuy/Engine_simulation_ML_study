#!/usr/bin/env python3
import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
from joblib import Parallel, delayed
import itertools
import os

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import ParameterGrid


GRID_PROFILES = {
    "quick": {
        "n_estimators": [100, 300, 600],
        "learning_rate": [0.03, 0.1, 0.2],
        "max_depth": [2, 3, 4],
        "min_samples_leaf": [1, 2, 4],
        "min_samples_split": [2, 4, 8],
        "subsample": [0.6, 0.8, 1.0],
    },
    "default": {
        "n_estimators": [100, 200, 400, 800],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "max_depth": [2, 3, 4, 5],
        "min_samples_leaf": [1, 2, 4, 8],
        "min_samples_split": [2, 4, 8, 16],
        "subsample": [0.6, 0.8, 1.0],
    },
    "wide": {
        "n_estimators": [100, 200, 300, 400, 600, 800],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1, 0.2],
        "max_depth": [2, 3, 4, 5, 6],
        "min_samples_leaf": [1, 2, 3, 4, 6, 8],
        "min_samples_split": [2, 4, 6, 8, 12, 16],
        "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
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
        "loss": "squared_error",
        "criterion": "friedman_mse",
        "random_state": random_state,
    }


evaluate_single_config = partial(
    model_utils.evaluate_single_config,
    model_class=GradientBoostingRegressor,
)


def run_full_grid_search(
    prepared,
    param_grid,
    base_params,
    search_jobs,
    verbose_every=0,
    parallel_verbose=10,
):
    grid = list(ParameterGrid(param_grid))
    total = len(grid)
    print(f"Running {total} configurations for Gradient Boosting...")

    if verbose_every <= 0:
        verbose_every = max(1, total // 20)

    delayed_jobs = [
        delayed(evaluate_single_config)(i, combo, base_params, prepared)
        for i, combo in enumerate(grid, start=1)
    ]

    results = Parallel(
        n_jobs=search_jobs,
        backend="loky",
        verbose=parallel_verbose,
    )(delayed_jobs)

    progress_indices = list(range(0, total, verbose_every))
    if progress_indices and progress_indices[-1] != total - 1:
        progress_indices.append(total - 1)

    for index in progress_indices:
        row = results[index]
        print(
            f"[gradient_boosting] {row['config_id']}/{total} "
            f"val_rmse={row['val_rmse']:.4f} "
            f"val_mae={row['val_mae']:.4f} "
            f"val_r2={row['val_r2']:.4f}"
        )

    return pd.DataFrame(results)


fit_final_model_and_score = partial(
    model_utils.fit_final_model_and_score,
    model_class=GradientBoostingRegressor,
)


build_best_profile = partial(model_utils.build_best_profile, score_prefixes=('val',))


plot_parameter_profile = partial(
    model_utils.plot_parameter_profile,
    model_title='Gradient Boosting',
    score_prefixes=('val',),
)


plot_heatmap = partial(model_utils.plot_grid_heatmap, model_title='Gradient Boosting')


save_json = partial(model_utils.save_json, numpy_values=True)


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
    cast_float32,
    search_jobs,
    parallel_verbose,
):
    profile_dir = os.path.join(output_dir, "parameter_profiles")
    heatmap_dir = os.path.join(output_dir, "pairwise_heatmaps")
    model_utils.ensure_dir(output_dir)
    model_utils.ensure_dir(profile_dir)
    model_utils.ensure_dir(heatmap_dir)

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
        "top_k": top_k,
        "pairwise_heatmaps": pairwise_heatmaps,
        "cast_float32": cast_float32,
        "search_jobs": search_jobs,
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
        search_jobs=search_jobs,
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

    best_final_idx = model_utils.choose_best_index(results, "val_rmse")
    best_final_row = results.loc[best_final_idx].to_dict()

    final_params = dict(base)
    for key in param_grid:
        final_params[key] = best_final_row[key]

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
            profile_csv = os.path.join(profile_dir, f"{param_name}__{metric}__best_profile.csv")
            profile_png = os.path.join(profile_dir, f"{param_name}__{metric}__best_profile.png")
            profile.to_csv(profile_csv, index=False)
            plot_parameter_profile(profile, param_name, metric, profile_png)

    if pairwise_heatmaps:
        for row_param, col_param in itertools.combinations(param_grid, 2):
            row_values = param_grid[row_param]
            col_values = param_grid[col_param]
            for metric in ALL_METRICS:
                pair_df = model_utils.build_pairwise_best_table(results, row_param, row_values, col_param, col_values, metric)
                pair_csv = os.path.join(heatmap_dir, f"{row_param}__vs__{col_param}__{metric}.csv")
                pair_png = os.path.join(heatmap_dir, f"{row_param}__vs__{col_param}__{metric}.png")
                pair_df.to_csv(pair_csv, index=False)
                plot_heatmap(pair_df, row_param, col_param, row_values, col_values, metric, pair_png)

    print(f"Finished. Results saved to: {output_dir}")


if __name__ == "__main__":
    run_search(
        csv_path="../../data/processed/merged_out.csv",
        target_col="brake_torque",
        output_dir="outputs/gradient_boosting_fast_grid_out",
        grid_profile="default",
        test_size=0.15,
        val_size=0.15,
        random_state=42,
        top_k=25,
        pairwise_heatmaps=True,
        cast_float32=False,
        search_jobs=14,
        parallel_verbose=10,
    )
