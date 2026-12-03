import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
import itertools
import os
import pandas as pd

GRID_PROFILES = {
    "default": {
        "n_estimators": [100, 200, 400, 800],
        "max_depth": [4, 6, 8, 12, None],
        "min_samples_leaf": [1, 2, 4, 8],
        "min_samples_split": [2, 4, 8, 16],
        "max_features": ["sqrt", "log2", 0.5, 1.0],
    }
}

OPTIMIZE_DIRECTION = {
    "mae": "min",
    "rmse": "min",
    "r2": "max",
}

ALL_METRICS = ["mae", "rmse", "r2"]


label_value = partial(model_utils.label_value, missing_as_none=True)

build_best_profile = partial(
    model_utils.build_best_profile,
    score_prefixes=('val',),
    match_missing=True,
)

plot_parameter_profile = partial(
    model_utils.plot_parameter_profile,
    model_title='Random Forest',
    score_prefixes=('val',),
)

build_pairwise_best_table = partial(model_utils.build_pairwise_best_table, match_missing=True)

plot_heatmap = partial(
    model_utils.plot_grid_heatmap,
    model_title='Random Forest',
    missing_as_none=True,
)

def main():
    output_dir = "outputs/random_forest_fast_grid_out"
    results_path = os.path.join(output_dir, "full_grid_results.csv")
    grid_profile = "default"

    results = pd.read_csv(results_path)

    profiles_dir = os.path.join(output_dir, "parameter_profiles")
    heatmaps_dir = os.path.join(output_dir, "pairwise_heatmaps")
    model_utils.ensure_dir(profiles_dir)
    model_utils.ensure_dir(heatmaps_dir)

    param_grid = GRID_PROFILES[grid_profile]
    for param_name, ordered_values in param_grid.items():
        for metric in ALL_METRICS:
            profile = build_best_profile(results, param_name, ordered_values, metric)
            profile_path = os.path.join(profiles_dir, f"{param_name}__{metric}__best_profile")
            profile_csv = f"{profile_path}.csv"
            profile_png = f"{profile_path}.png"
            profile.to_csv(profile_csv, index=False)
            plot_parameter_profile(profile, param_name, metric, profile_png)

    for row_param, col_param in itertools.combinations(param_grid, 2):
        row_values = param_grid[row_param]
        col_values = param_grid[col_param]
        for metric in ALL_METRICS:
            pair_df = build_pairwise_best_table(results, row_param, row_values, col_param, col_values, metric)
            pair_path = os.path.join(heatmaps_dir, f"{row_param}__vs__{col_param}__{metric}")
            pair_csv = f"{pair_path}.csv"
            pair_png = f"{pair_path}.png"
            pair_df.to_csv(pair_csv, index=False)
            plot_heatmap(pair_df, row_param, col_param, row_values, col_values, metric, pair_png)

    print("Recovered parameter profiles and pairwise heatmaps from saved CSV.")

if __name__ == "__main__":
    main()
