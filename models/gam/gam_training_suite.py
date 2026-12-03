#!/usr/bin/env python3
"""
GAM training suite for tabular numeric regression.

uses all non-target columns (or FEATURE_COLUMNS) as predictors
sweeps over n_splines and lambda values
trains one pyGAM model for each grid point
computes MAE, RMSE, and R2 on train and validation splits
writes a CSV of all results
saves 6 heatmaps:
    - train_mae_heatmap.png
    - train_rmse_heatmap.png
    - train_r2_heatmap.png
    - val_mae_heatmap.png
    - val_rmse_heatmap.png
    - val_r2_heatmap.png
"""

import sys
import itertools
from pathlib import Path
from functools import partial
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
from models.gam import gam_utils
import json
import pandas as pd
from sklearn.model_selection import train_test_split


CSV_PATH = "../../data/processed/merged_out.csv"
TARGET_COLUMN = "brake_torque"
FEATURE_COLUMNS = None
OUTPUT_DIR = "outputs/gan_test_2"
DROP_MISSING_ROWS = True

# Data split
VALIDATION_FRACTION = 0.20
RANDOM_STATE = 42
SHUFFLE_DATA = True

N_SPLINES_MIN = 5
N_SPLINES_MAX = 10
N_SPLINES_STEP = 1

LAMBDA_MIN = 0.001
LAMBDA_MAX = 1
LAMBDA_STEP = 0.1

DISTRIBUTION_FAMILY = "normal"
LINK_FUNCTION = "identity"
SPLINE_BASIS = "ps"
SPLINE_ORDER = 3
MAX_ITER = 200
TOL = 1e-4
VERBOSE = False
FIT_INTERCEPT = True

INTERACTION_TERMS = []


compute_regression_metrics = partial(
    model_utils.regression_metrics,
    metric_names=('mae', 'rmse', 'r2'),
)


def load_dataset(csv_path, target_column, feature_columns):
    df = pd.read_csv(csv_path)

    if target_column not in df.columns:
        raise KeyError(f"TARGET_COLUMN '{target_column}' not found in CSV columns")

    if feature_columns is None:
        features = [c for c in df.columns if c != target_column]
    else:
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            raise KeyError(f"FEATURE_COLUMNS contains columns not found in CSV: {missing}")
        features = list(feature_columns)

    X, y, numeric_df = gam_utils.prepare_xy(
        df, features, target_column, drop_missing_rows=DROP_MISSING_ROWS,
    )
    return X, y, features, numeric_df


build_gam = partial(
    gam_utils.build_gam,
    distribution=DISTRIBUTION_FAMILY, link=LINK_FUNCTION,
    fit_intercept=FIT_INTERCEPT, max_iter=MAX_ITER, tol=TOL, verbose=VERBOSE,
)


def run_sweep():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y, feature_names, cleaned_df = load_dataset(
        csv_path=CSV_PATH,
        target_column=TARGET_COLUMN,
        feature_columns=FEATURE_COLUMNS,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_FRACTION,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE_DATA,
    )

    n_splines_values = model_utils.inclusive_int_range(N_SPLINES_MIN, N_SPLINES_MAX, N_SPLINES_STEP)
    lam_values = model_utils.inclusive_float_range(LAMBDA_MIN, LAMBDA_MAX, LAMBDA_STEP)

    results = []

    for lam, n_splines in itertools.product(lam_values, n_splines_values):
        model = build_gam(
            feature_names=feature_names, n_splines=n_splines, lam=lam,
            spline_basis=SPLINE_BASIS, spline_order=SPLINE_ORDER,
            interaction_terms=INTERACTION_TERMS,
        )
        train_metrics, val_metrics = gam_utils.fit_and_score(
            model, X_train, y_train, X_val, y_val,
            metric_function=compute_regression_metrics,
        )
        results.append(gam_utils.sweep_row(n_splines, lam, train_metrics, val_metrics))

    results_df = pd.DataFrame(results)
    results_csv = output_dir / "gam_sweep_results.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"Saved results table to: {results_csv}")

    config_payload = {
        "CSV_PATH": CSV_PATH,
        "TARGET_COLUMN": TARGET_COLUMN,
        "FEATURE_COLUMNS": FEATURE_COLUMNS,
        "VALIDATION_FRACTION": VALIDATION_FRACTION,
        "RANDOM_STATE": RANDOM_STATE,
        "SHUFFLE_DATA": SHUFFLE_DATA,
        "N_SPLINES_MIN": N_SPLINES_MIN,
        "N_SPLINES_MAX": N_SPLINES_MAX,
        "N_SPLINES_STEP": N_SPLINES_STEP,
        "LAMBDA_MIN": LAMBDA_MIN,
        "LAMBDA_MAX": LAMBDA_MAX,
        "LAMBDA_STEP": LAMBDA_STEP,
        "DISTRIBUTION_FAMILY": DISTRIBUTION_FAMILY,
        "LINK_FUNCTION": LINK_FUNCTION,
        "SPLINE_BASIS": SPLINE_BASIS,
        "SPLINE_ORDER": SPLINE_ORDER,
        "MAX_ITER": MAX_ITER,
        "TOL": TOL,
        "FIT_INTERCEPT": FIT_INTERCEPT,
        "INTERACTION_TERMS": INTERACTION_TERMS,
        "FEATURE_NAMES_USED": feature_names,
    }

    config_json = output_dir / "run_config.json"
    config_json.write_text(json.dumps(config_payload, indent=2))

    # Identify best config by validation RMSE.
    ok_df = results_df[results_df["status"] == "ok"].copy()
    best_row = ok_df.loc[ok_df["val_rmse"].idxmin()].to_dict()
    best_json = output_dir / "best_by_val_rmse.json"
    best_json.write_text(json.dumps(best_row, indent=2, default=str))
    print(f"Saved best-by-validation-RMSE config to: {best_json}")
    print("Best validation RMSE row:")
    print(pd.Series(best_row).to_string())

    metric_specs = [
        ("train_mae", "Train MAE"),
        ("train_rmse", "Train RMSE"),
        ("train_r2", "Train R²"),
        ("val_mae", "Validation MAE"),
        ("val_rmse", "Validation RMSE"),
        ("val_r2", "Validation R²"),
    ]

    for metric_column, title in metric_specs:
        gam_utils.save_metric_heatmap(
            results_df=results_df,
            metric_column=metric_column,
            metric_title=title,
            n_splines_values=n_splines_values,
            lam_values=lam_values,
            output_path=output_dir / f"{metric_column}_heatmap.png",
        )


if __name__ == "__main__":
    run_sweep()
