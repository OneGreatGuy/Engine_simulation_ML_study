#!/usr/bin/env python3
"""
Compare tree-based regressors under:
1) RandomForestRegressor with MAE splitting
2) RandomForestRegressor with squared-error splitting
3) GradientBoostingRegressor with Huber loss

Outputs:
- loss_comparison_summary.csv
- loss_comparison_long.csv
- validation_mae.png
- validation_rmse.png
- validation_r2.png
- test_mae.png
- test_rmse.png
- test_r2.png
"""
import os
import sys
from functools import partial
from pathlib import Path

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor


# User-configurable values
CSV_PATH = "../../data/processed/merged_out.csv"
TARGET_COL = "brake_torque"
OUTPUT_DIR = "outputs/forest_loss_value_comparison_out"

TEST_SIZE = 0.15
VAL_SIZE = 0.15
RANDOM_STATE = 42

# Random forest hyperparameters
N_ESTIMATORS = 300
MAX_DEPTH = 32
MAX_FEATURES = "sqrt"
MIN_SAMPLES_LEAF = 1
MIN_SAMPLES_SPLIT = 2

METRIC_NAMES = ("mae", "rmse", "r2")


split_dataset = partial(
    model_utils.split_xy_dataset,
    missing_target_message="Target column '{target_col}' not found in CSV.",
)


metric_bundle = partial(model_utils.regression_metrics, metric_names=METRIC_NAMES)


def evaluate_model(
    model_name,
    estimator_family,
    training_objective,
    model,
    X_train_t,
    X_val_t,
    X_test_t,
    y_train,
    y_val,
    y_test,
):
    model.fit(X_train_t, y_train)

    val_pred = model.predict(X_val_t)
    test_pred = model.predict(X_test_t)

    val_metrics = metric_bundle(y_val, val_pred)
    test_metrics = metric_bundle(y_test, test_pred)

    rows = []
    for dataset_name, metrics in [("validation", val_metrics), ("test", test_metrics)]:
        rows.append(
            {
                "model_name": model_name,
                "estimator_family": estimator_family,
                "training_objective": training_objective,
                "dataset": dataset_name,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
            }
        )
    return rows


def main():
    model_utils.ensure_dir(OUTPUT_DIR)

    print(f"Loading data from: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"Data shape: {df.shape}")

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        df=df,
        target_col=TARGET_COL,
        test_size=TEST_SIZE,
        val_size=VAL_SIZE,
        random_state=RANDOM_STATE,
    )

    preprocessor = model_utils.build_preprocessor(X_train)

    X_train_t = np.asarray(preprocessor.fit_transform(X_train))
    X_val_t = np.asarray(preprocessor.transform(X_val))
    X_test_t = np.asarray(preprocessor.transform(X_test))

    y_train_np = np.asarray(y_train)
    y_val_np = np.asarray(y_val)
    y_test_np = np.asarray(y_test)

    forest_params = dict(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        max_features=MAX_FEATURES,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        min_samples_split=MIN_SAMPLES_SPLIT,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    models = [
        (
            "rf_mae",
            "RandomForestRegressor",
            "absolute_error",
            RandomForestRegressor(
                criterion="absolute_error",
                **forest_params,
            ),
        ),
        (
            "rf_squared_error",
            "RandomForestRegressor",
            "squared_error",
            RandomForestRegressor(
                criterion="squared_error",
                **forest_params,
            ),
        ),
        (
            "gb_huber",
            "GradientBoostingRegressor",
            "huber",
            GradientBoostingRegressor(
                loss="huber",
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                min_samples_leaf=20,
                min_samples_split=10,
                subsample=0.8,
                max_features="sqrt",
                random_state=RANDOM_STATE,
                verbose=1,
            ),
        ),
    ]

    results_long = []

    for model_name, estimator_family, training_objective, model in models:
        print(f"Training: {model_name}")
        rows = evaluate_model(
            model_name=model_name,
            estimator_family=estimator_family,
            training_objective=training_objective,
            model=model,
            X_train_t=X_train_t,
            X_val_t=X_val_t,
            X_test_t=X_test_t,
            y_train=y_train_np,
            y_val=y_val_np,
            y_test=y_test_np,
        )
        results_long.extend(rows)

    long_df = pd.DataFrame(results_long)

    # save long-form CSV
    long_csv_path = os.path.join(OUTPUT_DIR, "loss_comparison_long.csv")
    long_df.to_csv(long_csv_path, index=False)

    # save wide summary CSV
    summary_df = (
        long_df.pivot(
            index=["model_name", "estimator_family", "training_objective"],
            columns="dataset",
            values=list(METRIC_NAMES),
        )
        .sort_index(axis=1)
        .reset_index()
    )

    summary_df.columns = [
        "_".join(col).strip("_") if isinstance(col, tuple) else col
        for col in summary_df.columns
    ]

    summary_csv_path = os.path.join(OUTPUT_DIR, "loss_comparison_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False)

    # Separate bar charts for validation and test metrics
    for dataset_name in ("validation", "test"):
        for metric_name in METRIC_NAMES:
            filename = f"{dataset_name}_{metric_name}.png"
            model_utils.plot_metric_for_dataset(
                long_df,
                dataset_name=dataset_name,
                metric_name=metric_name,
                output_path=os.path.join(OUTPUT_DIR, filename),
            )

    print(f"Done. Wrote results to: {OUTPUT_DIR}")
    print(f"Summary CSV: {summary_csv_path}")
    print(f"Long CSV:    {long_csv_path}")


if __name__ == "__main__":
    main()
