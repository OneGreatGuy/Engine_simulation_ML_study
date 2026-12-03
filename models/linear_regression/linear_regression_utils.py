"""Shared feature construction and repeated training-size studies."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from models import model_utils

from .config import DATASET_PATH
from .study_features import shared_engineered_features


def run_one_sweep(
    df, *, run_id, target_column, base_random_state, val_fraction, test_fraction,
    feature_columns, evaluate_single_fraction, count_all_rows=False,
):
    run_seed = base_random_state + run_id
    train_df, val_df, test_df = model_utils.split_dataframes(
        df, random_state=run_seed, val_fraction=val_fraction, test_fraction=test_fraction
    )
    X_train = train_df[feature_columns].copy()
    y_train = train_df[target_column].copy()
    X_val = val_df[feature_columns].copy().reset_index(drop=True)
    y_val = val_df[target_column].copy().reset_index(drop=True)

    rows = []
    for fraction in range(5, 101):
        row = evaluate_single_fraction(
            X_train_full=X_train, y_train_full=y_train, X_val=X_val, y_val=y_val,
            fraction_pct=fraction, subset_seed=run_seed * 1000 + fraction,
        )
        row["run_id"] = run_id
        row["run_seed"] = run_seed
        row["n_train_full"] = len(X_train)
        row["n_val"] = len(X_val)
        row["n_test"] = len(test_df)
        if count_all_rows:
            row["n_rows_fit_total"] = len(df)
            row["n_rows_fit_used"] = max(2, min(len(df), int(round(len(df) * fraction / 100.0))))
        rows.append(row)

    axis = "n_rows_fit_used" if count_all_rows else "n_train_used"
    results = pd.DataFrame(rows).sort_values(axis).reset_index(drop=True)
    results = model_utils.add_derivative_columns(results, x_column=axis)
    return results, train_df, val_df, test_df


def save_run_metadata(
    output_dir, target_column, train_rows_per_run, val_rows_per_run, test_rows_per_run,
    n_rows_after_bounds, n_runs, random_state, val_fraction, test_fraction,
    throttle_angle, csv_path, *, feature_columns, engineered_features, bounds,
):
    pd.DataFrame({"feature": feature_columns + engineered_features}).to_csv(
        output_dir / "used_features.csv", index=False
    )
    if bounds is None:
        return

    pd.DataFrame([
        {"feature": feature, "min": limits["min"], "max": limits["max"]}
        for feature, limits in bounds.items()
    ]).to_csv(output_dir / "applied_bounds.csv", index=False)

    pd.DataFrame([
        {"item": "csv_path", "value": Path(csv_path).name},
        {"item": "target_column", "value": target_column},
        {"item": "random_state", "value": random_state},
        {"item": "n_runs", "value": n_runs},
        {"item": "val_fraction", "value": val_fraction},
        {"item": "test_fraction", "value": test_fraction},
        {"item": "throttle_angle_filter", "value": throttle_angle},
        {"item": "n_rows_after_bounds", "value": n_rows_after_bounds},
        {"item": "n_train_per_run", "value": train_rows_per_run},
        {"item": "n_val_per_run", "value": val_rows_per_run},
        {"item": "n_test_per_run", "value": test_rows_per_run},
    ]).to_csv(output_dir / "run_summary.csv", index=False)


def run_training_size_sweep(
    csv_path, output_dir, target_column, random_state, val_fraction, test_fraction,
    throttle_angle, n_runs, *, load_and_prepare_dataset, evaluate_single_fraction,
    feature_columns, engineered_features, bounds, count_all_rows=False,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_and_prepare_dataset(
        csv_path=csv_path, target_column=target_column, bounds=bounds,
        throttle_angle=throttle_angle,
    )
    all_runs_dir = output_dir / "all_runs"
    all_runs_dir.mkdir(parents=True, exist_ok=True)
    derivative_dir = output_dir / "per_run_derivative_plots"
    derivative_dir.mkdir(parents=True, exist_ok=True)

    axis = "n_rows_fit_used" if count_all_rows else "n_train_used"
    plot_options = dict(x_column=axis)
    if count_all_rows:
        plot_options.update(
            x_label="Total rows that fit bounds/filtering",
            x_description="total rows that fit",
        )

    per_run_results = []
    first_train = first_val = first_test = None
    for run_id in range(1, n_runs + 1):
        results, train, val, test = run_one_sweep(
            df, run_id=run_id, target_column=target_column,
            base_random_state=random_state, val_fraction=val_fraction,
            test_fraction=test_fraction, feature_columns=feature_columns,
            evaluate_single_fraction=evaluate_single_fraction, count_all_rows=count_all_rows,
        )
        if first_train is None:
            first_train, first_val, first_test = train.copy(), val.copy(), test.copy()
        per_run_results.append(results)
        results.to_csv(all_runs_dir / f"run_{run_id:02d}_results.csv", index=False)
        for metric in ("mae", "rmse", "r2"):
            model_utils.plot_training_size_derivative(
                results, metric_name=metric,
                output_path=derivative_dir / f"run_{run_id:02d}_{metric}_derivative.png",
                title_prefix=f"Run {run_id:02d}", **plot_options,
            )
        message = (
            f"Finished run {run_id:02d}/{n_runs}: "
            f"n_train={len(train)}, n_val={len(val)}, n_test={len(test)}"
        )
        if count_all_rows:
            message += f", total_fit_rows={len(df)}"
        print(message)

    all_runs = pd.concat(per_run_results, ignore_index=True)
    all_runs.to_csv(output_dir / "all_runs_results.csv", index=False)
    metrics = [
        "train_mae", "train_rmse", "train_r2", "val_mae", "val_rmse", "val_r2",
        "d_train_mae_dn", "d_train_rmse_dn", "d_train_r2_dn",
        "d_val_mae_dn", "d_val_rmse_dn", "d_val_r2_dn",
    ]
    keys = [axis, "train_fraction_pct"]
    grouped = all_runs.groupby(keys, as_index=False)[metrics]
    averages = grouped.mean().sort_values(axis).reset_index(drop=True)
    deviations = grouped.std(ddof=0).sort_values(axis).reset_index(drop=True)
    deviations = deviations.rename(columns={metric: f"{metric}_std" for metric in metrics})
    averages = averages.merge(deviations, on=keys, how="left")
    averages["n_runs"] = n_runs
    if count_all_rows:
        averages["n_rows_fit_total"] = len(df)
    averages.to_csv(output_dir / "average_results.csv", index=False)
    for metric in ("mae", "rmse", "r2"):
        model_utils.plot_training_size_metric(
            averages, metric_name=metric,
            output_path=output_dir / f"average_training_size_vs_{metric}.png",
            title_prefix=f"Average across {n_runs} runs", **plot_options,
        )

    if first_train is not None and first_val is not None and first_test is not None:
        first_train.to_csv(output_dir / "example_run_train_split.csv", index=False)
        first_val.to_csv(output_dir / "example_run_val_split.csv", index=False)
        first_test.to_csv(output_dir / "example_run_test_split.csv", index=False)
        save_run_metadata(
            output_dir, target_column, len(first_train), len(first_val), len(first_test),
            len(df), n_runs, random_state, val_fraction, test_fraction, throttle_angle,
            csv_path, feature_columns=feature_columns, engineered_features=engineered_features,
            bounds=bounds,
        )
    return all_runs, averages


class TrainingSizeFeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, raw_features, engineered_features, eps=1e-8):
        self.raw_features = raw_features
        self.engineered_features = engineered_features
        self.eps = eps

    def fit(self, X, y=None):
        self._validate_input(X)
        built = self._build_features(X)
        self.feature_names_out_ = built.columns.to_numpy()
        return self

    def transform(self, X):
        self._validate_input(X)
        return self._build_features(X)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def _validate_input(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureBuilder expects a pandas DataFrame.")

        missing = sorted(set(self.raw_features) - set(X.columns))
        if missing:
            raise ValueError(f"Missing required raw feature columns: {missing}")

    def _build_features(self, X):
        df = X.copy()
        out = df[list(self.raw_features)].copy()
        feature_map = shared_engineered_features(df, self.eps)

        missing_engineered = sorted(set(self.engineered_features) - set(feature_map))
        if missing_engineered:
            raise ValueError(
                "Requested engineered features were not available: "
                f"{missing_engineered}"
            )

        for feature in self.engineered_features:
            out[feature] = feature_map[feature]

        return out

def parse_training_size_args(*, output_dir, target_column, random_state, throttle_angle, n_runs):
    parser = argparse.ArgumentParser(
        description=(
            "Run a bounded linear-regression training-size sweep from 5% to 100% in 1% increments, "
            "repeat it multiple times, save averaged metric curves, and save derivative plots for each run."
        )
    )
    parser.add_argument("--csv-path", default=DATASET_PATH, help="Path to the input CSV file.")
    parser.add_argument(
        "--output-dir",
        default=output_dir,
        help="Directory where results and graphs will be saved.",
    )
    parser.add_argument(
        "--target-column",
        default=target_column,
        help="Target column name. Defaults to 'brake_torque'.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=random_state,
        help="Base random seed used for the 10 repeated runs.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Fraction of the bounded dataset used for validation.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.15,
        help="Fraction of the bounded dataset reserved as test holdout.",
    )
    parser.add_argument(
        "--throttle-angle",
        type=float,
        default=throttle_angle,
        help=(
            "If THROTTLE_ANGLE exists, keep only rows at this value. "
            "Set to a negative value to disable the filter."
        ),
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=n_runs,
        help="Number of repeated sweeps to run. Defaults to 10.",
    )
    return parser.parse_args()

