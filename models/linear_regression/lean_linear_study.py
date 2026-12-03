"""Run the feature ablation, bounds, and final model studies."""

import csv
import sys
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Support running this file directly as well as importing it as a package
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.linear_regression"

from models import model_utils

from .config import (
    BASE_AUGMENT_FEATURES,
    FEATURE_COLUMNS,
    FINAL_BOUNDS,
    FULL_THROTTLE_ANGLE,
    TARGET_COLUMN,
    study_settings,
)
from .model_factory import get_xy, load_dataset, save_splits, split_dataset
from .study_features import LeanLinearFeatureBuilder
from .study_plots import save_model_residual_graphs

BASELINE = "baseline_raw_ols"
BOUND_METRICS = tuple(
    f"{split}_{metric}" for split in ("val", "test") for metric in ("rmse", "mae", "r2")
)


def make_pipeline(engineered_features, dropped_features=()):
    return Pipeline([
        ("features", LeanLinearFeatureBuilder(
            dropped_base_features=dropped_features,
            added_engineered_features=engineered_features,
        )),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])


def load_study_data(csv_path):
    df = load_dataset(csv_path)
    if "THROTTLE_ANGLE" in df.columns:
        df = df.loc[df["THROTTLE_ANGLE"] == FULL_THROTTLE_ANGLE]
    return df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)


def prepare_splits(df, output_dir=None):
    frames = split_dataset(df)
    if output_dir is not None:
        save_splits(output_dir, *frames)
    return {name: get_xy(frame) for name, frame in zip(("train", "val", "test"), frames)}


def evaluate_model(
    name, pipeline, splits, output_dir, *, overlay_dir=None,
    save_feature_data=True, plots=True,
):
    model_dir = output_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    pipeline.fit(*splits["train"])

    scores = {"model": name}
    for split, (X, y) in splits.items():
        predictions = pipeline.predict(X)
        metrics = model_utils.regression_metrics(y, predictions)
        scores.update({f"{split}_{metric}": value for metric, value in metrics.items()})
        model_utils.save_predictions(y, predictions, model_dir / f"{split}_predictions.csv")

        if plots:
            folder = f"{split}_residual_graphs"
            overlay = overlay_dir / folder / "feature_residual_data.csv" if overlay_dir else None
            save_model_residual_graphs(
                model=pipeline, X_raw=X, y_true=y, preds=predictions, output_dir=model_dir / folder,
                baseline_overlay_csv=overlay, save_feature_data=save_feature_data,
            )

    feature_names = pipeline.named_steps["features"].get_feature_names_out()
    pd.DataFrame({"feature": feature_names}).to_csv(model_dir / "used_features.csv", index=False)
    model_utils.save_coefficients(pipeline, model_dir / "coefficients.csv")
    summary = "".join(f"{key}={value}\n" for key, value in scores.items())
    (model_dir / "summary.txt").write_text(summary, encoding="utf-8")
    return scores


def evaluate_experiment(
    experiment, *, base_features, splits, output_dir, save_feature_data, plots,
):
    experiment_type, feature = experiment
    dropped = []
    engineered = base_features
    if experiment_type == "drop_raw":
        dropped = [feature]
    elif experiment_type == "drop_baseline_engineered":
        engineered = [name for name in base_features if name != feature]
    elif experiment_type == "add_engineered":
        engineered = [*base_features, feature]
    else:
        raise ValueError(f"Unknown experiment type: {experiment_type}")

    name = f"{experiment_type}__{model_utils.sanitize_filename(feature)}"
    scores = evaluate_model(
        name, make_pipeline(engineered, dropped), splits, output_dir,
        overlay_dir=output_dir / BASELINE if save_feature_data else None,
        save_feature_data=save_feature_data, plots=plots,
    )
    return {"experiment_type": experiment_type, "feature_name": feature, **scores}


def add_deltas(row, baseline):
    row.update({f"delta_{key}": row[key] - baseline[key] for key in BOUND_METRICS})


def run_feature_study(csv_path, output_dir, phase, *, workers=1, plots=True):
    settings = study_settings()[phase]
    base_features = settings["base_features"]
    save_feature_data = phase[:8] not in {"phase_01", "phase_02"}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = prepare_splits(load_dataset(csv_path), output_dir)
    baseline = evaluate_model(
        BASELINE, make_pipeline(base_features), splits, output_dir,
        save_feature_data=save_feature_data, plots=plots,
    )
    rows = [{"experiment_type": "baseline", "feature_name": "", **baseline}]

    run_experiment = partial(
        evaluate_experiment, base_features=base_features, splits=splits,
        output_dir=output_dir, save_feature_data=save_feature_data, plots=plots,
    )
    experiments = [tuple(experiment) for experiment in settings["experiments"]]
    unique_experiments = list(dict.fromkeys(experiments))
    if workers == 1:
        experiment_rows = list(map(run_experiment, unique_experiments))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            experiment_rows = list(pool.map(run_experiment, unique_experiments))

    # Phases 05 and 06 reported some experiments twice. Fit each model only once
    by_experiment = dict(zip(unique_experiments, experiment_rows))
    rows.extend(by_experiment[experiment] for experiment in experiments)
    for row in rows:
        add_deltas(row, baseline)
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "feature_study_results.csv", index=False)
    save_ranked_reports(results, output_dir, settings['reports'])
    return results


def save_ranked_reports(results, output_dir, report_settings):
    # rebuild the original report layouts from fresh metrics
    models = results.drop_duplicates("model").set_index("model", drop=False)
    for name, settings in report_settings.items():
        rows = models.loc[settings["models"]]
        filename = output_dir / f"{name}_ranked_by_val_rmse.csv"
        line_ending = "\r\n" if settings.get("line_ending") == "CRLF" else "\n"
        if settings["columns"] == "full":
            rows.to_csv(filename, index=False, lineterminator=line_ending)
            continue

        columns = ["experiment_type", "feature_name", "model"]
        if settings["columns"] == "validation":
            columns.extend(["val_rmse", "val_mae", "val_r2"])
        columns.extend(["delta_val_rmse", "delta_val_mae", "delta_val_r2"])

        cell_precision = {
            (row, column): decimals
            for row, column, decimals in settings.get("decimal_places", [])
        }
        blanks = [""] * settings.get("blank_columns", 0)
        with filename.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator=line_ending)
            writer.writerow(columns + blanks)
            for index, row in enumerate(rows[columns].itertuples(index=False, name=None)):
                formatted = list(row[:3])
                for column, value in zip(columns[3:], row[3:]):
                    decimals = cell_precision.get((index, column), 2)
                    rounded = round(value, decimals) or 0.0
                    formatted.append(f"{rounded:.{decimals}f}")
                writer.writerow(formatted + blanks)


def score_bounds(df):
    splits = prepare_splits(df)
    model = make_pipeline(BASE_AUGMENT_FEATURES)
    model.fit(*splits["train"])
    scores = {}
    for name in ("val", "test"):
        X, y = splits[name]
        metrics = model_utils.regression_metrics(y, model.predict(X))
        scores.update({f"{name}_{metric}": value for metric, value in metrics.items()})
    return scores


def test_feature_bounds(csv_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_study_data(csv_path)
    baseline = score_bounds(df)
    baseline_columns = {f"baseline_{key}": value for key, value in baseline.items()}
    cases = study_settings()["phase_08_parameter_bounds_study"]["bound_cases"]
    rows = []
    for feature, case in cases:
        minimum = FINAL_BOUNDS[feature]["min"] if case != "max_only" else None
        maximum = FINAL_BOUNDS[feature]["max"] if case != "min_only" else None
        subset = model_utils.apply_all_bounds(df, {feature: {"min": minimum, "max": maximum}})
        enough_rows = len(subset) >= 100
        scores = score_bounds(subset) if enough_rows else dict.fromkeys(BOUND_METRICS, np.nan)
        row = {
            "experiment_type": "bound_feature",
            "feature_name": feature,
            "bound_case": case,
            "bound_min": minimum,
            "bound_max": maximum,
            "n_rows_after_bound": len(subset),
            "rows_removed": len(df) - len(subset),
            "status": "ok" if enough_rows else "skipped_too_few_rows",
            "model": "base_augmented_ols",
            **scores,
            **baseline_columns,
        }
        add_deltas(row, baseline)
        rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "feature_bound_study.csv", index=False)
    # the archived ranking groups the bound cases and displays two decimal places
    ranking = pd.concat([
        results.loc[results["bound_case"] == case].sort_values(["delta_val_rmse", "delta_val_mae"])
        for case in ("both", "max_only", "min_only")
    ])
    ranking = ranking.loc[:, [column for column in ranking if "test_" not in column]]
    numeric_columns = ranking.select_dtypes(include="number").columns
    rounded = ranking[numeric_columns].astype(float).round(2)
    ranking[numeric_columns] = rounded.mask(rounded == 0, 0.0)
    ranking.to_csv(
        output_dir / "feature_bound_ranked_by_val_rmse.csv", index=False, float_format="%.2f",
    )
    return results


def train_single_bounded_model(csv_path, output_dir, bounds=None, *, plots=True):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if bounds is None:
        bounds = FINAL_BOUNDS
    df = model_utils.apply_all_bounds(load_study_data(csv_path), bounds).reset_index(drop=True)
    if len(df) < 100:
        raise ValueError(f"Too few rows remain after bounds: {len(df)}")
    splits = prepare_splits(df, output_dir)
    scores = evaluate_model(
        "final_bounded_single_model", make_pipeline(BASE_AUGMENT_FEATURES),
        splits, output_dir, plots=plots,
    )
    pd.DataFrame([{"feature": feature, **limits} for feature, limits in bounds.items()]).to_csv(
        output_dir / "applied_bounds.csv", index=False,
    )
    return scores


if __name__ == "__main__":
    from .config import DATASET_PATH, OUTPUT_DIR

    train_single_bounded_model(DATASET_PATH, OUTPUT_DIR / "phase_09_final_bounded_model")
