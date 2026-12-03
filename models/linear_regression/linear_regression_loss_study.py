import sys
from functools import partial
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LinearRegression, QuantileRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Support running this file directly as well as importing it as a package
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.linear_regression"

from models import model_utils

from .linear_regression_utils import TrainingSizeFeatureBuilder
from .config import (
    BASE_AUGMENT_FEATURES as ENGINEERED_FEATURES,
    DATASET_PATH,
    EPS,
    FEATURE_COLUMNS as RAW_FEATURES,
    OUTPUT_DIR as SAVED_OUTPUTS,
    RANDOM_STATE,
    TARGET_COLUMN,
)



# User-configurable settings
CSV_PATH = DATASET_PATH
OUTPUT_DIR = (SAVED_OUTPUTS / "followup_loss_comparison")

TEST_SIZE = 0.15
VAL_SIZE = 0.15


load_dataset = partial(
    model_utils.load_tabular_dataset,
    feature_columns=RAW_FEATURES,
    target_column=TARGET_COLUMN,
    drop_missing=True,
)


split_dataset = partial(
    model_utils.split_xy_dataset,
    feature_columns=RAW_FEATURES,
    drop_missing_target=False,
    missing_target_message="Target column '{target_col}' not found in dataframe.",
)


compute_metrics = partial(model_utils.regression_metrics, metric_names=('mae', 'rmse', 'r2'))


def make_pipeline(estimator):
    return Pipeline(
        steps=[
            ("features", TrainingSizeFeatureBuilder(RAW_FEATURES, ENGINEERED_FEATURES, eps=EPS)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def evaluate_model(
    *,
    model_name,
    training_objective,
    pipeline,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    output_dir,
):
    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    pipeline.fit(X_train, y_train)

    used_features = pipeline.named_steps["features"].get_feature_names_out()
    pd.DataFrame({"feature": used_features}).to_csv(model_dir / "used_features.csv", index=False)

    summary = {"model_name": model_name, "training_objective": training_objective}
    for split, filename, X, y in (
        ("val", "validation_predictions.csv", X_val, y_val),
        ("test", "test_predictions.csv", X_test, y_test),
    ):
        predictions = pipeline.predict(X)
        model_utils.save_predictions(y, predictions, model_dir / filename)
        summary.update({f"{split}_{key}": value for key, value in compute_metrics(y, predictions).items()})

    with open(model_dir / "summary.txt", "w", encoding="utf-8") as f:
        for k, v in summary.items():
            f.write(f"{k}={v}\n")

    return summary


def run_loss_comparison(csv_path=CSV_PATH, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    model_utils.ensure_dir(output_dir)

    df = load_dataset(csv_path)

    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        df=df,
        target_col=TARGET_COLUMN,
        test_size=TEST_SIZE,
        val_size=VAL_SIZE,
        random_state=RANDOM_STATE,
    )

    X_train.to_csv(output_dir / "X_train_raw.csv", index=False)
    X_val.to_csv(output_dir / "X_val_raw.csv", index=False)
    X_test.to_csv(output_dir / "X_test_raw.csv", index=False)
    y_train.to_csv(output_dir / "y_train.csv", index=False)
    y_val.to_csv(output_dir / "y_val.csv", index=False)
    y_test.to_csv(output_dir / "y_test.csv", index=False)

    models = [
        (
            "linear_squared_error",
            "squared_error",
            LinearRegression(),
        ),
        (
            "linear_mae",
            "mae",
            QuantileRegressor(
                quantile=0.5,
                alpha=0.0,
                solver="highs",
            ),
        ),
        (
            "linear_huber",
            "huber",
            HuberRegressor(
                epsilon=1.35,
                alpha=0.0,
                max_iter=5000,
            ),
        ),
    ]

    summary_rows = []

    for model_name, objective, estimator in models:
        print(f"Training {model_name}...")
        pipeline = make_pipeline(estimator=estimator)

        row = evaluate_model(
            model_name=model_name,
            training_objective=objective,
            pipeline=pipeline,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            output_dir=output_dir,
        )
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "loss_comparison_summary.csv", index=False)

    long_rows = [
        {
            "model_name": row["model_name"],
            "training_objective": row["training_objective"],
            "dataset": dataset,
            **{metric: row[f"{split}_{metric}"] for metric in ("mae", "rmse", "r2")},
        }
        for row in summary_rows
        for split, dataset in (("val", "validation"), ("test", "test"))
    ]
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(output_dir / "loss_comparison_long.csv", index=False)

    for dataset in ("validation", "test"):
        for metric in ("mae", "rmse", "r2"):
            model_utils.plot_metric_for_dataset(
                long_df,
                dataset_name=dataset,
                metric_name=metric,
                output_path=output_dir / f"{dataset}_{metric}.png",
            )

    print(f"Saved loss comparison to {output_dir}")
    return summary_df, long_df


if __name__ == "__main__":
    matplotlib.use("Agg")
    run_loss_comparison()
