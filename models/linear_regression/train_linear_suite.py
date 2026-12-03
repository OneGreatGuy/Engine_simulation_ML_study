import sys
from pathlib import Path

# keep standalone execution working while using project-package imports
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
from models.linear_regression.config import DATASET_PATH, OUTPUT_DIR as SAVED_OUTPUTS


import pandas as pd

from models.linear_regression.config import MODEL_SPECS, RANDOM_STATE
from models.linear_regression.model_factory import get_xy, load_dataset, save_splits, split_dataset
from models.linear_regression.model_factory import get_model_suite, make_pipeline


def train_and_score_suite(csv_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(csv_path)
    train_df, val_df, test_df = split_dataset(df, random_state=RANDOM_STATE)

    save_splits(output_dir, train_df, val_df, test_df)

    X_train, y_train = get_xy(train_df)
    X_val, y_val = get_xy(val_df)
    X_test, y_test = get_xy(test_df)

    metrics_rows = []
    suite = get_model_suite()

    best_model_name = None
    best_val_rmse = float("inf")

    for model_name, pipeline in suite.items():
        model_spec = MODEL_SPECS[model_name]
        model_dir = output_dir / model_name
        pipeline.fit(X_train, y_train)

        for split_name, X_split, y_split in [
            ("train", X_train, y_train),
            ("val", X_val, y_val),
            ("test", X_test, y_test),
        ]:
            preds = pipeline.predict(X_split)
            metrics = model_utils.regression_metrics(y_split, preds)
            if split_name == "val" and metrics["rmse"] < best_val_rmse:
                best_val_rmse = metrics["rmse"]
                best_model_name = model_name
            metrics_rows.append(
                {
                    "model": model_name,
                    "feature_level": model_spec["feature_level"],
                    "estimator": model_spec["estimator"],
                    "split": split_name,
                    **metrics,
                }
            )

            model_utils.save_predictions(
                y_true=y_split,
                y_pred=preds,
                output_path=model_dir / f"{split_name}_predictions.csv",
            )

            model_utils.plot_diagnostics(
                y_true=y_split,
                y_pred=preds,
                title_prefix=f"{model_name}_{split_name}",
                output_dir=model_dir / "plots",
            )

        model_utils.save_coefficients(
            model=pipeline,
            output_path=model_dir / "coefficients.csv",
        )

    metrics_df = model_utils.save_metrics(metrics_rows, output_dir / "model_metrics.csv")
    summary = metrics_df.pivot_table(index="model", columns="split", values=["rmse", "mae", "r2"])
    summary.to_csv(output_dir / "model_metrics_pivot.csv")

    if best_model_name is None:
        raise RuntimeError("No model was trained successfully.")

    # Refit the best model on train + validation for final testing and deployment
    train_val_df = pd.concat([train_df, val_df], axis=0, ignore_index=True)
    X_train_val, y_train_val = get_xy(train_val_df)
    best_model_spec = MODEL_SPECS[best_model_name]
    final_pipeline = make_pipeline(
        feature_level=best_model_spec["feature_level"],
        estimator_name=best_model_spec["estimator"],
    )
    final_pipeline.fit(X_train_val, y_train_val)

    final_test_preds = final_pipeline.predict(X_test)
    final_test_metrics = model_utils.regression_metrics(y_test, final_test_preds)

    model_utils.save_predictions(y_test, final_test_preds, output_dir / "best_model_test_predictions.csv")
    model_utils.save_coefficients(final_pipeline, output_dir / "best_model_coefficients.csv")
    model_utils.save_model(final_pipeline, output_dir / "best_model.joblib")
    model_utils.plot_diagnostics(y_test, final_test_preds, "best_model_test", output_dir / "best_model_plots")

    (output_dir / "best_model_summary.txt").write_text(
        "\n".join(
            [
                f"best_model={best_model_name}",
                f"feature_level={best_model_spec['feature_level']}",
                f"estimator={best_model_spec['estimator']}",
                f"test_rmse={final_test_metrics['rmse']:.6f}",
                f"test_mae={final_test_metrics['mae']:.6f}",
                f"test_r2={final_test_metrics['r2']:.6f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved outputs to: {output_dir}")
    print(f"Best validation model: {best_model_name}")
    print(f"Final test metrics: {final_test_metrics}")


if __name__ == "__main__":
    train_and_score_suite(csv_path=DATASET_PATH, output_dir=(SAVED_OUTPUTS / "baseline_model_suite"))
