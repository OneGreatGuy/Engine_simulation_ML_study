import sys
from pathlib import Path

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
from models.neural_network import neural_network_utils


import pandas as pd

from config import MODEL_SPECS, RANDOM_STATE
from data_utils import get_xy, load_dataset, split_dataset
from evaluation import save_network_summary, save_permutation_importance
from model_factory import get_model_suite, make_pipeline


def train_and_score_suite(csv_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(csv_path)
    train_df, val_df, test_df = split_dataset(df, random_state=RANDOM_STATE)

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        split_df.to_csv(output_dir / f"{split_name}_split.csv", index=False)

    X_train, y_train = get_xy(train_df)
    X_val, y_val = get_xy(val_df)
    X_test, y_test = get_xy(test_df)

    metrics_rows = []
    suite = get_model_suite()

    best_model_name = None
    best_val_rmse = float("inf")

    for model_name, pipeline in suite.items():
        pipeline.fit(X_train, y_train)

        model_dir = output_dir / model_name
        plots_dir = model_dir / "plots"
        save_network_summary(pipeline, model_dir / "network_summary.txt")
        neural_network_utils.plot_sklearn_loss_curve(pipeline, title_prefix=model_name, output_dir=plots_dir)
        save_permutation_importance(pipeline, X_val, y_val, model_dir / "permutation_importance_val.csv")
        model_spec = MODEL_SPECS[model_name]

        for split_name, X_split, y_split in [
            ("train", X_train, y_train),
            ("val", X_val, y_val),
            ("test", X_test, y_test),
        ]:
            preds = pipeline.predict(X_split)
            metrics = model_utils.regression_metrics(y_split, preds)
            metrics_rows.append(
                {
                    "model": model_name,
                    "feature_level": model_spec["feature_level"],
                    "hidden_layer_sizes": str(model_spec["hidden_layer_sizes"]),
                    "alpha": model_spec["alpha"],
                    "learning_rate_init": model_spec["learning_rate_init"],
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
                output_dir=plots_dir,
            )

        val_preds = pipeline.predict(X_val)
        val_rmse = model_utils.regression_metrics(y_val, val_preds)["rmse"]
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_model_name = model_name

    metrics_df = model_utils.save_metrics(metrics_rows, output_dir / "model_metrics.csv")
    summary = metrics_df.pivot_table(index="model", columns="split", values=["rmse", "mae", "r2"])
    summary.to_csv(output_dir / "model_metrics_pivot.csv")

    if best_model_name is None:
        raise RuntimeError("No model was trained successfully.")

    train_val_df = pd.concat([train_df, val_df], axis=0, ignore_index=True)
    X_train_val, y_train_val = get_xy(train_val_df)
    best_spec = MODEL_SPECS[best_model_name]
    final_pipeline = make_pipeline(
        feature_level=best_spec["feature_level"],
        hidden_layer_sizes=best_spec["hidden_layer_sizes"],
        alpha=best_spec["alpha"],
        learning_rate_init=best_spec["learning_rate_init"],
        max_iter=best_spec["max_iter"],
    )
    final_pipeline.fit(X_train_val, y_train_val)

    final_test_preds = final_pipeline.predict(X_test)
    final_test_metrics = model_utils.regression_metrics(y_test, final_test_preds)

    model_utils.save_predictions(y_test, final_test_preds, output_dir / "best_model_test_predictions.csv")
    save_permutation_importance(final_pipeline, X_test, y_test, output_dir / "best_model_permutation_importance_test.csv")
    save_network_summary(final_pipeline, output_dir / "best_model_network_summary.txt")
    model_utils.save_model(final_pipeline, output_dir / "best_model.joblib")
    model_utils.plot_diagnostics(y_test, final_test_preds, "best_model_test", output_dir / "best_model_plots")
    neural_network_utils.plot_sklearn_loss_curve(final_pipeline, "best_model", output_dir / "best_model_plots")

    (output_dir / "best_model_summary.txt").write_text(
        "\n".join(
            [
                f"best_model={best_model_name}",
                f"feature_level={best_spec['feature_level']}",
                f"hidden_layer_sizes={best_spec['hidden_layer_sizes']}",
                f"alpha={best_spec['alpha']}",
                f"learning_rate_init={best_spec['learning_rate_init']}",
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
    train_and_score_suite(csv_path="../../data/processed/merged_out.csv", output_dir="outputs/neural_results")
