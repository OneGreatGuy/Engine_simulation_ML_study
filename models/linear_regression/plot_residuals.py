import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

# Support running this file directly as well as importing it as a package
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.linear_regression"

from models import model_utils
from .config import DATASET_PATH, FEATURE_COLUMNS, OUTPUT_DIR as SAVED_OUTPUTS

from .model_factory import load_dataset, get_xy
from . import feature_builders
from .feature_builders import LinearFeatureBuilder


def make_residual_plot(x, residuals, x_name, output_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, residuals, s=1, alpha=0.12)
    ax.axhline(0.0, linestyle="--")
    ax.set_xlabel(x_name)
    ax.set_ylabel("residual (actual - predicted)")
    ax.set_title(f"Residual vs {x_name}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def make_binned_residual_plot(x, residuals, x_name, output_path, n_bins=40):
    df = pd.DataFrame({"x": x, "residual": residuals}).dropna().copy()
    if df.empty:
        return

    unique_x = df["x"].nunique()
    if unique_x < 2:
        return

    bins_to_use = min(n_bins, unique_x)

    try:
        df["bin"] = pd.qcut(df["x"], q=bins_to_use, duplicates="drop")
    except ValueError:
        return

    grouped = df.groupby("bin", observed=False).agg(
        x_mid=("x", "median"),
        residual_mean=("residual", "mean"),
        residual_median=("residual", "median"),
        count=("residual", "size"),
    )

    if grouped.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(grouped["x_mid"], grouped["residual_mean"], marker="o", linewidth=1, markersize=3, label="bin mean")
    ax.plot(
        grouped["x_mid"],
        grouped["residual_median"],
        marker="o",
        linewidth=1,
        markersize=3,
        label="bin median",
    )
    ax.axhline(0.0, linestyle="--")
    ax.set_xlabel(x_name)
    ax.set_ylabel("residual (actual - predicted)")
    ax.set_title(f"Binned residual trend vs {x_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_raw_feature_residuals(df, residuals, output_dir):
    raw_dir = output_dir / "raw_feature_residuals"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for col in FEATURE_COLUMNS:
        safe_name = model_utils.sanitize_filename(col)

        make_residual_plot(
            x=df[col],
            residuals=residuals,
            x_name=col,
            output_path=raw_dir / f"{safe_name}_residual.png",
        )

        make_binned_residual_plot(
            x=df[col],
            residuals=residuals,
            x_name=col,
            output_path=raw_dir / f"{safe_name}_residual_binned.png",
        )


def plot_mapped_feature_residuals(df, residuals, output_dir):
    mapped_dir = output_dir / "mapped_feature_residuals"
    mapped_dir.mkdir(parents=True, exist_ok=True)

    X_raw = df[FEATURE_COLUMNS].copy()

    builder = LinearFeatureBuilder(level="mapped")
    builder.fit(X_raw)
    X_mapped = builder.transform(X_raw)

    mapped_only_cols = [c for c in X_mapped.columns if c not in FEATURE_COLUMNS]

    mapped_preview = X_mapped.copy()
    mapped_preview["residual"] = residuals
    mapped_preview.to_csv(output_dir / "mapped_features_with_residuals.csv", index=False)

    for col in mapped_only_cols:
        safe_name = model_utils.sanitize_filename(col)

        make_residual_plot(
            x=X_mapped[col],
            residuals=residuals,
            x_name=col,
            output_path=mapped_dir / f"{safe_name}_residual.png",
        )

        make_binned_residual_plot(
            x=X_mapped[col],
            residuals=residuals,
            x_name=col,
            output_path=mapped_dir / f"{safe_name}_residual_binned.png",
        )


def main(
    csv_path=DATASET_PATH,
    model_path=(SAVED_OUTPUTS / "baseline_model_suite/best_model.joblib"),
    output_dir=(SAVED_OUTPUTS / "baseline_residual_diagnostics"),
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(csv_path)
    X, y = get_xy(df)

    # the archived model was saved by a standalone script
    legacy_module = "feature_builders"
    had_legacy_module = legacy_module in sys.modules
    sys.modules.setdefault(legacy_module, feature_builders)
    try:
        model = joblib.load(model_path)
    finally:
        if not had_legacy_module:
            del sys.modules[legacy_module]
    preds = model.predict(X)
    residuals = pd.Series(y - preds, name="residual")

    results_df = df.copy()
    results_df["predicted_brake_torque"] = preds
    results_df["residual"] = residuals
    results_df.to_csv(output_dir / "predictions_with_residuals.csv", index=False)

    plot_raw_feature_residuals(df, residuals, output_dir)
    plot_mapped_feature_residuals(df, residuals, output_dir)

    print(f"Saved outputs to: {output_dir}")
    print(f"Predictions + residuals CSV: {output_dir / 'predictions_with_residuals.csv'}")
    print(f"Mapped features + residuals CSV: {output_dir / 'mapped_features_with_residuals.csv'}")
    print(f"Raw residual plots: {output_dir / 'raw_feature_residuals'}")
    print(f"Mapped residual plots: {output_dir / 'mapped_feature_residuals'}")


if __name__ == "__main__":
    main()
