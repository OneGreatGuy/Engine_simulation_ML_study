"""Residual plots for the feature and bounds studies."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import model_utils


def plot_residual_vs_predicted(y_pred, residuals, output_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_pred, residuals, s=1, alpha=0.12)
    ax.axhline(0.0, linestyle="--")
    ax.set_xlabel("predicted brake_torque")
    ax.set_ylabel("residual (actual - predicted)")
    ax.set_title("Residual vs predicted")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _compute_binned_summary(x, residuals, n_bins=40):
    df = pd.DataFrame({"x": x, "residual": residuals}).dropna().copy()
    if df.empty or df["x"].nunique() < 2:
        return None

    try:
        df["bin"] = pd.qcut(df["x"], q=min(n_bins, df["x"].nunique()), duplicates="drop")
    except ValueError:
        return None

    grouped = df.groupby("bin", observed=False).agg(
        x_mid=("x", "median"),
        residual_mean=("residual", "mean"),
        residual_median=("residual", "median"),
    )

    if grouped.empty:
        return None
    return grouped.reset_index(drop=True)


def plot_residual_vs_feature(
    x,
    residuals,
    x_name,
    output_path,
    baseline_x=None,
    baseline_residuals=None,
):
    fig, ax = plt.subplots(figsize=(8, 6))

    if baseline_x is not None and baseline_residuals is not None:
        ax.scatter(baseline_x, baseline_residuals, s=1, alpha=0.06, label="baseline")
        ax.scatter(x, residuals, s=1, alpha=0.12, label="experiment")
        title = f"Residual vs {x_name} (baseline overlay)"
        ax.legend(loc="upper right")
    else:
        ax.scatter(x, residuals, s=1, alpha=0.12)
        title = f"Residual vs {x_name}"

    ax.axhline(0.0, linestyle="--")
    ax.set_xlabel(x_name)
    ax.set_ylabel("residual (actual - predicted)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_binned_residual_vs_feature(
    x,
    residuals,
    x_name,
    output_path,
    n_bins=40,
    baseline_x=None,
    baseline_residuals=None,
):
    current_grouped = _compute_binned_summary(x=x, residuals=residuals, n_bins=n_bins)
    if current_grouped is None:
        return

    baseline_grouped = None
    if baseline_x is not None and baseline_residuals is not None:
        baseline_grouped = _compute_binned_summary(
            x=baseline_x,
            residuals=np.asarray(baseline_residuals),
            n_bins=n_bins,
        )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(
        current_grouped["x_mid"],
        current_grouped["residual_mean"],
        marker="o",
        linewidth=1,
        markersize=3,
        label="experiment mean",
    )
    ax.plot(
        current_grouped["x_mid"],
        current_grouped["residual_median"],
        marker="o",
        linewidth=1,
        markersize=3,
        label="experiment median",
    )

    if baseline_grouped is not None:
        ax.plot(
            baseline_grouped["x_mid"],
            baseline_grouped["residual_mean"],
            linestyle="--",
            marker="o",
            linewidth=1,
            markersize=3,
            label="baseline mean",
        )
        ax.plot(
            baseline_grouped["x_mid"],
            baseline_grouped["residual_median"],
            linestyle="--",
            marker="o",
            linewidth=1,
            markersize=3,
            label="baseline median",
        )
        title = f"Binned residual trend vs {x_name} (baseline overlay)"
    else:
        title = f"Binned residual trend vs {x_name}"

    ax.axhline(0.0, linestyle="--")
    ax.set_xlabel(x_name)
    ax.set_ylabel("residual (actual - predicted)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_model_residual_graphs(
    *, model, X_raw, y_true, preds, output_dir,
    baseline_overlay_csv=None, save_feature_data=True,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    residuals = y_true.to_numpy() - np.asarray(preds)

    feature_df = model.named_steps["features"].transform(X_raw)

    overlay_df = None
    if baseline_overlay_csv is not None and baseline_overlay_csv.exists():
        overlay_df = pd.read_csv(baseline_overlay_csv)

    if save_feature_data:
        feature_df.assign(residual=residuals, y_pred=preds).to_csv(
            output_dir / "feature_residual_data.csv", index=False,
        )

    plot_residual_vs_predicted(
        y_pred=preds,
        residuals=residuals,
        output_path=output_dir / "residual_vs_predicted.png",
    )

    per_feature_dir = output_dir / "per_feature"
    per_feature_dir.mkdir(parents=True, exist_ok=True)

    for col in feature_df.columns:
        safe = model_utils.sanitize_filename(col)

        baseline_x = None
        baseline_residuals = None
        if overlay_df is not None and col in overlay_df.columns and "residual" in overlay_df.columns:
            baseline_x = overlay_df[col]
            baseline_residuals = overlay_df["residual"]

        plot_residual_vs_feature(
            x=feature_df[col],
            residuals=residuals,
            x_name=col,
            output_path=per_feature_dir / f"{safe}_residual.png",
            baseline_x=baseline_x,
            baseline_residuals=baseline_residuals,
        )
        plot_binned_residual_vs_feature(
            x=feature_df[col],
            residuals=residuals,
            x_name=col,
            output_path=per_feature_dir / f"{safe}_residual_binned.png",
            baseline_x=baseline_x,
            baseline_residuals=baseline_residuals,
        )
