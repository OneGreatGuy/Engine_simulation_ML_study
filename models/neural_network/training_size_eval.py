import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils

print("starting script", flush=True)
print("importing stdlib", flush=True)
import warnings

print("importing third-party libs", flush=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

print("importing local modules", flush=True)
from config import MODEL_SPECS, RANDOM_STATE
from data_utils import load_dataset, split_dataset
from pytorch_torque_pipeline import FeatureCache, TrainConfig, inverse_scale_y, make_device, predict_scaled, set_seed, train_one_model

print("imports done", flush=True)


# Sweep settings
CSV_PATH = "merged_out.csv"
OUTPUT_DIR = Path("torch_training_size_sweep_4x92_avg10")
BASE_MODEL_NAME = "NN0_raw_small"

HIDDEN_LAYER_SIZES = (92, 92, 92, 92)
TRAIN_PCTS = list(range(5, 101, 1))
N_REPEATS = 5

# Data loader / training behavior
BATCH_SIZE = 16384
USE_AMP = True
USE_COMPILE = False  # compile adds a lot of overhead for repeated small runs
NUM_WORKERS = 4
PLOT_DPI = 220


# Helpers
evaluate_model_on_split = partial(
    model_utils.evaluate_scaled_model,
    compute_metrics=model_utils.compute_array_metrics,
    inverse_scale_y=inverse_scale_y,
    predict_scaled=predict_scaled,
)


def summarize_across_repeats(results_df):
    ok_df = results_df[results_df["status"] == "ok"].copy()
    if ok_df.empty:
        return pd.DataFrame()

    grouped = (
        ok_df.groupby(["train_pct", "n_train"], as_index=False)
        .agg(
            repeats_ok=("repeat_idx", "count"),
            val_rmse_mean=("val_rmse", "mean"),
            val_rmse_std=("val_rmse", "std"),
            val_mae_mean=("val_mae", "mean"),
            val_mae_std=("val_mae", "std"),
            val_r2_mean=("val_r2", "mean"),
            val_r2_std=("val_r2", "std"),
            test_rmse_mean=("test_rmse", "mean"),
            test_rmse_std=("test_rmse", "std"),
            test_mae_mean=("test_mae", "mean"),
            test_mae_std=("test_mae", "std"),
            test_r2_mean=("test_r2", "mean"),
            test_r2_std=("test_r2", "std"),
            epochs_ran_mean=("epochs_ran", "mean"),
            epochs_ran_std=("epochs_ran", "std"),
            best_es_loss_scaled_mean=("best_es_loss_scaled", "mean"),
            best_es_loss_scaled_std=("best_es_loss_scaled", "std"),
        )
        .sort_values(["n_train", "train_pct"])
        .reset_index(drop=True)
    )

    std_cols = [c for c in grouped.columns if c.endswith("_std")]
    for col in std_cols:
        grouped[col] = grouped[col].fillna(0.0)

    return grouped


def add_derivatives(summary_df):
    if summary_df.empty:
        return summary_df

    out = summary_df.copy()
    x = out["n_train"].to_numpy(dtype=float)

    for split_name in ["val", "test"]:
        for metric_name in ["mae", "rmse", "r2"]:
            y = out[f"{split_name}_{metric_name}_mean"].to_numpy(dtype=float)
            out[f"d_{split_name}_{metric_name}_dn"] = np.gradient(y, x)

    return out


def save_metric_plot(summary_df, *, metric_name, output_path):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(
        summary_df["n_train"],
        summary_df[f"val_{metric_name}_mean"],
        marker="o",
        label=f"Validation {metric_name.upper()} (avg)",
    )
    ax.plot(
        summary_df["n_train"],
        summary_df[f"test_{metric_name}_mean"],
        marker="o",
        label=f"Test {metric_name.upper()} (avg)",
    )

    ax.set_title(f"Average {metric_name.upper()} vs training set size ({HIDDEN_LAYER_SIZES}, {N_REPEATS} repeats)")
    ax.set_xlabel("Number of entries in training subset")
    ax.set_ylabel(metric_name.upper())
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def save_all_metric_plots(summary_df, output_dir):
    for metric_name in ["mae", "rmse", "r2"]:
        save_metric_plot(
            summary_df,
            metric_name=metric_name,
            output_path=output_dir / f"avg_{metric_name}_vs_training_size.png",
        )


def save_derivative_plot(summary_df, output_path):
    fig, axes = plt.subplots(3, 1, figsize=(11, 14), sharex=True)
    x = summary_df["n_train"]

    metric_specs = [
        ("mae", axes[0], "Derivative of MAE"),
        ("rmse", axes[1], "Derivative of RMSE"),
        ("r2", axes[2], "Derivative of R2"),
    ]

    for metric_name, ax, title in metric_specs:
        ax.plot(
            x,
            summary_df[f"d_val_{metric_name}_dn"],
            marker="o",
            label=f"Validation d({metric_name.upper()})/dN",
        )
        ax.plot(
            x,
            summary_df[f"d_test_{metric_name}_dn"],
            marker="o",
            label=f"Test d({metric_name.upper()})/dN",
        )
        ax.axhline(0.0, linewidth=1)
        ax.set_ylabel(f"d({metric_name.upper()})/dN")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Number of entries in training subset")
    fig.suptitle(f"Derivative of averaged metrics vs training set size ({HIDDEN_LAYER_SIZES}, {N_REPEATS} repeats)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def write_summary(summary_df, output_dir, device):
    if summary_df.empty:
        return

    best_val_rmse_row = summary_df.loc[summary_df["val_rmse_mean"].idxmin()]
    best_val_r2_row = summary_df.loc[summary_df["val_r2_mean"].idxmax()]
    best_test_rmse_row = summary_df.loc[summary_df["test_rmse_mean"].idxmin()]
    best_test_r2_row = summary_df.loc[summary_df["test_r2_mean"].idxmax()]

    summary_lines = [
        f"base_model={BASE_MODEL_NAME}",
        f"hidden_layer_sizes={HIDDEN_LAYER_SIZES}",
        f"device={device}",
        f"n_repeats={N_REPEATS}",
        f"train_pct_start={TRAIN_PCTS[0]}",
        f"train_pct_end={TRAIN_PCTS[-1]}",
        f"train_pct_step=1",
        "",
        "best_average_by_val_rmse:",
        f"  train_pct={int(best_val_rmse_row['train_pct'])}",
        f"  n_train={int(best_val_rmse_row['n_train'])}",
        f"  repeats_ok={int(best_val_rmse_row['repeats_ok'])}",
        f"  val_rmse_mean={best_val_rmse_row['val_rmse_mean']:.6f}",
        f"  val_mae_mean={best_val_rmse_row['val_mae_mean']:.6f}",
        f"  val_r2_mean={best_val_rmse_row['val_r2_mean']:.6f}",
        f"  test_rmse_mean={best_val_rmse_row['test_rmse_mean']:.6f}",
        f"  test_mae_mean={best_val_rmse_row['test_mae_mean']:.6f}",
        f"  test_r2_mean={best_val_rmse_row['test_r2_mean']:.6f}",
        "",
        "best_average_by_val_r2:",
        f"  train_pct={int(best_val_r2_row['train_pct'])}",
        f"  n_train={int(best_val_r2_row['n_train'])}",
        f"  repeats_ok={int(best_val_r2_row['repeats_ok'])}",
        f"  val_rmse_mean={best_val_r2_row['val_rmse_mean']:.6f}",
        f"  val_mae_mean={best_val_r2_row['val_mae_mean']:.6f}",
        f"  val_r2_mean={best_val_r2_row['val_r2_mean']:.6f}",
        f"  test_rmse_mean={best_val_r2_row['test_rmse_mean']:.6f}",
        f"  test_mae_mean={best_val_r2_row['test_mae_mean']:.6f}",
        f"  test_r2_mean={best_val_r2_row['test_r2_mean']:.6f}",
        "",
        "best_average_by_test_rmse:",
        f"  train_pct={int(best_test_rmse_row['train_pct'])}",
        f"  n_train={int(best_test_rmse_row['n_train'])}",
        f"  repeats_ok={int(best_test_rmse_row['repeats_ok'])}",
        f"  val_rmse_mean={best_test_rmse_row['val_rmse_mean']:.6f}",
        f"  val_mae_mean={best_test_rmse_row['val_mae_mean']:.6f}",
        f"  val_r2_mean={best_test_rmse_row['val_r2_mean']:.6f}",
        f"  test_rmse_mean={best_test_rmse_row['test_rmse_mean']:.6f}",
        f"  test_mae_mean={best_test_rmse_row['test_mae_mean']:.6f}",
        f"  test_r2_mean={best_test_rmse_row['test_r2_mean']:.6f}",
        "",
        "best_average_by_test_r2:",
        f"  train_pct={int(best_test_r2_row['train_pct'])}",
        f"  n_train={int(best_test_r2_row['n_train'])}",
        f"  repeats_ok={int(best_test_r2_row['repeats_ok'])}",
        f"  val_rmse_mean={best_test_r2_row['val_rmse_mean']:.6f}",
        f"  val_mae_mean={best_test_r2_row['val_mae_mean']:.6f}",
        f"  val_r2_mean={best_test_r2_row['val_r2_mean']:.6f}",
        f"  test_rmse_mean={best_test_r2_row['test_rmse_mean']:.6f}",
        f"  test_mae_mean={best_test_r2_row['test_mae_mean']:.6f}",
        f"  test_r2_mean={best_test_r2_row['test_r2_mean']:.6f}",
    ]

    (output_dir / "training_size_sweep_summary.txt").write_text("".join(summary_lines) + "", encoding="utf-8")


# Main sweep
def run_training_size_sweep_torch(csv_path=CSV_PATH, output_dir=OUTPUT_DIR):
    device = make_device()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print("cuda is valid", flush=True)

    base_spec = MODEL_SPECS[BASE_MODEL_NAME]

    print(f"Loading dataset from: {csv_path}", flush=True)
    df = load_dataset(csv_path)

    print(f"Base model: {BASE_MODEL_NAME}", flush=True)
    print(f"Feature level: {base_spec['feature_level']}", flush=True)
    print(f"Alpha: {base_spec['alpha']}", flush=True)
    print(f"Learning rate init: {base_spec['learning_rate_init']}", flush=True)
    print(f"Max iter: {base_spec['max_iter']}", flush=True)
    print(f"Hidden layer sizes: {HIDDEN_LAYER_SIZES}", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Repeats: {N_REPEATS}", flush=True)
    print(f"Fits per repeat: {len(TRAIN_PCTS)}", flush=True)
    print(f"Total fits: {N_REPEATS * len(TRAIN_PCTS)}", flush=True)

    rows = []

    for repeat_idx in range(N_REPEATS):
        split_seed = int(RANDOM_STATE + repeat_idx)
        train_seed_base = int(RANDOM_STATE + 1000 + repeat_idx)

        print(f"Starting repeat {repeat_idx + 1}/{N_REPEATS} with split_seed={split_seed}", flush=True)
        train_df, val_df, test_df = split_dataset(df, random_state=split_seed)

        repeat_dir = output_dir / f"repeat_{repeat_idx:02d}"
        repeat_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(repeat_dir / "train_split_full.csv", index=False)
        val_df.to_csv(repeat_dir / "val_split.csv", index=False)
        test_df.to_csv(repeat_dir / "test_split.csv", index=False)

        total_train_rows = len(train_df)
        print(f"Repeat total train rows available: {total_train_rows}", flush=True)

        for run_idx, train_pct in enumerate(TRAIN_PCTS, start=1):
            train_seed = train_seed_base + train_pct

            # Fresh shuffle for every training-size iteration
            shuffled_train_df = train_df.sample(
                frac=1.0,
                random_state=train_seed,
            ).reset_index(drop=True)

            n_train = max(1, int(round(total_train_rows * (train_pct / 100.0))))
            subset_train_df = shuffled_train_df.iloc[:n_train].copy()
            model_name = f"repeat{repeat_idx:02d}_trainpct_{train_pct:03d}_n_{n_train}"

            print(
                f"[repeat {repeat_idx + 1}/{N_REPEATS} | {run_idx}/{len(TRAIN_PCTS)}] {model_name}",
                flush=True,
            )

            try:
                set_seed(train_seed)

                feature_cache = FeatureCache()
                cached = feature_cache.get_or_build(
                    feature_level=base_spec["feature_level"],
                    train_df=subset_train_df,
                    val_df=val_df,
                    test_df=test_df,
                )

                train_cfg = TrainConfig(
                    feature_level=base_spec["feature_level"],
                    hidden_layer_sizes=HIDDEN_LAYER_SIZES,
                    alpha=float(base_spec["alpha"]),
                    learning_rate_init=float(base_spec["learning_rate_init"]),
                    max_iter=int(base_spec["max_iter"]),
                    batch_size=BATCH_SIZE,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=25,
                    tol=1e-4,
                    dropout=0.0,
                    use_amp=USE_AMP,
                    use_compile=(USE_COMPILE and device.type == "cuda"),
                    num_workers=NUM_WORKERS,
                )

                with warnings.catch_warnings():
                    model, artifacts = train_one_model(
                        model_name=model_name,
                        config=train_cfg,
                        cached=cached,
                        output_dir=output_dir / "per_run_artifacts",
                        device=device,
                    )

                val_metrics = evaluate_model_on_split(
                    model=model,
                    x_scaled=cached.x_val,
                    y_scaled=cached.y_val,
                    y_mean=cached.y_mean,
                    y_std=cached.y_std,
                    device=device,
                    batch_size=max(BATCH_SIZE, 8192),
                    use_amp=USE_AMP,
                )
                test_metrics = evaluate_model_on_split(
                    model=model,
                    x_scaled=cached.x_test,
                    y_scaled=cached.y_test,
                    y_mean=cached.y_mean,
                    y_std=cached.y_std,
                    device=device,
                    batch_size=max(BATCH_SIZE, 8192),
                    use_amp=USE_AMP,
                )

                rows.append(
                    {
                        "repeat_idx": repeat_idx,
                        "split_seed": split_seed,
                        "train_seed": train_seed,
                        "train_pct": train_pct,
                        "n_train": n_train,
                        "hidden_layer_sizes": str(HIDDEN_LAYER_SIZES),
                        "status": "ok",
                        "epochs_ran": len(artifacts.history["epoch"]),
                        "best_es_loss_scaled": float(artifacts.es_best_loss),
                        "val_rmse": float(val_metrics["rmse"]),
                        "val_mae": float(val_metrics["mae"]),
                        "val_r2": float(val_metrics["r2"]),
                        "test_rmse": float(test_metrics["rmse"]),
                        "test_mae": float(test_metrics["mae"]),
                        "test_r2": float(test_metrics["r2"]),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "repeat_idx": repeat_idx,
                        "split_seed": split_seed,
                        "train_seed": train_seed,
                        "train_pct": train_pct,
                        "n_train": n_train,
                        "hidden_layer_sizes": str(HIDDEN_LAYER_SIZES),
                        "status": f"error: {type(exc).__name__}: {exc}",
                        "epochs_ran": np.nan,
                        "best_es_loss_scaled": np.nan,
                        "val_rmse": np.nan,
                        "val_mae": np.nan,
                        "val_r2": np.nan,
                        "test_rmse": np.nan,
                        "test_mae": np.nan,
                        "test_r2": np.nan,
                    }
                )

            pd.DataFrame(rows).to_csv(output_dir / "training_size_sweep_results_by_repeat_partial.csv", index=False)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(output_dir / "training_size_sweep_results_by_repeat.csv", index=False)

    summary_df = summarize_across_repeats(results_df)
    summary_df = add_derivatives(summary_df)
    summary_df.to_csv(output_dir / "training_size_sweep_results_averaged.csv", index=False)

    if not summary_df.empty:
        save_all_metric_plots(summary_df, output_dir)
        save_derivative_plot(summary_df, output_dir / "avg_metric_derivatives_vs_training_size.png")
        write_summary(summary_df, output_dir, device)

    print(f"Saved outputs to: {output_dir.resolve()}", flush=True)
    print("Generated plots:", flush=True)
    print("  - avg_mae_vs_training_size.png", flush=True)
    print("  - avg_rmse_vs_training_size.png", flush=True)
    print("  - avg_r2_vs_training_size.png", flush=True)
    print("  - avg_metric_derivatives_vs_training_size.png", flush=True)

    return results_df, summary_df


if __name__ == "__main__":
    run_training_size_sweep_torch()
