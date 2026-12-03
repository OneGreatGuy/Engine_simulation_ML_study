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
CSV_PATH = "../../data/processed/merged_out.csv"
OUTPUT_DIR = Path("outputs/torch_hidden_depth_width_sweep_interaction_large")
BASE_MODEL_NAME = "NN4_interaction_large"

DEPTH_VALUES = [2, 3, 4, 5, 6]
SIZE_MIN = 20
SIZE_MAX = 256
SIZE_STEP = 2

# Data loader / training behavior
BATCH_SIZE = 16384
USE_AMP = True
USE_COMPILE = False  # compile adds a lot of overhead when training many small models
NUM_WORKERS = 4
MAX_X_TICKS = 14
HEATMAP_DPI = 220


# Helpers


evaluate_model_on_split = partial(
    model_utils.evaluate_scaled_model,
    compute_metrics=model_utils.compute_array_metrics,
    inverse_scale_y=inverse_scale_y,
    predict_scaled=predict_scaled,
)


def make_heatmap(pivot_df, *, metric_name, split_name, output_path):
    pivot_df = pivot_df.sort_index().sort_index(axis=1)
    data = pivot_df.to_numpy(dtype=float)
    x_labels = pivot_df.columns.to_list()
    y_labels = pivot_df.index.to_list()

    fig_width = max(12, len(x_labels) * 0.08)
    fig_height = 5.8

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    im = ax.imshow(data, aspect="auto", origin="lower")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f"{split_name.upper()} {metric_name.upper()}")

    ax.set_title(f"{split_name.title()} {metric_name.upper()} by hidden layer size and depth")
    ax.set_xlabel("Hidden layer size")
    ax.set_ylabel("Depth")

    if len(x_labels) <= MAX_X_TICKS:
        x_tick_idx = np.arange(len(x_labels))
    else:
        x_tick_idx = np.unique(np.linspace(0, len(x_labels) - 1, num=MAX_X_TICKS, dtype=int))

    ax.set_xticks(x_tick_idx)
    ax.set_xticklabels([str(x_labels[i]) for i in x_tick_idx], rotation=45, ha="right")

    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels([str(y) for y in y_labels])

    plt.tight_layout()
    fig.savefig(output_path, dpi=HEATMAP_DPI, bbox_inches="tight")
    plt.close(fig)


def save_heatmaps(results_df, output_dir):
    ok_df = results_df[results_df["status"] == "ok"].copy()

    for split_name in ["train", "val"]:
        for metric_name in ["rmse", "mae", "r2"]:
            pivot_df = ok_df.pivot(
                index="depth",
                columns="hidden_layer_size",
                values=f"{split_name}_{metric_name}",
            )
            pivot_df.to_csv(output_dir / f"{split_name}_{metric_name}_pivot.csv")
            make_heatmap(
                pivot_df,
                metric_name=metric_name,
                split_name=split_name,
                output_path=output_dir / f"{split_name}_{metric_name}_heatmap.png",
            )


# Main sweep
def run_hidden_depth_width_sweep_torch(csv_path=CSV_PATH, output_dir=OUTPUT_DIR):
    set_seed(RANDOM_STATE)

    device = make_device()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        print("cuda is valid")

    base_spec = MODEL_SPECS[BASE_MODEL_NAME]

    print(f"Loading dataset from: {csv_path}")
    df = load_dataset(csv_path)
    train_df, val_df, test_df = split_dataset(df, random_state=RANDOM_STATE)

    train_df.to_csv(output_dir / "train_split.csv", index=False)
    val_df.to_csv(output_dir / "val_split.csv", index=False)
    test_df.to_csv(output_dir / "test_split.csv", index=False)

    feature_cache = FeatureCache()
    cached = feature_cache.get_or_build(
        feature_level=base_spec["feature_level"],
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )

    widths = list(range(SIZE_MIN, SIZE_MAX + 1, SIZE_STEP))
    total_runs = len(widths) * len(DEPTH_VALUES)

    print(f"Base model: {BASE_MODEL_NAME}")
    print(f"Feature level: {base_spec['feature_level']}")
    print(f"Alpha: {base_spec['alpha']}")
    print(f"Learning rate init: {base_spec['learning_rate_init']}")
    print(f"Max iter: {base_spec['max_iter']}")
    print(f"Device: {device}")
    print(f"Total fits: {total_runs}")

    rows = []
    run_idx = 0

    for depth in DEPTH_VALUES:
        print(f"\nStarting depth={depth}")
        for width in widths:
            run_idx += 1
            hidden_layer_sizes = model_utils.repeated_hidden_sizes(width, depth)
            model_name = f"depth{depth}_width{width}"
            print(f"[{run_idx}/{total_runs}] {model_name}")

            try:
                train_cfg = TrainConfig(
                    feature_level=base_spec["feature_level"],
                    hidden_layer_sizes=hidden_layer_sizes,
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

                train_metrics = evaluate_model_on_split(
                    model=model,
                    x_scaled=cached.x_train,
                    y_scaled=cached.y_train,
                    y_mean=cached.y_mean,
                    y_std=cached.y_std,
                    device=device,
                    batch_size=max(BATCH_SIZE, 8192),
                    use_amp=USE_AMP,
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

                rows.append(
                    {
                        "depth": depth,
                        "hidden_layer_size": width,
                        "hidden_layer_sizes": str(hidden_layer_sizes),
                        "status": "ok",
                        "epochs_ran": len(artifacts.history["epoch"]),
                        "best_es_loss_scaled": float(artifacts.es_best_loss),
                        "train_rmse": float(train_metrics["rmse"]),
                        "train_mae": float(train_metrics["mae"]),
                        "train_r2": float(train_metrics["r2"]),
                        "val_rmse": float(val_metrics["rmse"]),
                        "val_mae": float(val_metrics["mae"]),
                        "val_r2": float(val_metrics["r2"]),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "depth": depth,
                        "hidden_layer_size": width,
                        "hidden_layer_sizes": str(hidden_layer_sizes),
                        "status": f"error: {type(exc).__name__}: {exc}",
                        "epochs_ran": np.nan,
                        "best_es_loss_scaled": np.nan,
                        "train_rmse": np.nan,
                        "train_mae": np.nan,
                        "train_r2": np.nan,
                        "val_rmse": np.nan,
                        "val_mae": np.nan,
                        "val_r2": np.nan,
                    }
                )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(output_dir / "hidden_depth_width_sweep_results.csv", index=False)

    save_heatmaps(results_df, output_dir)

    ok_df = results_df[results_df["status"] == "ok"].copy()
    if not ok_df.empty:
        best_val_rmse_row = ok_df.loc[ok_df["val_rmse"].idxmin()]
        best_val_r2_row = ok_df.loc[ok_df["val_r2"].idxmax()]
        summary_lines = [
            f"base_model={BASE_MODEL_NAME}",
            f"feature_level={base_spec['feature_level']}",
            f"alpha={base_spec['alpha']}",
            f"learning_rate_init={base_spec['learning_rate_init']}",
            f"max_iter={base_spec['max_iter']}",
            f"device={device}",
            f"size_min={SIZE_MIN}",
            f"size_max={SIZE_MAX}",
            f"size_step={SIZE_STEP}",
            f"depth_values={DEPTH_VALUES}",
            "",
            "best_by_val_rmse:",
            f"  depth={int(best_val_rmse_row['depth'])}",
            f"  hidden_layer_size={int(best_val_rmse_row['hidden_layer_size'])}",
            f"  hidden_layer_sizes={best_val_rmse_row['hidden_layer_sizes']}",
            f"  train_rmse={best_val_rmse_row['train_rmse']:.6f}",
            f"  train_mae={best_val_rmse_row['train_mae']:.6f}",
            f"  train_r2={best_val_rmse_row['train_r2']:.6f}",
            f"  val_rmse={best_val_rmse_row['val_rmse']:.6f}",
            f"  val_mae={best_val_rmse_row['val_mae']:.6f}",
            f"  val_r2={best_val_rmse_row['val_r2']:.6f}",
            "",
            "best_by_val_r2:",
            f"  depth={int(best_val_r2_row['depth'])}",
            f"  hidden_layer_size={int(best_val_r2_row['hidden_layer_size'])}",
            f"  hidden_layer_sizes={best_val_r2_row['hidden_layer_sizes']}",
            f"  train_rmse={best_val_r2_row['train_rmse']:.6f}",
            f"  train_mae={best_val_r2_row['train_mae']:.6f}",
            f"  train_r2={best_val_r2_row['train_r2']:.6f}",
            f"  val_rmse={best_val_r2_row['val_rmse']:.6f}",
            f"  val_mae={best_val_r2_row['val_mae']:.6f}",
            f"  val_r2={best_val_r2_row['val_r2']:.6f}",
        ]
        (output_dir / "sweep_summary.txt").write_text(
            "\n".join(summary_lines) + "\n",
            encoding="utf-8",
        )

    print(f"\nSaved outputs to: {output_dir.resolve()}")
    print("Generated heatmaps:")
    for split_name in ["train", "val"]:
        for metric_name in ["rmse", "mae", "r2"]:
            print(f"  - {split_name}_{metric_name}_heatmap.png")

    return results_df


if __name__ == "__main__":
    run_hidden_depth_width_sweep_torch()
