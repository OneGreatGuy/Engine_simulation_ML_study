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
import numpy as np
import pandas as pd
import torch

print("importing local modules", flush=True)
from config import MODEL_SPECS, RANDOM_STATE
from data_utils import load_dataset, split_dataset
from pytorch_torque_pipeline import FeatureCache, TrainConfig, inverse_scale_y, make_device, predict_scaled, set_seed, train_one_model

print("imports done", flush=True)


# search settings
CSV_PATH = "../../data/processed/merged_out.csv"
OUTPUT_DIR = Path("outputs/torch_hidden_depth_width_local_search")
BASE_MODEL_NAME = "NN0_raw_small"

DEPTH_VALUES = [2, 3, 4, 5, 6]
SIZE_MIN = 20
SIZE_MAX = 256
SIZE_STEP = 2

# Local search / annealing
NUM_RANDOM_STARTS = 5
MAX_STEPS_PER_START = 12
SMALL_WIDTH_STEP = 16
LARGE_WIDTH_STEP = 32
SMALL_DEPTH_STEP = 1
LARGE_DEPTH_STEP = 2

GREEDY_MOVE_PROB = 0.85          # usually take best improving neighbor
INITIAL_TEMPERATURE = 0.05       # relative temp for accepting worse moves
TEMPERATURE_DECAY = 0.80
MIN_IMPROVEMENT = 1e-8

# Data loader / training behavior
BATCH_SIZE = 16384
USE_AMP = True
USE_COMPILE = False
NUM_WORKERS = 4


# Helpers


clamp_width = partial(
    model_utils.clamp_width,
    size_max=SIZE_MAX,
    size_min=SIZE_MIN,
    size_step=SIZE_STEP,
)


valid_depth = partial(model_utils.valid_depth, depth_values=DEPTH_VALUES)


architecture_key = partial(model_utils.architecture_key, clamp_width=clamp_width)


architecture_seed = partial(model_utils.architecture_seed, random_state=RANDOM_STATE)


evaluate_model_on_split = partial(
    model_utils.evaluate_scaled_model,
    compute_metrics=model_utils.compute_array_metrics,
    inverse_scale_y=inverse_scale_y,
    predict_scaled=predict_scaled,
)


def make_train_config(base_spec, hidden_layer_sizes, device):
    return TrainConfig(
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


generate_neighbors = partial(
    model_utils.generate_neighbors,
    large_depth_step=LARGE_DEPTH_STEP,
    large_width_step=LARGE_WIDTH_STEP,
    small_depth_step=SMALL_DEPTH_STEP,
    small_width_step=SMALL_WIDTH_STEP,
    architecture_key=architecture_key,
    clamp_width=clamp_width,
    valid_depth=valid_depth,
)


choose_random_start = partial(
    model_utils.choose_random_start,
    depth_values=DEPTH_VALUES,
    size_min=SIZE_MIN,
    size_max=SIZE_MAX,
    size_step=SIZE_STEP,
)


# Main search
def run_hidden_depth_width_local_search_torch(csv_path=CSV_PATH, output_dir=OUTPUT_DIR):
    set_seed(RANDOM_STATE)
    rng = np.random.default_rng(RANDOM_STATE)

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

    print(f"Base model: {BASE_MODEL_NAME}")
    print(f"Feature level: {base_spec['feature_level']}")
    print(f"Alpha: {base_spec['alpha']}")
    print(f"Learning rate init: {base_spec['learning_rate_init']}")
    print(f"Max iter: {base_spec['max_iter']}")
    print(f"Device: {device}")
    print(f"Random starts: {NUM_RANDOM_STARTS}")
    print(f"Max steps/start: {MAX_STEPS_PER_START}")

    evaluated = {}
    search_trace = []
    best_result = None

    def evaluate_architecture(depth, width):
        nonlocal best_result

        arch = architecture_key(depth, width)
        if arch in evaluated:
            return evaluated[arch]

        depth, width = arch
        hidden_layer_sizes = model_utils.repeated_hidden_sizes(width, depth)
        model_name = f"search_depth{depth}_width{width}"

        print(f"Evaluating architecture: depth={depth}, width={width}", flush=True)
        try:
            set_seed(architecture_seed(depth, width))
            train_cfg = make_train_config(base_spec, hidden_layer_sizes, device)

            with warnings.catch_warnings():
                model, artifacts = train_one_model(
                    model_name=model_name,
                    config=train_cfg,
                    cached=cached,
                    output_dir=output_dir / "search_artifacts",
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

            result = {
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
                "test_rmse": float(test_metrics["rmse"]),
                "test_mae": float(test_metrics["mae"]),
                "test_r2": float(test_metrics["r2"]),
            }
        except Exception as exc:
            result = {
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
                "test_rmse": np.nan,
                "test_mae": np.nan,
                "test_r2": np.nan,
            }

        evaluated[arch] = result

        if result["status"] == "ok":
            if best_result is None or result["val_rmse"] < best_result["val_rmse"]:
                best_result = result

        return result

    tried_arches = set()

    for start_idx in range(NUM_RANDOM_STARTS):
        print(f"\n{'=' * 72}")
        print(f"Random start {start_idx + 1}/{NUM_RANDOM_STARTS}")
        print(f"{'=' * 72}")

        start_arch = choose_random_start(rng, tried_arches)
        if start_arch is None:
            print("No remaining unseen architectures for new starts.", flush=True)
            break

        current_arch = start_arch
        current_result = evaluate_architecture(*current_arch)
        tried_arches.add(current_arch)

        if current_result["status"] != "ok":
            print("Start architecture failed to train; moving to next start.", flush=True)
            continue

        local_path = {current_arch}
        temperature = INITIAL_TEMPERATURE

        print(
            f"Start at depth={current_result['depth']}, "
            f"width={current_result['hidden_layer_size']}, "
            f"val_rmse={current_result['val_rmse']:.6f}",
            flush=True,
        )

        for step_idx in range(MAX_STEPS_PER_START):
            neighbors = generate_neighbors(*current_arch)
            if not neighbors:
                print("No valid neighbors remain.", flush=True)
                break

            neighbor_results = []
            for neighbor_arch in neighbors:
                tried_arches.add(neighbor_arch)
                neighbor_results.append(evaluate_architecture(*neighbor_arch))

            ok_neighbors = [r for r in neighbor_results if r["status"] == "ok"]
            if not ok_neighbors:
                print("All neighbors failed.", flush=True)
                break

            current_val = float(current_result["val_rmse"])

            improving = [
                r for r in ok_neighbors
                if float(r["val_rmse"]) < current_val - MIN_IMPROVEMENT
            ]
            improving.sort(key=lambda r: float(r["val_rmse"]))

            non_improving = [
                r for r in ok_neighbors
                if float(r["val_rmse"]) >= current_val - MIN_IMPROVEMENT
            ]
            non_improving.sort(key=lambda r: float(r["val_rmse"]))

            next_result = None
            move_reason = ""

            # Usually take best improving neighbor
            if improving and (rng.random() < GREEDY_MOVE_PROB or not non_improving):
                next_result = improving[0]
                move_reason = "best_improving"

            else:
                # Simulated annealing style move to the least-bad non-improving neighbor
                if non_improving:
                    candidate = non_improving[0]
                    accept_prob = model_utils.worse_move_acceptance_probability(
                        current_val_rmse=current_val,
                        candidate_val_rmse=float(candidate["val_rmse"]),
                        temperature=temperature,
                    )
                    draw = float(rng.random())
                    if draw < accept_prob:
                        next_result = candidate
                        move_reason = f"annealed_worse(prob={accept_prob:.4f}, draw={draw:.4f})"

            # fallback to best improving if annealed move not accepted
            if next_result is None and improving:
                next_result = improving[0]
                move_reason = "fallback_best_improving"

            if next_result is None:
                print("No accepted move from this state; stopping this start.", flush=True)
                break

            next_arch = architecture_key(
                int(next_result["depth"]),
                int(next_result["hidden_layer_size"]),
            )

            # stop if this run would cycle
            if next_arch in local_path:
                print(f"Next move {next_arch} already seen in this start; stopping this start.", flush=True)
                break

            search_trace.append(
                {
                    "start_idx": start_idx,
                    "step_idx": step_idx,
                    "current_depth": int(current_result["depth"]),
                    "current_width": int(current_result["hidden_layer_size"]),
                    "current_val_rmse": float(current_result["val_rmse"]),
                    "next_depth": int(next_result["depth"]),
                    "next_width": int(next_result["hidden_layer_size"]),
                    "next_val_rmse": float(next_result["val_rmse"]),
                    "temperature": float(temperature),
                    "move_reason": move_reason,
                }
            )

            current_arch = next_arch
            current_result = next_result
            local_path.add(next_arch)
            temperature *= TEMPERATURE_DECAY

            print(
                f"Step {step_idx + 1}: moved to depth={current_result['depth']}, "
                f"width={current_result['hidden_layer_size']}, "
                f"val_rmse={current_result['val_rmse']:.6f} "
                f"via {move_reason}",
                flush=True,
            )

    results_df = pd.DataFrame(list(evaluated.values())).sort_values(
        by=["val_rmse", "depth", "hidden_layer_size"],
        na_position="last",
    )
    results_df.to_csv(output_dir / "evaluated_architectures.csv", index=False)

    trace_df = pd.DataFrame(search_trace)
    trace_df.to_csv(output_dir / "search_trace.csv", index=False)

    if best_result is None:
        raise RuntimeError("No valid model was successfully trained.")

    best_depth = int(best_result["depth"])
    best_width = int(best_result["hidden_layer_size"])
    best_hidden_layer_sizes = model_utils.repeated_hidden_sizes(best_width, best_depth)

    # Retrain best architecture once with a clean model name/artifact location
    print("\nRetraining best architecture with a clean final model name...", flush=True)
    set_seed(architecture_seed(best_depth, best_width))
    final_cfg = make_train_config(base_spec, best_hidden_layer_sizes, device)
    with warnings.catch_warnings():
        final_model, final_artifacts = train_one_model(
            model_name="best_local_search_final",
            config=final_cfg,
            cached=cached,
            output_dir=output_dir / "best_model_artifacts",
            device=device,
        )

    final_val_metrics = evaluate_model_on_split(
        model=final_model,
        x_scaled=cached.x_val,
        y_scaled=cached.y_val,
        y_mean=cached.y_mean,
        y_std=cached.y_std,
        device=device,
        batch_size=max(BATCH_SIZE, 8192),
        use_amp=USE_AMP,
    )
    final_test_metrics = evaluate_model_on_split(
        model=final_model,
        x_scaled=cached.x_test,
        y_scaled=cached.y_test,
        y_mean=cached.y_mean,
        y_std=cached.y_std,
        device=device,
        batch_size=max(BATCH_SIZE, 8192),
        use_amp=USE_AMP,
    )

    summary_lines = [
        f"base_model={BASE_MODEL_NAME}",
        f"feature_level={base_spec['feature_level']}",
        f"alpha={base_spec['alpha']}",
        f"learning_rate_init={base_spec['learning_rate_init']}",
        f"max_iter={base_spec['max_iter']}",
        f"device={device}",
        f"num_random_starts={NUM_RANDOM_STARTS}",
        f"max_steps_per_start={MAX_STEPS_PER_START}",
        "",
        "best_model:",
        f"  depth={best_depth}",
        f"  hidden_layer_size={best_width}",
        f"  hidden_layer_sizes={best_hidden_layer_sizes}",
        f"  epochs_ran={len(final_artifacts.history['epoch'])}",
        "",
        "validation_metrics:",
        f"  val_rmse={final_val_metrics['rmse']:.6f}",
        f"  val_mae={final_val_metrics['mae']:.6f}",
        f"  val_r2={final_val_metrics['r2']:.6f}",
        "",
        "test_metrics:",
        f"  test_rmse={final_test_metrics['rmse']:.6f}",
        f"  test_mae={final_test_metrics['mae']:.6f}",
        f"  test_r2={final_test_metrics['r2']:.6f}",
    ]
    (output_dir / "best_model_summary.txt").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("BEST MODEL FOUND")
    print("=" * 72)
    print(f"Hidden layers: {best_depth}")
    print(f"Layer size:    {best_width}")
    print(f"hidden_layer_sizes = {best_hidden_layer_sizes}")
    print("")
    print("Validation metrics:")
    print(f"  MAE  = {final_val_metrics['mae']:.6f}")
    print(f"  RMSE = {final_val_metrics['rmse']:.6f}")
    print(f"  R2   = {final_val_metrics['r2']:.6f}")
    print("")
    print("Test metrics:")
    print(f"  MAE  = {final_test_metrics['mae']:.6f}")
    print(f"  RMSE = {final_test_metrics['rmse']:.6f}")
    print(f"  R2   = {final_test_metrics['r2']:.6f}")
    print("")
    print(f"Saved outputs to: {output_dir.resolve()}")

    return results_df


if __name__ == "__main__":
    run_hidden_depth_width_local_search_torch()
