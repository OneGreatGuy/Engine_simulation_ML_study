import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
from models.neural_network import neural_network_utils

print("starting script", flush=True)
print("importing stdlib", flush=True)

print("importing third-party libs", flush=True)
import numpy as np
import pandas as pd
import torch
from torch import nn

print("importing local modules", flush=True)
from config import MODEL_SPECS, RANDOM_STATE
from data_utils import load_dataset, split_dataset
from pytorch_torque_pipeline import FeatureCache, inverse_scale_y, make_device, set_seed

print("imports done", flush=True)


# run settings
CSV_PATH = "../../data/processed/merged_out.csv"
OUTPUT_DIR = Path("outputs/torch_activation_data_loss_local_search_activation_regularization_loss_gpu_optimized")
BASE_MODEL_NAME = "NN0_raw_small"

MIN_DEPTH = 2
MAX_DEPTH = 10
SIZE_MIN = 20
SIZE_MAX = 256
SIZE_STEP = 2

# Local-search settings
NUM_RANDOM_STARTS = 5
MAX_STEPS_PER_START = 8
SMALL_WIDTH_STEP = 16
LARGE_WIDTH_STEP = 32
SMALL_DEPTH_STEP = 1
LARGE_DEPTH_STEP = 2

GREEDY_MOVE_PROB = 0.85
INITIAL_TEMPERATURE = 0.05
TEMPERATURE_DECAY = 0.80
MIN_IMPROVEMENT = 1e-8

# Training behavior
# Larger batches help keep a 3060 busier for a small MLP.
BATCH_SIZE = 65536
EVAL_BATCH_SIZE = 262144
USE_AMP = True
USE_TF32 = True
USE_FUSED_ADAM = True
USE_COMPILE_FOR_FINAL_MODEL = False
EARLY_STOPPING_PATIENCE = 25
PIN_BEST_STATE_TO_CPU = True
PRELOAD_ALL_VARIANTS_TO_GPU = True
PRINT_TENSOR_MEMORY_SUMMARY = True

# Base grid: 5 activations x 2 data modes x 4 losses = 40 models
# Additional output-layer tests: sigmoid/tanh with ReLU output adds
# 2 activations x 2 data modes x 4 losses = 16 more models
ACTIVATIONS = ["sigmoid", "tanh", "leaky_relu", "prelu", "elu"]
DATA_MODES = ["original", "gaussianized"]
LOSSES = ["MLSE", "MAE", "MSE", "Huber"]
DEFAULT_OUTPUT_ACTIVATION = "linear"
EXTRA_OUTPUT_ACTIVATION_BY_HIDDEN = {
    "sigmoid": ["relu"],
    "tanh": ["relu"],
}


# Helpers


clamp_width = partial(
    model_utils.clamp_width,
    size_max=SIZE_MAX,
    size_min=SIZE_MIN,
    size_step=SIZE_STEP,
)


valid_depth = partial(model_utils.valid_depth, depth_values=range(MIN_DEPTH, MAX_DEPTH + 1))


architecture_key = partial(model_utils.architecture_key, clamp_width=clamp_width)


architecture_seed = partial(model_utils.architecture_seed, random_state=RANDOM_STATE)


combo_seed = partial(model_utils.combo_seed, random_state=RANDOM_STATE)


choose_random_start = partial(
    model_utils.choose_random_start,
    depth_values=range(MIN_DEPTH, MAX_DEPTH + 1),
    size_min=SIZE_MIN,
    size_max=SIZE_MAX,
    size_step=SIZE_STEP,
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


try_enable_cuda_speedups = partial(model_utils.try_enable_cuda_speedups, use_tf32=USE_TF32)


class MLPRegressor(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_sizes,
        activation,
        output_activation=DEFAULT_OUTPUT_ACTIVATION,
    ):
        super().__init__()
        self.network = neural_network_utils.build_mlp_layers(
            input_dim, hidden_sizes, activation, output_activation,
            activation_factory=model_utils.get_activation,
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


build_data_variants = partial(
    model_utils.build_data_variants,
    random_state=RANDOM_STATE,
    inverse_scale_y=inverse_scale_y,
)


maybe_preload_variants_to_device = partial(
    neural_network_utils.maybe_preload_variants_to_device,
    preload_to_gpu=PRELOAD_ALL_VARIANTS_TO_GPU,
)


make_optimizer = partial(model_utils.make_optimizer, use_fused_adam=USE_FUSED_ADAM)


compute_metrics_full = partial(
    model_utils.compute_metrics_full,
    compute_metrics=model_utils.compute_array_metrics,
)


evaluate_model_on_split = partial(
    model_utils.evaluate_tensor_model,
    compute_metrics_full=compute_metrics_full,
    predict_model=model_utils.predict_model,
)


train_one_custom_model = partial(
    neural_network_utils.train_cached_model,
    model_factory=MLPRegressor, set_seed=set_seed,
    make_optimizer=make_optimizer, pin_best_state_to_cpu=PIN_BEST_STATE_TO_CPU,
    eval_batch_size=EVAL_BATCH_SIZE,
)


def run_local_search_for_combo(
    *,
    combo_idx,
    activation_name,
    output_activation_name,
    data_mode,
    loss_name,
    combo_data,
    base_spec,
    device,
    output_dir,
):
    rng = np.random.default_rng(combo_seed(combo_idx))
    evaluated = {}
    search_trace = []
    best_result = None

    combo_dir = output_dir / f"{combo_idx:02d}_{activation_name}_{output_activation_name}_{data_mode}_{loss_name}"
    combo_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_architecture(depth, width):
        nonlocal best_result

        arch = architecture_key(depth, width)
        if arch in evaluated:
            return evaluated[arch]

        depth, width = arch
        hidden_layer_sizes = model_utils.repeated_hidden_sizes(width, depth)

        try:
            model, artifacts = train_one_custom_model(
                x_train=combo_data["x_train"],
                y_train=combo_data["y_train"],
                x_val=combo_data["x_val"],
                y_val=combo_data["y_val"],
                x_train_t=combo_data.get("x_train_t"),
                y_train_t=combo_data.get("y_train_t"),
                x_val_t=combo_data.get("x_val_t"),
                y_val_t=combo_data.get("y_val_t"),
                hidden_layer_sizes=hidden_layer_sizes,
                activation_name=activation_name,
                loss_name=loss_name,
                output_activation_name=output_activation_name,
                learning_rate=float(base_spec["learning_rate_init"]),
                weight_decay=float(base_spec["alpha"]),
                max_epochs=int(base_spec["max_iter"]),
                batch_size=BATCH_SIZE,
                patience=EARLY_STOPPING_PATIENCE,
                device=device,
                use_amp=USE_AMP,
                seed=architecture_seed(depth, width, combo_idx),
                compile_model=False,
            )

            train_metrics = evaluate_model_on_split(
                model=model,
                x=combo_data["x_train"],
                y=combo_data["y_train"],
                x_t=combo_data.get("x_train_t"),
                device=device,
                batch_size=EVAL_BATCH_SIZE,
                use_amp=USE_AMP,
            )
            val_metrics = evaluate_model_on_split(
                model=model,
                x=combo_data["x_val"],
                y=combo_data["y_val"],
                x_t=combo_data.get("x_val_t"),
                device=device,
                batch_size=EVAL_BATCH_SIZE,
                use_amp=USE_AMP,
            )
            test_metrics = evaluate_model_on_split(
                model=model,
                x=combo_data["x_test"],
                y=combo_data["y_test"],
                x_t=combo_data.get("x_test_t"),
                device=device,
                batch_size=EVAL_BATCH_SIZE,
                use_amp=USE_AMP,
            )

            result = {
                "activation": activation_name,
                "output_activation": output_activation_name,
                "data_mode": data_mode,
                "loss_name": loss_name,
                "depth": depth,
                "hidden_layer_size": width,
                "hidden_layer_sizes": str(hidden_layer_sizes),
                "status": "ok",
                "epochs_ran": int(artifacts["epochs_ran"]),
                "best_val_loss": float(artifacts["best_val_loss"]),
                "train_mse": float(train_metrics["mse"]),
                "train_rmse": float(train_metrics["rmse"]),
                "train_mae": float(train_metrics["mae"]),
                "train_r2": float(train_metrics["r2"]),
                "val_mse": float(val_metrics["mse"]),
                "val_rmse": float(val_metrics["rmse"]),
                "val_mae": float(val_metrics["mae"]),
                "val_r2": float(val_metrics["r2"]),
                "test_mse": float(test_metrics["mse"]),
                "test_rmse": float(test_metrics["rmse"]),
                "test_mae": float(test_metrics["mae"]),
                "test_r2": float(test_metrics["r2"]),
            }
        except Exception as exc:
            result = {
                "activation": activation_name,
                "output_activation": output_activation_name,
                "data_mode": data_mode,
                "loss_name": loss_name,
                "depth": depth,
                "hidden_layer_size": width,
                "hidden_layer_sizes": str(hidden_layer_sizes),
                "status": f"error: {type(exc).__name__}: {exc}",
                "epochs_ran": np.nan,
                "best_val_loss": np.nan,
                "train_mse": np.nan,
                "train_rmse": np.nan,
                "train_mae": np.nan,
                "train_r2": np.nan,
                "val_mse": np.nan,
                "val_rmse": np.nan,
                "val_mae": np.nan,
                "val_r2": np.nan,
                "test_mse": np.nan,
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
        start_arch = choose_random_start(rng, tried_arches)
        if start_arch is None:
            break

        current_arch = start_arch
        current_result = evaluate_architecture(*current_arch)
        tried_arches.add(current_arch)

        if current_result["status"] != "ok":
            continue

        local_path = {current_arch}
        temperature = INITIAL_TEMPERATURE

        for step_idx in range(MAX_STEPS_PER_START):
            neighbors = generate_neighbors(*current_arch)
            if not neighbors:
                break

            neighbor_results = []
            for neighbor_arch in neighbors:
                tried_arches.add(neighbor_arch)
                neighbor_results.append(evaluate_architecture(*neighbor_arch))

            ok_neighbors = [r for r in neighbor_results if r["status"] == "ok"]
            if not ok_neighbors:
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

            if improving and (rng.random() < GREEDY_MOVE_PROB or not non_improving):
                next_result = improving[0]
                move_reason = "best_improving"
            else:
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

            if next_result is None and improving:
                next_result = improving[0]
                move_reason = "fallback_best_improving"

            if next_result is None:
                break

            next_arch = architecture_key(
                int(next_result["depth"]),
                int(next_result["hidden_layer_size"]),
            )
            if next_arch in local_path:
                break

            search_trace.append(
                {
                    "activation": activation_name,
                    "output_activation": output_activation_name,
                    "data_mode": data_mode,
                    "loss_name": loss_name,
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

    evaluated_df = pd.DataFrame(list(evaluated.values())).sort_values(
        by=["val_rmse", "depth", "hidden_layer_size"],
        na_position="last",
    )
    evaluated_df.to_csv(combo_dir / "evaluated_architectures.csv", index=False)

    trace_df = pd.DataFrame(search_trace)
    trace_df.to_csv(combo_dir / "search_trace.csv", index=False)

    if best_result is None:
        raise RuntimeError(
            f"No valid model trained for activation={activation_name}, output_activation={output_activation_name}, data_mode={data_mode}, loss={loss_name}"
        )

    best_depth = int(best_result["depth"])
    best_width = int(best_result["hidden_layer_size"])
    best_hidden_layer_sizes = model_utils.repeated_hidden_sizes(best_width, best_depth)

    final_model, final_artifacts = train_one_custom_model(
        x_train=combo_data["x_train"],
        y_train=combo_data["y_train"],
        x_val=combo_data["x_val"],
        y_val=combo_data["y_val"],
        x_train_t=combo_data.get("x_train_t"),
        y_train_t=combo_data.get("y_train_t"),
        x_val_t=combo_data.get("x_val_t"),
        y_val_t=combo_data.get("y_val_t"),
        hidden_layer_sizes=best_hidden_layer_sizes,
        activation_name=activation_name,
        loss_name=loss_name,
        output_activation_name=output_activation_name,
        learning_rate=float(base_spec["learning_rate_init"]),
        weight_decay=float(base_spec["alpha"]),
        max_epochs=int(base_spec["max_iter"]),
        batch_size=BATCH_SIZE,
        patience=EARLY_STOPPING_PATIENCE,
        device=device,
        use_amp=USE_AMP,
        seed=architecture_seed(best_depth, best_width, combo_idx),
        compile_model=USE_COMPILE_FOR_FINAL_MODEL,
    )

    torch.save(
        {
            "state_dict": final_model.state_dict(),
            "activation": activation_name,
            "output_activation": output_activation_name,
            "data_mode": data_mode,
            "loss_name": loss_name,
            "depth": best_depth,
            "hidden_layer_size": best_width,
            "hidden_layer_sizes": best_hidden_layer_sizes,
            "input_dim": int(combo_data["x_train"].shape[1]),
        },
        combo_dir / "final_model.pt",
    )

    final_train_metrics = evaluate_model_on_split(
        model=final_model,
        x=combo_data["x_train"],
        y=combo_data["y_train"],
        x_t=combo_data.get("x_train_t"),
        device=device,
        batch_size=EVAL_BATCH_SIZE,
        use_amp=USE_AMP,
    )
    final_val_metrics = evaluate_model_on_split(
        model=final_model,
        x=combo_data["x_val"],
        y=combo_data["y_val"],
        x_t=combo_data.get("x_val_t"),
        device=device,
        batch_size=EVAL_BATCH_SIZE,
        use_amp=USE_AMP,
    )
    final_test_metrics = evaluate_model_on_split(
        model=final_model,
        x=combo_data["x_test"],
        y=combo_data["y_test"],
        x_t=combo_data.get("x_test_t"),
        device=device,
        batch_size=EVAL_BATCH_SIZE,
        use_amp=USE_AMP,
    )

    summary = {
        "activation": activation_name,
        "output_activation": output_activation_name,
        "data_mode": data_mode,
        "loss_name": loss_name,
        "depth": best_depth,
        "hidden_layer_size": best_width,
        "hidden_layer_sizes": str(best_hidden_layer_sizes),
        "epochs_ran": int(final_artifacts["epochs_ran"]),
        "train_mse": float(final_train_metrics["mse"]),
        "train_rmse": float(final_train_metrics["rmse"]),
        "train_mae": float(final_train_metrics["mae"]),
        "train_r2": float(final_train_metrics["r2"]),
        "val_mse": float(final_val_metrics["mse"]),
        "val_rmse": float(final_val_metrics["rmse"]),
        "val_mae": float(final_val_metrics["mae"]),
        "val_r2": float(final_val_metrics["r2"]),
        "test_mse": float(final_test_metrics["mse"]),
        "test_rmse": float(final_test_metrics["rmse"]),
        "test_mae": float(final_test_metrics["mae"]),
        "test_r2": float(final_test_metrics["r2"]),
    }
    pd.DataFrame([summary]).to_csv(combo_dir / "final_model_summary.csv", index=False)
    pd.DataFrame(final_artifacts["history"]).to_csv(combo_dir / "final_training_history.csv", index=False)

    return summary, evaluated_df, trace_df


def run_activation_data_loss_search(csv_path=CSV_PATH, output_dir=OUTPUT_DIR):
    set_seed(RANDOM_STATE)

    device = make_device()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try_enable_cuda_speedups(device)

    if device.type == "cuda":
        print("cuda is valid", flush=True)
        print(f"cuda device: {torch.cuda.get_device_name(0)}", flush=True)

    base_spec = MODEL_SPECS[BASE_MODEL_NAME]

    print(f"Loading dataset from: {csv_path}", flush=True)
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

    data_variants = build_data_variants(cached)
    data_variants = maybe_preload_variants_to_device(data_variants, device)

    if PRINT_TENSOR_MEMORY_SUMMARY:
        for mode_name, mode_data in data_variants.items():
            if mode_data.get("on_device"):
                print(f"{mode_name} GPU tensor footprint: {model_utils.estimate_variant_memory_gb(mode_data):.3f} GB", flush=True)
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            print(f"GPU total memory: {props.total_memory / (1024 ** 3):.2f} GB", flush=True)

    final_rows = []

    model_configs = []
    for activation_name in ACTIVATIONS:
        output_activations = [DEFAULT_OUTPUT_ACTIVATION] + EXTRA_OUTPUT_ACTIVATION_BY_HIDDEN.get(activation_name, [])
        for output_activation_name in output_activations:
            for data_mode in DATA_MODES:
                for loss_name in LOSSES:
                    model_configs.append((activation_name, output_activation_name, data_mode, loss_name))

    combo_idx = 0
    total_combos = len(model_configs)
    print(f"Total final models to train: {total_combos}", flush=True)
    print(f"Training batch size: {BATCH_SIZE}", flush=True)
    print(f"Eval batch size: {EVAL_BATCH_SIZE}", flush=True)

    for activation_name, output_activation_name, data_mode, loss_name in model_configs:
        combo_idx += 1
        print("\n" + "=" * 80, flush=True)
        print(
            f"[{combo_idx}/{total_combos}] activation={activation_name}, "
            f"output_activation={output_activation_name}, data_mode={data_mode}, loss={loss_name}",
            flush=True,
        )
        print("=" * 80, flush=True)

        summary, _, _ = run_local_search_for_combo(
            combo_idx=combo_idx,
            activation_name=activation_name,
            output_activation_name=output_activation_name,
            data_mode=data_mode,
            loss_name=loss_name,
            combo_data=data_variants[data_mode],
            base_spec=base_spec,
            device=device,
            output_dir=output_dir,
        )
        final_rows.append(summary)

        print(
            f"Best final model: depth={summary['depth']}, width={summary['hidden_layer_size']}, "
            f"val_rmse={summary['val_rmse']:.6f}, test_rmse={summary['test_rmse']:.6f}",
            flush=True,
        )

    final_results_df = pd.DataFrame(final_rows).sort_values(
        by=["activation", "output_activation", "data_mode", "loss_name"]
    ).reset_index(drop=True)

    final_results_df.to_csv(output_dir / "final_model_results.csv", index=False)

    for split_name in ["train", "val"]:
        for metric in ["mse", "rmse", "r2"]:
            model_utils.make_split_bar_chart(
                final_results_df,
                split_name=split_name,
                metric=metric,
                output_path=output_dir / f"{split_name}_{metric}_bar_chart.png",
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
        f"total_final_models={len(final_results_df)}",
        f"training_batch_size={BATCH_SIZE}",
        f"eval_batch_size={EVAL_BATCH_SIZE}",
        f"use_amp={USE_AMP}",
        f"use_tf32={USE_TF32}",
        f"use_fused_adam={USE_FUSED_ADAM}",
        f"preload_all_variants_to_gpu={PRELOAD_ALL_VARIANTS_TO_GPU}",
        "gaussianized_inputs_only=true",
        "metrics_reported_in_original_target_units=true",
    ]
    (output_dir / "run_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"\nFinished all {len(final_results_df)} final models.", flush=True)
    print(f"Saved results to: {output_dir.resolve()}", flush=True)
    print("Generated charts:", flush=True)
    print("  - train_mse_bar_chart.png", flush=True)
    print("  - train_rmse_bar_chart.png", flush=True)
    print("  - train_r2_bar_chart.png", flush=True)
    print("  - val_mse_bar_chart.png", flush=True)
    print("  - val_rmse_bar_chart.png", flush=True)
    print("  - val_r2_bar_chart.png", flush=True)

    return final_results_df


if __name__ == "__main__":
    run_activation_data_loss_search()
