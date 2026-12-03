import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
from models.neural_network import neural_network_utils

print("starting script", flush=True)
print("importing stdlib", flush=True)
import os
import traceback

print("importing third-party libs", flush=True)
import matplotlib
matplotlib.use("Agg")
import multiprocessing as mp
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
OUTPUT_DIR = Path("outputs/torch_activation_data_loss_local_search_dynamic_cpu_gpu")
BASE_MODEL_NAME = "NN0_raw_small"

MIN_DEPTH = 2
MAX_DEPTH = 10
SIZE_MIN = 20
SIZE_MAX = 256
SIZE_STEP = 4

# Local-search settings
NUM_RANDOM_STARTS = 4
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
GPU_BATCH_SIZE = 65536
GPU_EVAL_BATCH_SIZE = 262144
CPU_BATCH_SIZE = 16384
CPU_EVAL_BATCH_SIZE = 65536

USE_AMP = True
USE_TF32 = True
USE_FUSED_ADAM = True
USE_COMPILE_FOR_FINAL_MODEL = False

SEARCH_EPOCH_MULTIPLIER = 0.35
SEARCH_PATIENCE = 8
FINAL_PATIENCE = 20
PIN_BEST_STATE_TO_CPU = True
GPU_PRELOAD_ALL_VARIANTS = True
PRINT_TENSOR_MEMORY_SUMMARY = True

# Activations / data modes / losses
ACTIVATIONS = ["sigmoid", "relu", "leaky_relu", "prelu", "elu"]
DATA_MODES = ["original", "gaussianized"]
LOSSES = ["MLSE", "MAE", "MSE", "Huber"]
DEFAULT_OUTPUT_ACTIVATION = "linear"
EXTRA_OUTPUT_ACTIVATION_BY_HIDDEN = {}

# Worker settings
ENABLE_CPU_WORKER = True
CPU_NUM_THREADS = max(1, os.cpu_count() or 1)
CPU_NUM_INTEROP_THREADS = max(1, min(8, CPU_NUM_THREADS // 2))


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


get_activation = partial(
    model_utils.get_activation,
    activation_names=('sigmoid', 'relu', 'leaky_relu', 'prelu', 'elu'),
)


try_enable_cuda_speedups = partial(model_utils.try_enable_cuda_speedups, use_tf32=USE_TF32)


def configure_cpu_threads():
    torch.set_num_threads(CPU_NUM_THREADS)
    try:
        torch.set_num_interop_threads(CPU_NUM_INTEROP_THREADS)
    except RuntimeError:
        # Can only be set before parallel work starts in some environments
        pass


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
            activation_factory=get_activation,
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


build_data_variants = partial(
    model_utils.build_data_variants,
    random_state=RANDOM_STATE,
    inverse_scale_y=inverse_scale_y,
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


@torch.no_grad()
def compute_val_rmse_only(*, model, x_val, y_val, x_val_t, device, eval_batch_size, use_amp):
    preds = model_utils.predict_model(
        model,
        x_val,
        x_t=x_val_t,
        device=device,
        batch_size=eval_batch_size,
        use_amp=use_amp,
    )
    return float(compute_metrics_full(y_val, preds)["rmse"])


train_one_custom_model = partial(
    neural_network_utils.train_cached_model,
    model_factory=MLPRegressor, set_seed=set_seed,
    make_optimizer=make_optimizer, pin_best_state_to_cpu=PIN_BEST_STATE_TO_CPU,
)


make_split_bar_chart = partial(
    model_utils.make_split_bar_chart,
    label_columns=('activation', 'data_mode', 'loss_name'),
)


def prepare_shared_splits(csv_path, output_dir):
    print(f"Loading dataset from: {csv_path}", flush=True)
    df = load_dataset(csv_path)
    train_df, val_df, test_df = split_dataset(df, random_state=RANDOM_STATE)
    train_df.to_csv(output_dir / "train_split.csv", index=False)
    val_df.to_csv(output_dir / "val_split.csv", index=False)
    test_df.to_csv(output_dir / "test_split.csv", index=False)


def load_worker_data(*, csv_path, base_spec, device, preload_to_gpu):
    df = load_dataset(csv_path)
    train_df, val_df, test_df = split_dataset(df, random_state=RANDOM_STATE)
    feature_cache = FeatureCache()
    cached = feature_cache.get_or_build(
        feature_level=base_spec["feature_level"],
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )
    data_variants = build_data_variants(cached)
    return neural_network_utils.maybe_preload_variants_to_device(data_variants, device, preload_to_gpu=preload_to_gpu)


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
    worker_name,
    train_batch_size,
    eval_batch_size,
    search_patience,
    final_patience,
):
    rng = np.random.default_rng(combo_seed(combo_idx))
    evaluated = {}
    search_trace = []
    best_result = None

    combo_dir = output_dir / f"{combo_idx:02d}_{activation_name}_{output_activation_name}_{data_mode}_{loss_name}"
    combo_dir.mkdir(parents=True, exist_ok=True)

    search_epochs = max(8, int(round(float(base_spec["max_iter"]) * SEARCH_EPOCH_MULTIPLIER)))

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
                max_epochs=search_epochs,
                batch_size=train_batch_size,
                eval_batch_size=eval_batch_size,
                patience=search_patience,
                device=device,
                use_amp=USE_AMP,
                seed=architecture_seed(depth, width, combo_idx),
                compile_model=False,
            )

            val_rmse = compute_val_rmse_only(
                model=model,
                x_val=combo_data["x_val"],
                y_val=combo_data["y_val"],
                x_val_t=combo_data.get("x_val_t"),
                device=device,
                eval_batch_size=eval_batch_size,
                use_amp=USE_AMP,
            )

            result = {
                "activation": activation_name,
                "output_activation": output_activation_name,
                "data_mode": data_mode,
                "loss_name": loss_name,
                "worker_name": worker_name,
                "depth": depth,
                "hidden_layer_size": width,
                "hidden_layer_sizes": str(hidden_layer_sizes),
                "status": "ok",
                "epochs_ran": int(artifacts["epochs_ran"]),
                "best_val_loss": float(artifacts["best_val_loss"]),
                "val_rmse": float(val_rmse),
            }
        except Exception as exc:
            result = {
                "activation": activation_name,
                "output_activation": output_activation_name,
                "data_mode": data_mode,
                "loss_name": loss_name,
                "worker_name": worker_name,
                "depth": depth,
                "hidden_layer_size": width,
                "hidden_layer_sizes": str(hidden_layer_sizes),
                "status": f"error: {type(exc).__name__}: {exc}",
                "epochs_ran": np.nan,
                "best_val_loss": np.nan,
                "val_rmse": np.nan,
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
                    "worker_name": worker_name,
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
        batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        patience=final_patience,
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
            "worker_name": worker_name,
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
        batch_size=eval_batch_size,
        use_amp=USE_AMP,
    )
    final_val_metrics = evaluate_model_on_split(
        model=final_model,
        x=combo_data["x_val"],
        y=combo_data["y_val"],
        x_t=combo_data.get("x_val_t"),
        device=device,
        batch_size=eval_batch_size,
        use_amp=USE_AMP,
    )
    final_test_metrics = evaluate_model_on_split(
        model=final_model,
        x=combo_data["x_test"],
        y=combo_data["y_test"],
        x_t=combo_data.get("x_test_t"),
        device=device,
        batch_size=eval_batch_size,
        use_amp=USE_AMP,
    )

    summary = {
        "activation": activation_name,
        "output_activation": output_activation_name,
        "data_mode": data_mode,
        "loss_name": loss_name,
        "worker_name": worker_name,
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


def worker_main(*, worker_name, device_name, csv_path, output_dir, job_queue, result_queue):
    try:
        set_seed(RANDOM_STATE)
        device = torch.device(device_name)
        output_dir_path = Path(output_dir)
        base_spec = MODEL_SPECS[BASE_MODEL_NAME]

        if device.type == "cuda":
            try_enable_cuda_speedups(device)
            print(f"[{worker_name}] cuda device: {torch.cuda.get_device_name(0)}", flush=True)
            train_batch_size = GPU_BATCH_SIZE
            eval_batch_size = GPU_EVAL_BATCH_SIZE
            preload_to_gpu = GPU_PRELOAD_ALL_VARIANTS
        else:
            configure_cpu_threads()
            print(
                f"[{worker_name}] cpu threads={torch.get_num_threads()} interop={CPU_NUM_INTEROP_THREADS}",
                flush=True,
            )
            train_batch_size = CPU_BATCH_SIZE
            eval_batch_size = CPU_EVAL_BATCH_SIZE
            preload_to_gpu = False

        data_variants = load_worker_data(
            csv_path=csv_path,
            base_spec=base_spec,
            device=device,
            preload_to_gpu=preload_to_gpu,
        )

        if PRINT_TENSOR_MEMORY_SUMMARY and device.type == "cuda":
            for mode_name, mode_data in data_variants.items():
                if mode_data.get("on_device"):
                    print(
                        f"[{worker_name}] {mode_name} GPU tensor footprint: {model_utils.estimate_variant_memory_gb(mode_data):.3f} GB",
                        flush=True,
                    )

        while True:
            job = job_queue.get()
            if job is None:
                result_queue.put({"type": "worker_done", "worker_name": worker_name})
                break

            combo_idx = int(job["combo_idx"])
            activation_name = str(job["activation"])
            output_activation_name = str(job["output_activation"])
            data_mode = str(job["data_mode"])
            loss_name = str(job["loss_name"])

            print(
                f"[{worker_name}] starting combo {combo_idx}: "
                f"{activation_name}|{data_mode}|{loss_name}",
                flush=True,
            )

            try:
                summary, _, _ = run_local_search_for_combo(
                    combo_idx=combo_idx,
                    activation_name=activation_name,
                    output_activation_name=output_activation_name,
                    data_mode=data_mode,
                    loss_name=loss_name,
                    combo_data=data_variants[data_mode],
                    base_spec=base_spec,
                    device=device,
                    output_dir=output_dir_path,
                    worker_name=worker_name,
                    train_batch_size=train_batch_size,
                    eval_batch_size=eval_batch_size,
                    search_patience=SEARCH_PATIENCE,
                    final_patience=FINAL_PATIENCE,
                )
                result_queue.put(
                    {
                        "type": "summary",
                        "worker_name": worker_name,
                        "combo_idx": combo_idx,
                        "summary": summary,
                    }
                )
                print(
                    f"[{worker_name}] finished combo {combo_idx}: "
                    f"depth={summary['depth']} width={summary['hidden_layer_size']} "
                    f"val_rmse={summary['val_rmse']:.6f}",
                    flush=True,
                )
            except Exception as exc:
                result_queue.put(
                    {
                        "type": "error",
                        "worker_name": worker_name,
                        "combo_idx": combo_idx,
                        "activation": activation_name,
                        "data_mode": data_mode,
                        "loss_name": loss_name,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                print(f"[{worker_name}] combo {combo_idx} failed: {exc}", flush=True)

    except Exception as exc:
        result_queue.put(
            {
                "type": "worker_crash",
                "worker_name": worker_name,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def build_model_configs():
    model_configs = []
    combo_idx = 0
    for activation_name in ACTIVATIONS:
        output_activations = [DEFAULT_OUTPUT_ACTIVATION] + EXTRA_OUTPUT_ACTIVATION_BY_HIDDEN.get(activation_name, [])
        for output_activation_name in output_activations:
            for data_mode in DATA_MODES:
                for loss_name in LOSSES:
                    combo_idx += 1
                    model_configs.append(
                        {
                            "combo_idx": combo_idx,
                            "activation": activation_name,
                            "output_activation": output_activation_name,
                            "data_mode": data_mode,
                            "loss_name": loss_name,
                        }
                    )
    return model_configs


def run_activation_data_loss_search(csv_path=CSV_PATH, output_dir=OUTPUT_DIR):
    set_seed(RANDOM_STATE)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    main_device = make_device()
    if main_device.type == "cuda":
        try_enable_cuda_speedups(main_device)
        print("cuda is valid", flush=True)
        print(f"cuda device: {torch.cuda.get_device_name(0)}", flush=True)

    prepare_shared_splits(csv_path, output_dir)
    base_spec = MODEL_SPECS[BASE_MODEL_NAME]

    model_configs = build_model_configs()
    total_combos = len(model_configs)
    print(f"Total final models to train: {total_combos}", flush=True)

    ctx = mp.get_context("spawn")
    job_queue = ctx.Queue()
    result_queue = ctx.Queue()

    for job in model_configs:
        job_queue.put(job)

    worker_specs = []
    if main_device.type == "cuda":
        worker_specs.append(("gpu", "cuda"))
    if ENABLE_CPU_WORKER:
        worker_specs.append(("cpu", "cpu"))
    if not worker_specs:
        worker_specs.append(("cpu", "cpu"))

    for _ in worker_specs:
        job_queue.put(None)

    workers = []
    for worker_name, device_name in worker_specs:
        proc = ctx.Process(
            target=worker_main,
            kwargs={
                "worker_name": worker_name,
                "device_name": device_name,
                "csv_path": str(csv_path),
                "output_dir": str(output_dir),
                "job_queue": job_queue,
                "result_queue": result_queue,
            },
        )
        proc.start()
        workers.append(proc)

    final_rows = []
    error_rows = []
    done_workers = 0

    while done_workers < len(workers):
        msg = result_queue.get()
        msg_type = msg.get("type")

        if msg_type == "summary":
            summary = dict(msg["summary"])
            final_rows.append(summary)
            print(
                f"[main] received combo {msg['combo_idx']} from {msg['worker_name']}: "
                f"{summary['activation']}|{summary['data_mode']}|{summary['loss_name']} "
                f"val_rmse={summary['val_rmse']:.6f}",
                flush=True,
            )
        elif msg_type == "error":
            error_rows.append(dict(msg))
            print(
                f"[main] combo {msg['combo_idx']} failed on {msg['worker_name']}: {msg['error_type']}: {msg['error']}",
                flush=True,
            )
        elif msg_type == "worker_done":
            done_workers += 1
            print(f"[main] worker finished: {msg['worker_name']}", flush=True)
        elif msg_type == "worker_crash":
            error_rows.append(dict(msg))
            done_workers += 1
            print(
                f"[main] worker crashed: {msg['worker_name']}: {msg['error_type']}: {msg['error']}",
                flush=True,
            )
        else:
            error_rows.append({"type": "unknown_message", "payload": str(msg)})
            print(f"[main] unknown message: {msg}", flush=True)

    for proc in workers:
        proc.join()

    final_results_df = pd.DataFrame(final_rows).sort_values(
        by=["activation", "output_activation", "data_mode", "loss_name"]
    ).reset_index(drop=True)

    final_results_df.to_csv(output_dir / "final_model_results.csv", index=False)

    if error_rows:
        pd.DataFrame(error_rows).to_csv(output_dir / "worker_errors.csv", index=False)

    for split_name in ["train", "val"]:
        for metric in ["mse", "rmse", "r2"]:
            make_split_bar_chart(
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
        f"main_device={main_device}",
        f"num_random_starts={NUM_RANDOM_STARTS}",
        f"max_steps_per_start={MAX_STEPS_PER_START}",
        f"min_depth={MIN_DEPTH}",
        f"max_depth={MAX_DEPTH}",
        f"size_step={SIZE_STEP}",
        f"total_final_models={len(model_configs)}",
        f"completed_final_models={len(final_results_df)}",
        f"gpu_batch_size={GPU_BATCH_SIZE}",
        f"gpu_eval_batch_size={GPU_EVAL_BATCH_SIZE}",
        f"cpu_batch_size={CPU_BATCH_SIZE}",
        f"cpu_eval_batch_size={CPU_EVAL_BATCH_SIZE}",
        f"use_amp={USE_AMP}",
        f"use_tf32={USE_TF32}",
        f"use_fused_adam={USE_FUSED_ADAM}",
        f"gpu_preload_all_variants={GPU_PRELOAD_ALL_VARIANTS}",
        f"enable_cpu_worker={ENABLE_CPU_WORKER}",
        f"workers={','.join(name for name, _ in worker_specs)}",
        "gaussianized_inputs_only=true",
        "metrics_reported_in_original_target_units=true",
    ]
    (output_dir / "run_summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"\nFinished {len(final_results_df)} final models.", flush=True)
    print(f"Saved results to: {output_dir.resolve()}", flush=True)
    print("Generated charts:", flush=True)
    print("  - train_mse_bar_chart.png", flush=True)
    print("  - train_rmse_bar_chart.png", flush=True)
    print("  - train_r2_bar_chart.png", flush=True)
    print("  - val_mse_bar_chart.png", flush=True)
    print("  - val_rmse_bar_chart.png", flush=True)
    print("  - val_r2_bar_chart.png", flush=True)
    if error_rows:
        print("Some jobs failed; see worker_errors.csv", flush=True)

    return final_results_df


if __name__ == "__main__":
    mp.freeze_support()
    run_activation_data_loss_search()
