from __future__ import annotations

import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
from models.neural_network import neural_network_utils

import copy
import os
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import MODEL_SPECS, RANDOM_STATE
from data_utils import get_xy, load_dataset, split_dataset
from feature_builders import EngineFeatureBuilder


# Utilities

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


save_predictions = partial(model_utils.save_predictions, include_residual=False, flatten=True)


# Feature preprocessing cache
@dataclass
class CachedSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float
    feature_names: list[str]


class FeatureCache:
    def __init__(self):
        self._cache = {}

    def get_or_build(self, *, feature_level, train_df, val_df, test_df):
        if feature_level in self._cache:
            return self._cache[feature_level]

        x_train_raw, y_train = get_xy(train_df)
        x_val_raw, y_val = get_xy(val_df)
        x_test_raw, y_test = get_xy(test_df)

        builder = EngineFeatureBuilder(level=feature_level)
        x_train_feat = builder.fit_transform(x_train_raw)
        x_val_feat = builder.transform(x_val_raw)
        x_test_feat = builder.transform(x_test_raw)

        medians = x_train_feat.median(axis=0)
        x_train_feat = x_train_feat.fillna(medians)
        x_val_feat = x_val_feat.fillna(medians)
        x_test_feat = x_test_feat.fillna(medians)

        x_mean = x_train_feat.mean(axis=0).to_numpy(dtype=np.float32)
        x_std = x_train_feat.std(axis=0, ddof=0).replace(0, 1.0).to_numpy(dtype=np.float32)

        x_train_np = x_train_feat.to_numpy(dtype=np.float32)
        x_val_np = x_val_feat.to_numpy(dtype=np.float32)
        x_test_np = x_test_feat.to_numpy(dtype=np.float32)

        x_train_np = (x_train_np - x_mean) / x_std
        x_val_np = (x_val_np - x_mean) / x_std
        x_test_np = (x_test_np - x_mean) / x_std

        y_train_np = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)
        y_val_np = np.asarray(y_val, dtype=np.float32).reshape(-1, 1)
        y_test_np = np.asarray(y_test, dtype=np.float32).reshape(-1, 1)

        y_mean = float(np.mean(y_train_np))
        y_std = float(np.std(y_train_np))
        if y_std == 0.0:
            y_std = 1.0

        y_train_scaled = (y_train_np - y_mean) / y_std
        y_val_scaled = (y_val_np - y_mean) / y_std
        y_test_scaled = (y_test_np - y_mean) / y_std

        cached = CachedSplit(
            x_train=x_train_np,
            y_train=y_train_scaled,
            x_val=x_val_np,
            y_val=y_val_scaled,
            x_test=x_test_np,
            y_test=y_test_scaled,
            x_mean=x_mean,
            x_std=x_std,
            y_mean=y_mean,
            y_std=y_std,
            feature_names=list(x_train_feat.columns),
        )
        self._cache[feature_level] = cached
        return cached


# Model definition
class TorchMLPRegressor(nn.Module):
    def __init__(self, input_dim, hidden_layer_sizes, dropout=0.0):
        super().__init__()

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_layer_sizes:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# Training
@dataclass
class TrainConfig:
    feature_level: str
    hidden_layer_sizes: tuple[int, ...]
    alpha: float
    learning_rate_init: float
    max_iter: int
    batch_size: int = 2048
    early_stopping: bool = True
    validation_fraction: float = 0.1
    n_iter_no_change: int = 25
    tol: float = 1e-4
    dropout: float = 0.0
    lr_reduce_factor: float = 0.5
    lr_reduce_patience: int = 5
    min_lr: float = 1e-6
    use_amp: bool = True
    use_compile: bool = True
    num_workers: int = 0


@dataclass
class TrainArtifacts:
    model_state: dict[str, torch.Tensor]
    history: dict[str, list[float]]
    es_best_loss: float


def make_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def numpy_to_loader(x, y, *, batch_size, shuffle, num_workers, pin_memory):
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )


def build_inner_train_es_split(x_train, y_train, *, validation_fraction, random_state):
    idx = np.arange(len(x_train))
    train_idx, es_idx = train_test_split(
        idx,
        test_size=validation_fraction,
        random_state=random_state,
        shuffle=True,
    )
    return x_train[train_idx], y_train[train_idx], x_train[es_idx], y_train[es_idx]


@torch.no_grad()
def predict_scaled(model, x_np, *, device, batch_size=8192, use_amp=True):
    model.eval()
    outputs = []
    x_tensor = torch.from_numpy(x_np)

    for start in range(0, len(x_np), batch_size):
        xb = x_tensor[start : start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(use_amp and device.type == "cuda")):
            preds = model(xb)
        outputs.append(preds.float().cpu().numpy())

    return np.concatenate(outputs, axis=0)


def inverse_scale_y(y_scaled, y_mean, y_std):
    return y_scaled * y_std + y_mean


def train_one_model(*, model_name, config, cached, output_dir, device):
    x_fit, y_fit, x_es, y_es = build_inner_train_es_split(
        cached.x_train,
        cached.y_train,
        validation_fraction=config.validation_fraction,
        random_state=RANDOM_STATE,
    )

    # move the full train / early-stop splits to the target device once
    x_fit_tensor = torch.from_numpy(x_fit).to(device)
    y_fit_tensor = torch.from_numpy(y_fit).to(device)
    es_x = torch.from_numpy(x_es).to(device)
    es_y = torch.from_numpy(y_es).to(device)

    model = TorchMLPRegressor(
        input_dim=cached.x_train.shape[1],
        hidden_layer_sizes=config.hidden_layer_sizes,
        dropout=config.dropout,
    ).to(device)

    if config.use_compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate_init,
        weight_decay=config.alpha,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.lr_reduce_factor,
        patience=config.lr_reduce_patience,
        min_lr=config.min_lr,
    )
    criterion = nn.MSELoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(config.use_amp and device.type == "cuda"))

    best_state = copy.deepcopy(model.state_dict())
    best_es_loss = float("inf")
    epochs_without_improvement = 0
    history = {"epoch": [], "train_loss": [], "es_loss": []}

    n = x_fit_tensor.shape[0]
    batch_size = min(config.batch_size, n)

    for epoch in range(1, config.max_iter + 1):
        model.train()
        train_losses = []

        # Shuffle directly on device
        perm = torch.randperm(n, device=device)

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_fit_tensor[idx]
            yb = y_fit_tensor[idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(config.use_amp and device.type == "cuda"),
            ):
                preds = model(xb)
                loss = criterion(preds, yb)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(float(loss.detach().cpu().item()))

        model.eval()
        with torch.no_grad():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(config.use_amp and device.type == "cuda"),
            ):
                es_preds = model(es_x)
                es_loss = float(criterion(es_preds, es_y).detach().cpu().item())

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        scheduler.step(es_loss)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["es_loss"].append(es_loss)

        if es_loss < (best_es_loss - config.tol):
            best_es_loss = es_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if config.early_stopping and epochs_without_improvement >= config.n_iter_no_change:
            break

    model.load_state_dict(best_state)

    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(model_dir / "loss_curve.csv", index=False)
    neural_network_utils.plot_training_history(history, model_dir / "loss_curve.png", f"{model_name} loss")

    return model, TrainArtifacts(
        model_state=best_state,
        history=history,
        es_best_loss=best_es_loss,
    )


def evaluate_and_save_splits(*, model_name, model, cached, output_dir, device, batch_size, use_amp):
    rows = []
    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    split_payload = {
        "train": (cached.x_train, cached.y_train),
        "val": (cached.x_val, cached.y_val),
        "test": (cached.x_test, cached.y_test),
    }

    for split_name, (x_scaled, y_scaled) in split_payload.items():
        preds_scaled = predict_scaled(
            model,
            x_scaled,
            device=device,
            batch_size=batch_size,
            use_amp=use_amp,
        )

        y_true = inverse_scale_y(y_scaled, cached.y_mean, cached.y_std).reshape(-1)
        y_pred = inverse_scale_y(preds_scaled, cached.y_mean, cached.y_std).reshape(-1)
        metrics = model_utils.compute_array_metrics(y_true, y_pred)

        save_predictions(y_true, y_pred, model_dir / f"{split_name}_predictions.csv")
        rows.append({"split": split_name, **metrics})

    return rows


# Main experiment entry point

def train_and_score_suite_torch(
    csv_path='../../data/processed/merged_out.csv',
    output_dir='outputs/torch_neural_results',
):
    set_seed(RANDOM_STATE)

    device = make_device()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    df = load_dataset(csv_path)
    train_df, val_df, test_df = split_dataset(df, random_state=RANDOM_STATE)
    train_df.to_csv(output_dir / "train_split.csv", index=False)
    val_df.to_csv(output_dir / "val_split.csv", index=False)
    test_df.to_csv(output_dir / "test_split.csv", index=False)

    feature_cache = FeatureCache()
    metrics_rows = []
    best_model_name = None
    best_val_rmse = float("inf")

    default_num_workers = 0 if os.name == "nt" else min(4, os.cpu_count() or 0)

    for model_name, spec in MODEL_SPECS.items():
        print(f"Training {model_name} on {device}...")

        cached = feature_cache.get_or_build(
            feature_level=spec["feature_level"],
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
        )

        train_cfg = TrainConfig(
            feature_level=spec["feature_level"],
            hidden_layer_sizes=tuple(spec["hidden_layer_sizes"]),
            alpha=float(spec["alpha"]),
            learning_rate_init=float(spec["learning_rate_init"]),
            max_iter=int(spec["max_iter"]),
            batch_size=2048,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=25,
            tol=1e-4,
            dropout=0.0,
            use_amp=True,
            use_compile=(device.type == "cuda"),
            num_workers=default_num_workers,
        )

        model, artifacts = train_one_model(
            model_name=model_name,
            config=train_cfg,
            cached=cached,
            output_dir=output_dir,
            device=device,
        )

        split_rows = evaluate_and_save_splits(
            model_name=model_name,
            model=model,
            cached=cached,
            output_dir=output_dir,
            device=device,
            batch_size=max(train_cfg.batch_size, 8192),
            use_amp=train_cfg.use_amp,
        )

        for row in split_rows:
            metrics_rows.append(
                {
                    "model": model_name,
                    "feature_level": spec["feature_level"],
                    "hidden_layer_sizes": str(spec["hidden_layer_sizes"]),
                    "alpha": spec["alpha"],
                    "learning_rate_init": spec["learning_rate_init"],
                    "max_iter": spec["max_iter"],
                    "split": row["split"],
                    "rmse": row["rmse"],
                    "mae": row["mae"],
                    "r2": row["r2"],
                    "best_es_loss_scaled": artifacts.es_best_loss,
                    "epochs_ran": len(artifacts.history["epoch"]),
                }
            )

        val_row = next(r for r in split_rows if r["split"] == "val")
        if val_row["rmse"] < best_val_rmse:
            best_val_rmse = val_row["rmse"]
            best_model_name = model_name

        torch.save(
            {
                "model_name": model_name,
                "state_dict": model.state_dict(),
                "input_dim": cached.x_train.shape[1],
                "feature_names": cached.feature_names,
                "x_mean": cached.x_mean,
                "x_std": cached.x_std,
                "y_mean": cached.y_mean,
                "y_std": cached.y_std,
                "spec": spec,
            },
            output_dir / model_name / "model.pt",
        )

    metrics_df = model_utils.save_metrics(metrics_rows, output_dir / "model_metrics.csv")
    pivot = metrics_df.pivot_table(index="model", columns="split", values=["rmse", "mae", "r2"])
    pivot.to_csv(output_dir / "model_metrics_pivot.csv")

    if best_model_name is None:
        raise RuntimeError("No model trained successfully.")

    best_spec = MODEL_SPECS[best_model_name]
    cached_best = feature_cache.get_or_build(
        feature_level=best_spec["feature_level"],
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )

    # Final retrain on train+val, then evaluate once on held-out test
    train_val_df = pd.concat([train_df, val_df], axis=0, ignore_index=True)
    final_cache = FeatureCache().get_or_build(
        feature_level=best_spec["feature_level"],
        train_df=train_val_df,
        val_df=test_df,
        test_df=test_df,
    )
    final_cfg = TrainConfig(
        feature_level=best_spec["feature_level"],
        hidden_layer_sizes=tuple(best_spec["hidden_layer_sizes"]),
        alpha=float(best_spec["alpha"]),
        learning_rate_init=float(best_spec["learning_rate_init"]),
        max_iter=int(best_spec["max_iter"]),
        batch_size=2048,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        tol=1e-4,
        dropout=0.0,
        use_amp=True,
        use_compile=(device.type == "cuda"),
        num_workers=default_num_workers,
    )
    final_model, final_artifacts = train_one_model(
        model_name="best_model_final",
        config=final_cfg,
        cached=final_cache,
        output_dir=output_dir,
        device=device,
    )

    final_test_scaled = predict_scaled(
        final_model,
        final_cache.x_test,
        device=device,
        batch_size=max(final_cfg.batch_size, 8192),
        use_amp=final_cfg.use_amp,
    )
    final_test_true = inverse_scale_y(final_cache.y_test, final_cache.y_mean, final_cache.y_std).reshape(-1)
    final_test_pred = inverse_scale_y(final_test_scaled, final_cache.y_mean, final_cache.y_std).reshape(-1)
    final_test_metrics = model_utils.compute_array_metrics(final_test_true, final_test_pred)

    save_predictions(final_test_true, final_test_pred, output_dir / "best_model_test_predictions.csv")
    torch.save(
        {
            "model_name": best_model_name,
            "state_dict": final_model.state_dict(),
            "input_dim": final_cache.x_train.shape[1],
            "feature_names": final_cache.feature_names,
            "x_mean": final_cache.x_mean,
            "x_std": final_cache.x_std,
            "y_mean": final_cache.y_mean,
            "y_std": final_cache.y_std,
            "spec": best_spec,
            "epochs_ran": len(final_artifacts.history["epoch"]),
        },
        output_dir / "best_model.pt",
    )

    best_summary_lines = [
        f"best_model={best_model_name}",
        f"feature_level={best_spec['feature_level']}",
        f"hidden_layer_sizes={best_spec['hidden_layer_sizes']}",
        f"alpha={best_spec['alpha']}",
        f"learning_rate_init={best_spec['learning_rate_init']}",
        f"max_iter={best_spec['max_iter']}",
        f"device={device}",
        f"feature_count={len(cached_best.feature_names)}",
        f"best_val_rmse={best_val_rmse:.6f}",
        f"final_test_rmse={final_test_metrics['rmse']:.6f}",
        f"final_test_mae={final_test_metrics['mae']:.6f}",
        f"final_test_r2={final_test_metrics['r2']:.6f}",
    ]
    (output_dir / "best_model_summary.txt").write_text(
        "\n".join(best_summary_lines) + "\n",
        encoding="utf-8",
    )

    print(f"Saved outputs to: {output_dir}")
    print(f"Best validation model: {best_model_name}")
    print(f"Final test metrics: {final_test_metrics}")


if __name__ == "__main__":
    train_and_score_suite_torch()
