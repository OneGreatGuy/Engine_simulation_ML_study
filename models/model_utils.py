"""Shared data, evaluation, plotting, and search helpers for the model scripts.

Script-specific settings and model factories are explicit keyword arguments.
Scripts can bind those arguments with functools.partial while retaining their
existing local function names. Optional libraries are imported inside helpers,
so importing this module does not require PyTorch or pyGAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


@dataclass
class SplitData:
    X_train: Any
    X_val: Any
    X_test: Any
    y_train: Any
    y_val: Any
    y_test: Any


@dataclass
class PreparedData:
    X_train_t: Any
    X_val_t: Any
    X_test_t: Any
    y_train: Any
    y_val: Any
    y_test: Any
    preprocessor: Any


def split_xy_dataset(
    df, target_col, test_size, val_size, random_state, *,
    feature_columns=None, drop_missing_target=True, validate_target=True,
    missing_target_message="Target column '{target_col}' not found. Columns: {columns}",
):
    """Split supervised inputs train-first, preserving their original indexes."""
    from sklearn.model_selection import train_test_split

    if validate_target and target_col not in df.columns:
        raise ValueError(missing_target_message.format(target_col=target_col, columns=list(df.columns)))
    data = df.copy().dropna(subset=[target_col]) if drop_missing_target else df
    X = data.drop(columns=[target_col]) if feature_columns is None else data[feature_columns].copy()
    y = data[target_col].copy()
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size + val_size, random_state=random_state, shuffle=True
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=test_size / (test_size + val_size),
        random_state=random_state, shuffle=True,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def split_dataset(df, target_col, test_size, val_size, random_state) -> SplitData:
    """Return the standard tree-model train/validation/test container."""
    return SplitData(*split_xy_dataset(df, target_col, test_size, val_size, random_state))


def split_dataframes(df, random_state, val_fraction, test_fraction, *, test_first=False, validate_fractions=True):
    """Split whole frames, explicitly retaining either historical split order."""
    from sklearn.model_selection import train_test_split

    if validate_fractions:
        if not 0 < val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1.")
        if not 0 < test_fraction < 1:
            raise ValueError("test_fraction must be between 0 and 1.")
        if val_fraction + test_fraction >= 1:
            raise ValueError("val_fraction + test_fraction must be less than 1.")
    if test_first:
        train_val, test = train_test_split(df, test_size=test_fraction, random_state=random_state, shuffle=True)
        train, val = train_test_split(
            train_val, test_size=val_fraction / (1.0 - test_fraction), random_state=random_state, shuffle=True
        )
    else:
        train, temp = train_test_split(
            df, test_size=val_fraction + test_fraction, random_state=random_state, shuffle=True
        )
        val, test = train_test_split(
            temp, test_size=test_fraction / (val_fraction + test_fraction), random_state=random_state, shuffle=True
        )
    return tuple(frame.reset_index(drop=True) for frame in (train, val, test))


def split_dataframe_dataset(df, *, test_size, val_size, random_state):
    """Preserve the test-first split used by linear/neural data_utils modules."""
    return split_dataframes(df, random_state, val_size, test_size, test_first=True, validate_fractions=False)


def regression_metrics(y_true, y_pred, *, metric_names=("rmse", "mae", "r2"), result_factory=dict):
    """Compute sklearn metrics with each caller's original keys and order."""
    import math
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mse = mean_squared_error(y_true, y_pred)
    scores = {"rmse": float(math.sqrt(mse)), "mae": float(mean_absolute_error(y_true, y_pred)),
              "r2": float(r2_score(y_true, y_pred)), "mse": float(mse)}
    return result_factory(**{name: scores[name] for name in metric_names})


def save_json(path, data, *, numpy_values=False):
    """Write JSON; opt in to the grid scripts' NumPy/scalar fallback policy."""
    import json

    def convert(obj):
        import numpy as np
        return obj.item() if isinstance(obj, (np.integer, np.floating)) else str(obj)

    with open(path, "w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, **({"default": convert} if numpy_values else {}))


def load_tabular_dataset(csv_path, *, feature_columns, target_column, drop_missing=False):
    """Validate required CSV columns, optionally dropping incomplete rows."""
    import pandas as pd

    df = pd.read_csv(Path(csv_path))
    missing = sorted(set(feature_columns + [target_column]) - set(df.columns))
    if missing:
        prefix = "Missing required columns in CSV" if drop_missing else "Missing required columns"
        raise ValueError(f"{prefix}: {missing}")
    if drop_missing:
        return df.copy().dropna(subset=feature_columns + [target_column]).reset_index(drop=True)
    return df.copy()


def save_predictions(y_true, y_pred, output_path, *, include_residual=True, flatten=False, return_frame=False):
    """Write predictions while retaining each caller's CSV schema/return type."""
    import numpy as np
    import pandas as pd

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if flatten:
        y_true, y_pred = np.asarray(y_true).reshape(-1), np.asarray(y_pred).reshape(-1)
    values = {"y_true": y_true, "y_pred": y_pred}
    if include_residual:
        values["residual"] = np.asarray(y_true) - np.asarray(y_pred)
    frame = pd.DataFrame(values)
    frame.to_csv(output_path, index=False)
    if return_frame:
        return frame


def build_regression_pipeline(params, X_train, *, model_class):
    """Build the common imputation/encoding and estimator pipeline."""
    from sklearn.pipeline import Pipeline

    return Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", model_class(**params))])


def build_named_pipeline(model_name, params, X_train, *, make_model):
    """Adapt the multi-model tuning suite to the common pipeline builder."""
    return build_regression_pipeline(
        params, X_train, model_class=lambda **settings: make_model(model_name, settings)
    )


def fit_named_and_score(model_name, params, split, *, build_pipeline):
    """Adapt named-model scoring without duplicating prediction/metric work."""
    from functools import partial

    return fit_and_score(params, split, build_pipeline=partial(build_pipeline, model_name))


def architecture_seed(depth, width, combo_idx=0, *, random_state):
    return int(random_state + combo_idx * 100000 + depth * 1000 + width)


def valid_depth(depth, *, depth_values):
    return depth in depth_values


def choose_random_start(rng, tried_arches, *, depth_values, size_min, size_max, size_step):
    widths = range(size_min, size_max + 1, size_step)
    candidates = [(depth, width) for depth in depth_values for width in widths if (depth, width) not in tried_arches]
    return candidates[int(rng.integers(0, len(candidates)))] if candidates else None


def get_activation(name, *, activation_names=("sigmoid", "tanh", "leaky_relu", "prelu", "elu")):
    from torch import nn

    classes = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU,
               "leaky_relu": nn.LeakyReLU, "prelu": nn.PReLU, "elu": nn.ELU}
    if name not in activation_names:
        raise ValueError(f"Unknown activation: {name}")
    return classes[name]()


def make_split_bar_chart(df, *, split_name, metric, output_path,
                         label_columns=("activation", "output_activation", "data_mode", "loss_name")):
    import numpy as np
    import matplotlib.pyplot as plt

    plot_df = df.copy()
    labels = plot_df[label_columns[0]]
    for column in label_columns[1:]:
        labels = labels + "|" + plot_df[column]
    plot_df["model_label"] = labels
    plot_df = plot_df.sort_values(list(label_columns)).reset_index(drop=True)
    x = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(max(16, len(plot_df) * 0.45), 7))
    ax.bar(x, plot_df[f"{split_name}_{metric}"].to_numpy(dtype=float))
    ax.set_title(f"{split_name.title()} {metric.upper()} by final model")
    ax.set_xlabel("Model (activation | data mode | loss)")
    ax.set_ylabel(f"{split_name.title()} {metric.upper()}")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["model_label"], rotation=90, ha="center")
    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def label_value(value, *, missing_as_none=False):
    if value is None:
        return "None"
    if missing_as_none:
        import numpy as np
        if isinstance(value, float) and np.isnan(value):
            return "None"
    return str(value)


def _matching_rows(results, parameter, value, match_missing):
    if match_missing and value is None:
        return results[results[parameter].isna()]
    return results[results[parameter].apply(lambda item: item == value)]


def build_best_profile(results, param_name, ordered_values, metric, *,
                       score_prefixes=("val",), match_missing=False):
    """Summarize the best configuration at each parameter value."""
    import pandas as pd

    rows = []
    for value in ordered_values:
        subset = _matching_rows(results, param_name, value, match_missing)
        if subset.empty:
            continue
        best = subset.loc[choose_best_index(subset, f"val_{metric}")]
        row = {param_name: value, "label": label_value(value, missing_as_none=match_missing),
               "config_id": int(best["config_id"])}
        for prefix in score_prefixes:
            for name in ("mae", "rmse", "r2"):
                row[f"{prefix}_{name}"] = float(best[f"{prefix}_{name}"])
        rows.append(row)
    return pd.DataFrame(rows)


def build_pairwise_best_table(results, row_param, row_values, col_param, col_values,
                              metric, *, match_missing=False):
    import pandas as pd

    rows = []
    for row_value in row_values:
        for col_value in col_values:
            subset = _matching_rows(results, row_param, row_value, match_missing)
            subset = _matching_rows(subset, col_param, col_value, match_missing)
            if subset.empty:
                continue
            best = subset.loc[choose_best_index(subset, f"val_{metric}")]
            rows.append({
                row_param: row_value, col_param: col_value,
                "row_label": label_value(row_value, missing_as_none=match_missing),
                "col_label": label_value(col_value, missing_as_none=match_missing),
                "config_id": int(best["config_id"]),
                "val_metric": float(best[f"val_{metric}"]),
            })
    return pd.DataFrame(rows)


def plot_parameter_profile(profile_df, param_name, metric, output_path, *,
                           model_title, score_prefixes=("val",)):
    import numpy as np
    import matplotlib.pyplot as plt

    if profile_df.empty:
        return
    x = np.arange(len(profile_df))
    plt.figure(figsize=(11, 6))
    for prefix in score_prefixes:
        plt.plot(x, profile_df[f"{prefix}_{metric}"], marker="o",
                 label="validation" if prefix == "val" else prefix)
    best = choose_best_index(profile_df, f"val_{metric}")
    plt.scatter([best], [profile_df.loc[best, f"val_{metric}"]], s=120, marker="*",
                label=f"best val: {profile_df.loc[best, 'label']}")
    plt.xticks(x, profile_df["label"], rotation=45, ha="right")
    plt.xlabel(param_name)
    plt.ylabel(metric.upper())
    plt.title(f"{model_title}: best-over-others {metric.upper()} profile for {param_name}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_grid_heatmap(pair_df, row_param, col_param, row_order, col_order, metric,
                      output_path, *, model_title, missing_as_none=False):
    import numpy as np
    import matplotlib.pyplot as plt

    if pair_df.empty:
        return
    row_labels = [label_value(v, missing_as_none=missing_as_none) for v in row_order
                  if label_value(v, missing_as_none=missing_as_none) in set(pair_df["row_label"])]
    col_labels = [label_value(v, missing_as_none=missing_as_none) for v in col_order
                  if label_value(v, missing_as_none=missing_as_none) in set(pair_df["col_label"])]
    pivot = pair_df.pivot(index="row_label", columns="col_label", values="val_metric").reindex(
        index=row_labels, columns=col_labels
    )
    plt.figure(figsize=(10, 7))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label=f"validation {metric}")
    plt.xticks(np.arange(len(pivot.columns)), list(pivot.columns), rotation=45, ha="right")
    plt.yticks(np.arange(len(pivot.index)), list(pivot.index))
    plt.xlabel(col_param)
    plt.ylabel(row_param)
    plt.title(f"{model_title}: best-over-others validation {metric.upper()} for {row_param} vs {col_param}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_named_1d_sweep(df, sweep_name, model_title, metric_to_plot, out_path):
    return plot_1d_sweep(df, sweep_name, metric_to_plot, out_path, model_title=model_title)


def run_named_1d_sweep(split, model_name, model_title, sweep_name, values, base_params,
                       output_dir, metric_to_plot, *, fit_and_score, plot_1d_sweep):
    from functools import partial

    return run_1d_sweep(
        split, sweep_name, values, base_params, output_dir, metric_to_plot,
        model_name=model_name, fit_and_score=partial(fit_and_score, model_name),
        plot_1d_sweep=lambda df, name, metric, path: plot_1d_sweep(df, name, model_title, metric, path),
    )


def run_named_2d_sweep(split, model_name, model_title, row_param, row_values, col_param,
                       col_values, base_params, output_dir, metric_to_plot, *,
                       fit_and_score, plot_heatmap):
    from functools import partial

    return run_2d_sweep(
        split, row_param, row_values, col_param, col_values, base_params, output_dir,
        metric_to_plot, model_name=model_name, model_title=model_title,
        fit_and_score=partial(fit_and_score, model_name), plot_heatmap=plot_heatmap,
    )


OPTIMIZE_DIRECTION = {"mae": "min", "rmse": "min", "r2": "max"}
ALL_METRICS = ["mae", "rmse", "r2"]

def compute_array_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    import math
    import numpy as np
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = math.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot if ss_tot > 0 else 0.0)
    return {'rmse': float(rmse), 'mae': float(mae), 'r2': float(r2)}

def evaluate_single_config(config_id: int, combo: Dict[str, Any], base_params: Dict[str, Any], prepared: PreparedData, *, model_class) -> Dict[str, Any]:
    params = dict(base_params)
    params.update(combo)
    model = model_class(**params)
    model.fit(prepared.X_train_t, prepared.y_train)
    preds_val = model.predict(prepared.X_val_t)
    val_scores = regression_metrics(prepared.y_val, preds_val)
    return {'config_id': config_id, **params, 'val_mae': val_scores['mae'], 'val_rmse': val_scores['rmse'], 'val_r2': val_scores['r2']}

def fit_final_model_and_score(params: Dict[str, Any], prepared: PreparedData, *, model_class) -> Tuple[model_class, Dict[str, float]]:
    model = model_class(**params)
    model.fit(prepared.X_train_t, prepared.y_train)
    preds_train = model.predict(prepared.X_train_t)
    preds_val = model.predict(prepared.X_val_t)
    preds_test = model.predict(prepared.X_test_t)
    out: Dict[str, float] = {}
    for prefix, y_true, y_pred in [('train', prepared.y_train, preds_train), ('val', prepared.y_val, preds_val), ('test', prepared.y_test, preds_test)]:
        bundle = regression_metrics(y_true, y_pred)
        for k, v in bundle.items():
            out[f'{prefix}_{k}'] = v
    return (model, out)

def ensure_dir(path: str) -> None:
    import os
    os.makedirs(path, exist_ok=True)

def make_one_hot_encoder() -> OneHotEncoder:
    from sklearn.preprocessing import OneHotEncoder
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    import numpy as np
    numeric_cols = X.select_dtypes(include=[np.number, 'bool']).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    numeric_pipe = Pipeline(steps=[('imputer', SimpleImputer(strategy='median'))])
    categorical_pipe = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', make_one_hot_encoder())])
    return ColumnTransformer(transformers=[('num', numeric_pipe, numeric_cols), ('cat', categorical_pipe, categorical_cols)], remainder='drop')

def fit_and_score(params: Dict[str, Any], split: SplitData, *, build_pipeline) -> Dict[str, float]:
    pipe = build_pipeline(params, split.X_train)
    pipe.fit(split.X_train, split.y_train)
    preds_train = pipe.predict(split.X_train)
    preds_val = pipe.predict(split.X_val)
    preds_test = pipe.predict(split.X_test)
    out: Dict[str, float] = {}
    for prefix, y_true, y_pred in [('train', split.y_train, preds_train), ('val', split.y_val, preds_val), ('test', split.y_test, preds_test)]:
        bundle = regression_metrics(y_true, y_pred)
        for k, v in bundle.items():
            out[f'{prefix}_{k}'] = v
    return out

def choose_best_index(df: pd.DataFrame, metric_col: str) -> int:
    direction = OPTIMIZE_DIRECTION[metric_col.split('_')[-1]]
    return int(df[metric_col].idxmax() if direction == 'max' else df[metric_col].idxmin())

def save_top_configs(results: pd.DataFrame, output_dir: str, top_k: int) -> None:
    import os
    import pandas as pd
    rows: List[pd.DataFrame] = []
    for metric in ALL_METRICS:
        val_col = f'val_{metric}'
        ascending = metric != 'r2'
        top = results.sort_values(val_col, ascending=ascending).head(top_k).copy()
        top.insert(0, 'rank_metric', metric)
        rows.append(top)
    out_df = pd.concat(rows, axis=0, ignore_index=True)
    out_df.to_csv(os.path.join(output_dir, 'top_configs_by_metric.csv'), index=False)

def plot_sweep_heatmap(df: pd.DataFrame, row_param: str, col_param: str, value_col: str, title: str, out_path: str) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    pivot = df.pivot(index=row_param, columns=col_param, values=value_col)
    plt.figure(figsize=(10, 7))
    plt.imshow(pivot.values, aspect='auto')
    plt.colorbar(label=value_col)
    plt.xticks(np.arange(len(pivot.columns)), [str(c) for c in pivot.columns], rotation=45, ha='right')
    plt.yticks(np.arange(len(pivot.index)), [str(r) for r in pivot.index])
    plt.xlabel(col_param)
    plt.ylabel(row_param)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()

def parse_prediction_args() -> argparse.Namespace:
    import argparse
    parser = argparse.ArgumentParser(description='Predict brake_torque for new engine configurations.')
    parser.add_argument('--model', required=True, help='Path to best_model.joblib')
    parser.add_argument('--csv', required=True, help='Path to CSV containing feature columns')
    parser.add_argument('--output', default='predictions.csv', help='Path to save the output CSV with predicted_brake_torque')
    return parser.parse_args()

def inclusive_int_range(start: int, stop: int, step: int) -> list[int]:
    if step <= 0:
        raise ValueError('N_SPLINES_STEP must be > 0')
    if stop < start:
        raise ValueError('N_SPLINES_MAX must be >= N_SPLINES_MIN')
    return list(range(start, stop + 1, step))

def inclusive_float_range(start: float, stop: float, step: float, decimals: int=12) -> list[float]:
    if step <= 0:
        raise ValueError('LAMBDA_STEP must be > 0')
    if stop < start:
        raise ValueError('LAMBDA_MAX must be >= LAMBDA_MIN')
    values: list[float] = []
    current = float(start)
    eps = step * 1e-09
    while current <= stop + eps:
        values.append(round(current, decimals))
        current += step
    return values

def format_float(x: float) -> str:
    return f'{x:.6g}'

def prepare_data(split: SplitData, cast_float32: bool=False) -> PreparedData:
    import numpy as np
    preprocessor = build_preprocessor(split.X_train)
    X_train_t = preprocessor.fit_transform(split.X_train)
    X_val_t = preprocessor.transform(split.X_val)
    X_test_t = preprocessor.transform(split.X_test)
    if cast_float32:
        X_train_t = np.asarray(X_train_t, dtype=np.float32)
        X_val_t = np.asarray(X_val_t, dtype=np.float32)
        X_test_t = np.asarray(X_test_t, dtype=np.float32)
    else:
        X_train_t = np.asarray(X_train_t)
        X_val_t = np.asarray(X_val_t)
        X_test_t = np.asarray(X_test_t)
    return PreparedData(X_train_t=X_train_t, X_val_t=X_val_t, X_test_t=X_test_t, y_train=np.asarray(split.y_train), y_val=np.asarray(split.y_val), y_test=np.asarray(split.y_test), preprocessor=preprocessor)

def gradient_boosting_defaults(random_state: int) -> Dict[str, Any]:
    return {'loss': 'squared_error', 'n_estimators': 300, 'learning_rate': 0.05, 'max_depth': 3, 'subsample': 0.8, 'random_state': random_state}

def get_xy(df: pd.DataFrame, *, feature_columns, target_column) -> tuple[pd.DataFrame, pd.Series]:
    X = df[feature_columns].copy()
    y = df[target_column].copy()
    return (X, y)

def get_x_only(df: pd.DataFrame, *, feature_columns) -> pd.DataFrame:
    missing = sorted(set(feature_columns) - set(df.columns))
    if missing:
        raise ValueError(f'Prediction file is missing required feature columns: {missing}')
    return df[feature_columns].copy()

def save_metrics(metrics_rows: list[dict], output_path: str | Path) -> pd.DataFrame:
    import pandas as pd
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(metrics_rows)
    df.to_csv(output_path, index=False)
    return df

def plot_diagnostics(y_true: Iterable[float], y_pred: Iterable[float], title_prefix: str, output_dir: str | Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.5)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], linestyle='--')
    ax.set_xlabel('Actual brake_torque')
    ax.set_ylabel('Predicted brake_torque')
    ax.set_title(f'{title_prefix}: predicted vs actual')
    fig.tight_layout()
    fig.savefig(output_dir / f'{title_prefix}_predicted_vs_actual.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_pred, residuals, alpha=0.5)
    ax.axhline(0.0, linestyle='--')
    ax.set_xlabel('Predicted brake_torque')
    ax.set_ylabel('Residual (actual - predicted)')
    ax.set_title(f'{title_prefix}: residuals vs predicted')
    fig.tight_layout()
    fig.savefig(output_dir / f'{title_prefix}_residuals_vs_predicted.png', dpi=150)
    plt.close(fig)

def save_model(model: Pipeline, output_path: str | Path) -> None:
    import joblib
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)

def sanitize_filename(name: str) -> str:
    return name.replace('/', '_').replace('\\', '_').replace(' ', '_').replace(':', '_').replace('*', '_').replace('?', '_').replace('"', '_').replace('<', '_').replace('>', '_').replace('|', '_')

def make_linear_pipeline(*, engineered_features, feature_columns, feature_builder_class) -> Pipeline:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline(steps=[('features', feature_builder_class(raw_features=feature_columns, engineered_features=engineered_features)), ('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler()), ('model', LinearRegression())])

def apply_all_bounds(df: pd.DataFrame, bounds: dict[str, dict[str, float | None]]) -> pd.DataFrame:
    import pandas as pd
    mask = pd.Series(True, index=df.index)
    for feature, lims in bounds.items():
        if feature not in df.columns:
            raise ValueError(f"Feature '{feature}' not found in dataframe.")
        min_value = lims.get('min')
        max_value = lims.get('max')
        if min_value is not None:
            mask &= df[feature] >= min_value
        if max_value is not None:
            mask &= df[feature] <= max_value
    return df.loc[mask].copy()

def load_and_prepare_dataset(csv_path: str | Path, target_column: str, bounds: dict[str, dict[str, float | None]] | None, throttle_angle: float | None, *, feature_columns, apply_all_bounds) -> pd.DataFrame:
    import pandas as pd
    df = pd.read_csv(csv_path)
    if throttle_angle is not None and 'THROTTLE_ANGLE' in df.columns:
        df = df.loc[df['THROTTLE_ANGLE'] == throttle_angle].copy()
    needed_columns = feature_columns + [target_column]
    missing = sorted(set(needed_columns) - set(df.columns))
    if missing:
        raise ValueError(f'Input CSV is missing required columns: {missing}')
    df = df.dropna(subset=[target_column]).reset_index(drop=True)
    if bounds is not None:
        df = apply_all_bounds(df, bounds).reset_index(drop=True)
    if len(df) < 10:
        raise ValueError(f'Too few rows remain after filtering/bounds: {len(df)}')
    return df

def evaluate_single_fraction(X_train_full: pd.DataFrame, y_train_full: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, fraction_pct: int, subset_seed: int, *, compute_metrics, make_pipeline) -> dict[str, float | int]:
    if not 5 <= fraction_pct <= 100:
        raise ValueError('fraction_pct must be between 5 and 100.')
    n_full = len(X_train_full)
    n_use = max(2, int(round(n_full * fraction_pct / 100.0)))
    n_use = min(n_use, n_full)
    subset_indices = X_train_full.sample(n=n_use, random_state=subset_seed, replace=False).index
    X_subset = X_train_full.loc[subset_indices].reset_index(drop=True)
    y_subset = y_train_full.loc[subset_indices].reset_index(drop=True)
    pipeline = make_pipeline()
    pipeline.fit(X_subset, y_subset)
    train_pred = pipeline.predict(X_subset)
    val_pred = pipeline.predict(X_val)
    train_metrics = compute_metrics(y_subset, train_pred)
    val_metrics = compute_metrics(y_val, val_pred)
    return {'train_fraction_pct': fraction_pct, 'n_train_used': n_use, 'train_mae': train_metrics['mae'], 'train_rmse': train_metrics['rmse'], 'train_r2': train_metrics['r2'], 'val_mae': val_metrics['mae'], 'val_rmse': val_metrics['rmse'], 'val_r2': val_metrics['r2']}

def predict_from_csv(model_path: str | Path, csv_path: str | Path, output_path: str | Path, *, get_x_only) -> None:
    import joblib
    import pandas as pd
    model_path = Path(model_path)
    csv_path = Path(csv_path)
    output_path = Path(output_path)
    model = joblib.load(model_path)
    df = pd.read_csv(csv_path)
    X = get_x_only(df)
    preds = model.predict(X)
    result_df = df.copy()
    result_df['predicted_brake_torque'] = preds
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    print(f'Saved predictions to: {output_path}')

def repeated_hidden_sizes(width: int, depth: int) -> tuple[int, ...]:
    return tuple([int(width)] * int(depth))

def clamp_width(width: int, *, size_max, size_min, size_step) -> int:
    width = max(size_min, min(size_max, int(width)))
    offset = width - size_min
    snapped = size_min + int(round(offset / size_step)) * size_step
    return max(size_min, min(size_max, snapped))

def architecture_key(depth: int, width: int, *, clamp_width) -> tuple[int, int]:
    return (int(depth), int(clamp_width(width)))

def evaluate_scaled_model(*, model: torch.nn.Module, x_scaled: np.ndarray, y_scaled: np.ndarray, y_mean: float, y_std: float, device: torch.device, batch_size: int, use_amp: bool, compute_metrics, inverse_scale_y, predict_scaled) -> dict[str, float]:
    import torch
    with torch.no_grad():
        preds_scaled = predict_scaled(model, x_scaled, device=device, batch_size=batch_size, use_amp=use_amp)
        y_true = inverse_scale_y(y_scaled, y_mean, y_std).reshape(-1)
        y_pred = inverse_scale_y(preds_scaled, y_mean, y_std).reshape(-1)
        return compute_metrics(y_true, y_pred)

def evaluate_tensor_model(*, model: nn.Module, x: np.ndarray, y: np.ndarray, x_t: torch.Tensor | None, device: torch.device, batch_size: int, use_amp: bool, compute_metrics_full, predict_model) -> dict[str, float]:
    import torch
    with torch.no_grad():
        preds = predict_model(model, x, x_t=x_t, device=device, batch_size=batch_size, use_amp=use_amp)
        return compute_metrics_full(y, preds)

def generate_neighbors(depth: int, width: int, *, large_depth_step, large_width_step, small_depth_step, small_width_step, architecture_key, clamp_width, valid_depth) -> list[tuple[int, int]]:
    neighbors: set[tuple[int, int]] = set()
    for dstep in (-small_depth_step, small_depth_step, -large_depth_step, large_depth_step):
        new_depth = depth + dstep
        if valid_depth(new_depth):
            neighbors.add(architecture_key(new_depth, width))
    for wstep in (-small_width_step, small_width_step, -large_width_step, large_width_step):
        new_width = clamp_width(width + wstep)
        if new_width != width:
            neighbors.add(architecture_key(depth, new_width))
    for dstep in (-small_depth_step, small_depth_step):
        for wstep in (-small_width_step, small_width_step, -large_width_step, large_width_step):
            new_depth = depth + dstep
            new_width = clamp_width(width + wstep)
            if valid_depth(new_depth) and new_width != width:
                neighbors.add(architecture_key(new_depth, new_width))
    neighbors.discard(architecture_key(depth, width))
    return sorted(neighbors)

def worse_move_acceptance_probability(current_val_rmse: float, candidate_val_rmse: float, temperature: float) -> float:
    import math
    if candidate_val_rmse <= current_val_rmse:
        return 1.0
    relative_delta = (candidate_val_rmse - current_val_rmse) / max(abs(current_val_rmse), 1e-12)
    return float(math.exp(-relative_delta / max(temperature, 1e-12)))

def combo_seed(combo_idx: int, *, random_state) -> int:
    return int(random_state + combo_idx * 100000)

def get_output_activation(name: str) -> nn.Module | None:
    from torch import nn
    if name == 'linear':
        return None
    if name == 'relu':
        return nn.ReLU()
    raise ValueError(f'Unknown output activation: {name}')

def try_enable_cuda_speedups(device: torch.device, *, use_tf32) -> None:
    import torch
    if device.type != 'cuda':
        return
    if use_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

def build_data_variants(cached: Any, *, random_state, inverse_scale_y) -> dict[str, dict[str, np.ndarray]]:
    from sklearn.preprocessing import QuantileTransformer
    import numpy as np
    x_train = np.asarray(cached.x_train, dtype=np.float32)
    x_val = np.asarray(cached.x_val, dtype=np.float32)
    x_test = np.asarray(cached.x_test, dtype=np.float32)
    qt = QuantileTransformer(n_quantiles=min(1000, len(x_train)), output_distribution='normal', random_state=random_state, copy=True)
    x_train_gauss = qt.fit_transform(x_train).astype(np.float32)
    x_val_gauss = qt.transform(x_val).astype(np.float32)
    x_test_gauss = qt.transform(x_test).astype(np.float32)
    y_train = inverse_scale_y(cached.y_train, cached.y_mean, cached.y_std).reshape(-1).astype(np.float32)
    y_val = inverse_scale_y(cached.y_val, cached.y_mean, cached.y_std).reshape(-1).astype(np.float32)
    y_test = inverse_scale_y(cached.y_test, cached.y_mean, cached.y_std).reshape(-1).astype(np.float32)
    return {'original': {'x_train': x_train, 'x_val': x_val, 'x_test': x_test, 'y_train': y_train, 'y_val': y_val, 'y_test': y_test}, 'gaussianized': {'x_train': x_train_gauss, 'x_val': x_val_gauss, 'x_test': x_test_gauss, 'y_train': y_train, 'y_val': y_val, 'y_test': y_test}}

def estimate_variant_memory_gb(variant: dict[str, Any]) -> float:
    import torch
    total = 0
    for key in ['x_train_t', 'y_train_t', 'x_val_t', 'y_val_t', 'x_test_t', 'y_test_t']:
        tensor = variant.get(key)
        if isinstance(tensor, torch.Tensor):
            total += tensor.numel() * tensor.element_size()
    return total / 1024 ** 3

def compute_loss(loss_name: str, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    from torch import nn
    import torch
    if loss_name == 'MSE':
        return nn.functional.mse_loss(preds, targets)
    if loss_name == 'MAE':
        return nn.functional.l1_loss(preds, targets)
    if loss_name == 'Huber':
        return nn.functional.huber_loss(preds, targets, delta=1.0)
    if loss_name == 'MLSE':
        preds_pos = torch.clamp(preds, min=0.0)
        targets_pos = torch.clamp(targets, min=0.0)
        return torch.mean((torch.log1p(preds_pos) - torch.log1p(targets_pos)) ** 2)
    raise ValueError(f'Unknown loss: {loss_name}')

def make_optimizer(model: nn.Module, learning_rate: float, weight_decay: float, device: torch.device, *, use_fused_adam) -> torch.optim.Optimizer:
    import torch
    if device.type == 'cuda' and use_fused_adam:
        try:
            return torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay), fused=True)
        except TypeError:
            pass
    return torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))

def _batch_forward_predict(model: nn.Module, x_t: torch.Tensor, *, batch_size: int, autocast_enabled: bool) -> torch.Tensor:
    import torch
    if batch_size >= x_t.shape[0]:
        with torch.amp.autocast(device_type='cuda', enabled=autocast_enabled):
            return model(x_t)
    preds_parts: list[torch.Tensor] = []
    for start in range(0, x_t.shape[0], batch_size):
        xb = x_t[start:start + batch_size]
        with torch.amp.autocast(device_type='cuda', enabled=autocast_enabled):
            preds_parts.append(model(xb))
    return torch.cat(preds_parts, dim=0)

def predict_model(model: nn.Module, x: np.ndarray | None, *, x_t: torch.Tensor | None, device: torch.device, batch_size: int, use_amp: bool) -> np.ndarray:
    import numpy as np
    import torch
    with torch.no_grad():
        model.eval()
        autocast_enabled = bool(use_amp and device.type == 'cuda')
        if x_t is not None:
            preds = _batch_forward_predict(model, x_t, batch_size=batch_size, autocast_enabled=autocast_enabled)
            return preds.detach().cpu().numpy().reshape(-1)
        outputs: list[np.ndarray] = []
        assert x is not None
        for start in range(0, len(x), batch_size):
            xb = torch.as_tensor(x[start:start + batch_size], dtype=torch.float32, device=device)
            with torch.amp.autocast(device_type='cuda', enabled=autocast_enabled):
                preds = model(xb)
            outputs.append(preds.detach().cpu().numpy().reshape(-1))
        return np.concatenate(outputs, axis=0)

def compute_metrics_full(y_true: np.ndarray, y_pred: np.ndarray, *, compute_metrics) -> dict[str, float]:
    import numpy as np
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    base = compute_metrics(y_true, y_pred)
    mse = float(np.mean((y_true - y_pred) ** 2))
    return {'mse': mse, 'rmse': float(base['rmse']), 'mae': float(base['mae']), 'r2': float(base['r2'])}

def random_forest_defaults(random_state: int, n_jobs: int) -> Dict[str, Any]:
    return {'n_estimators': 300, 'criterion': 'squared_error', 'max_features': 'sqrt', 'random_state': random_state, 'n_jobs': n_jobs, 'bootstrap': True}

def evaluate_numpy_model(*, model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device, batch_size: int, use_amp: bool, compute_metrics_full, predict_model) -> dict[str, float]:
    import torch
    with torch.no_grad():
        preds = predict_model(model, x, device=device, batch_size=batch_size, use_amp=use_amp)
        return compute_metrics_full(y, preds)

def plot_1d_sweep(df: pd.DataFrame, sweep_name: str, metric_to_plot: str, out_path: str, *, model_title) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    x_labels = df[sweep_name].astype(str).tolist()
    x = np.arange(len(x_labels))
    train_col = f'train_{metric_to_plot}'
    val_col = f'val_{metric_to_plot}'
    test_col = f'test_{metric_to_plot}'
    plt.figure(figsize=(11, 6))
    plt.plot(x, df[train_col].values, marker='o', label='train')
    plt.plot(x, df[val_col].values, marker='o', label='validation')
    plt.plot(x, df[test_col].values, marker='o', label='test')
    best_idx = df[val_col].idxmax() if metric_to_plot == 'r2' else df[val_col].idxmin()
    best_x = int(df.loc[best_idx, '_plot_x'])
    best_y = float(df.loc[best_idx, val_col])
    best_label = str(df.loc[best_idx, sweep_name])
    plt.scatter([best_x], [best_y], s=120, marker='*', label=f'best val: {best_label}')
    plt.xticks(x, x_labels, rotation=45, ha='right')
    plt.xlabel(sweep_name)
    plt.ylabel(metric_to_plot.upper())
    plt.title(f'{model_title}: {metric_to_plot.upper()} vs {sweep_name}')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()

def run_1d_sweep(split: SplitData, sweep_name: str, values: Sequence[Any], base_params: Dict[str, Any], output_dir: str, metric_to_plot: str, *, fit_and_score, model_name, plot_1d_sweep) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    import os
    import pandas as pd
    records: List[Dict[str, Any]] = []
    for i, value in enumerate(values):
        params = dict(base_params)
        params[sweep_name] = value
        scores = fit_and_score(params, split)
        row = {sweep_name: value, '_plot_x': i, **params, **scores}
        records.append(row)
        print(f"[{model_name}] {sweep_name}={value} -> val_rmse={scores['val_rmse']:.4f}, val_mae={scores['val_mae']:.4f}, val_r2={scores['val_r2']:.4f}")
    df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, f'{model_name}__{sweep_name}.csv')
    plot_path = os.path.join(output_dir, f'{model_name}__{sweep_name}__{metric_to_plot}.png')
    df.to_csv(csv_path, index=False)
    plot_1d_sweep(df, sweep_name, metric_to_plot, plot_path)
    sort_col = f'val_{metric_to_plot}'
    best_idx = df[sort_col].idxmax() if metric_to_plot == 'r2' else df[sort_col].idxmin()
    best_row = df.loc[best_idx].to_dict()
    best_row['csv_path'] = csv_path
    best_row['plot_path'] = plot_path
    return (df, best_row)

def run_2d_sweep(split: SplitData, row_param: str, row_values: Sequence[Any], col_param: str, col_values: Sequence[Any], base_params: Dict[str, Any], output_dir: str, metric_to_plot: str, *, fit_and_score, model_name, model_title, plot_heatmap) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    import os
    import pandas as pd
    records: List[Dict[str, Any]] = []
    for r_val in row_values:
        for c_val in col_values:
            params = dict(base_params)
            params[row_param] = r_val
            params[col_param] = c_val
            scores = fit_and_score(params, split)
            row = {row_param: r_val, col_param: c_val, **params, **scores}
            records.append(row)
            print(f"[{model_name}] {row_param}={r_val}, {col_param}={c_val} -> val_rmse={scores['val_rmse']:.4f}, val_mae={scores['val_mae']:.4f}, val_r2={scores['val_r2']:.4f}")
    df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, f'{model_name}__{row_param}_vs_{col_param}.csv')
    plot_path = os.path.join(output_dir, f'{model_name}__{row_param}_vs_{col_param}__{metric_to_plot}.png')
    df.to_csv(csv_path, index=False)
    plot_heatmap(df, row_param=row_param, col_param=col_param, value_col=f'val_{metric_to_plot}', title=f'{model_title}: validation {metric_to_plot.upper()} for {row_param} vs {col_param}', out_path=plot_path)
    sort_col = f'val_{metric_to_plot}'
    best_idx = df[sort_col].idxmax() if metric_to_plot == 'r2' else df[sort_col].idxmin()
    best_row = df.loc[best_idx].to_dict()
    best_row['csv_path'] = csv_path
    best_row['plot_path'] = plot_path
    return (df, best_row)


def decision_tree_defaults(random_state: int) -> Dict[str, Any]:
    return {'criterion': 'squared_error', 'random_state': random_state}


def add_derivative_columns(results_df: pd.DataFrame, *, x_column='n_train_used') -> pd.DataFrame:
    import numpy as np
    import pandas as pd
    out = results_df.sort_values(x_column).reset_index(drop=True).copy()
    x = out[x_column].to_numpy(dtype=float)
    if len(out) < 2:
        for metric in ('mae', 'rmse', 'r2'):
            out[f'd_train_{metric}_dn'] = np.nan
            out[f'd_val_{metric}_dn'] = np.nan
        return out
    for metric in ('mae', 'rmse', 'r2'):
        train_y = out[f'train_{metric}'].to_numpy(dtype=float)
        val_y = out[f'val_{metric}'].to_numpy(dtype=float)
        out[f'd_train_{metric}_dn'] = np.gradient(train_y, x)
        out[f'd_val_{metric}_dn'] = np.gradient(val_y, x)
    return out

def plot_training_size_metric(results_df: pd.DataFrame, metric_name: str, output_path: Path, title_prefix: str, *, x_column='n_train_used', x_label='Number of entries in training subset', x_description='training subset size') -> None:
    import pandas as pd
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(results_df[x_column], results_df[f'train_{metric_name}'], marker='o', markersize=3, label='train')
    ax.plot(results_df[x_column], results_df[f'val_{metric_name}'], marker='o', markersize=3, label='val')
    ax.set_xlabel(x_label)
    ax.set_ylabel(metric_name.upper())
    ax.set_title(f'{title_prefix}: {metric_name.upper()} vs {x_description}')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

def plot_training_size_derivative(results_df: pd.DataFrame, metric_name: str, output_path: Path, title_prefix: str, *, x_column='n_train_used', x_label='Number of entries in training subset', x_description='training subset size') -> None:
    import pandas as pd
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(results_df[x_column], results_df[f'd_train_{metric_name}_dn'], marker='o', markersize=3, label='train derivative')
    ax.plot(results_df[x_column], results_df[f'd_val_{metric_name}_dn'], marker='o', markersize=3, label='val derivative')
    ax.axhline(0.0, linestyle='--')
    ax.set_xlabel(x_label)
    ax.set_ylabel(f'd({metric_name.upper()})/dN')
    ax.set_title(f'{title_prefix}: derivative of {metric_name.upper()} vs {x_description}')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

def save_coefficients(model: Pipeline, output_path: str | Path) -> pd.DataFrame:
    import numpy as np
    import pandas as pd
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    estimator = model.named_steps['model']
    feature_names = model.named_steps['features'].get_feature_names_out()
    coefs = np.asarray(estimator.coef_).ravel()
    coef_df = pd.DataFrame({'feature': feature_names, 'coefficient': coefs, 'abs_coefficient': np.abs(coefs)}).sort_values('abs_coefficient', ascending=False)
    intercept = float(np.asarray(estimator.intercept_).ravel()[0]) if np.ndim(estimator.intercept_) else float(estimator.intercept_)
    coef_df.to_csv(output_path, index=False)
    intercept_path = output_path.with_name(output_path.stem + '_intercept.txt')
    intercept_path.write_text(f'intercept={intercept}\n', encoding='utf-8')
    return coef_df

def plot_metric_for_dataset(long_df: pd.DataFrame, dataset_name: str, metric_name: str, output_path: Path) -> None:
    import pandas as pd
    import matplotlib.pyplot as plt
    subset = long_df.loc[long_df['dataset'] == dataset_name].copy()
    ascending = metric_name != 'r2'
    subset = subset.sort_values(metric_name, ascending=ascending)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(subset['model_name'], subset[metric_name])
    ax.set_xlabel('Model')
    ax.set_ylabel(metric_name.upper())
    ax.set_title(f'{dataset_name.title()} {metric_name.upper()} Comparison')
    plt.xticks(rotation=20, ha='right')
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
