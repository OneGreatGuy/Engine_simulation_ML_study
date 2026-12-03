"""Shared data preparation, model construction, scoring, and plots for GAMs."""

import re
from pathlib import Path

from models import model_utils


def normalize_name(name):
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def resolve_feature_index(ref, feature_names, *, normalize_names=False):
    if isinstance(ref, int):
        if ref < 0 or ref >= len(feature_names):
            wording = "out of bounds" if normalize_names else "is out of bounds"
            raise IndexError(f"Feature index {ref} {wording} for {len(feature_names)} features")
        return ref

    if normalize_names:
        target = normalize_name(ref)
        for index, name in enumerate(feature_names):
            if normalize_name(name) == target:
                return index
        raise KeyError(f"Feature '{ref}' not found in active feature list")

    if isinstance(ref, str):
        try:
            return list(feature_names).index(ref)
        except ValueError as exc:
            raise KeyError(
                f"Feature name '{ref}' not found in feature list: {list(feature_names)}"
            ) from exc
    raise TypeError(f"Unsupported feature reference type: {type(ref)}")


def build_terms(
    feature_names, n_splines, lam, spline_basis, spline_order, interaction_terms,
    last_feature_linear=False, *, normalize_names=False,
):
    from pygam import l, s, te

    if normalize_names and len(feature_names) == 0:
        raise ValueError("No feature columns provided")

    terms = []
    spline_options = dict(
        n_splines=n_splines, spline_order=spline_order, lam=lam, basis=spline_basis
    )
    for index in range(len(feature_names)):
        if last_feature_linear and index == len(feature_names) - 1:
            terms.append(l(index, lam=lam))
        else:
            terms.append(s(index, **spline_options))

    for left_ref, right_ref in interaction_terms:
        left = resolve_feature_index(left_ref, feature_names, normalize_names=normalize_names)
        right = resolve_feature_index(right_ref, feature_names, normalize_names=normalize_names)
        if left == right:
            pair = f"({left_ref}, {right_ref})" if normalize_names else str((left_ref, right_ref))
            raise ValueError(f"Interaction term {pair} uses the same feature twice")
        terms.append(te(s(left, **spline_options), s(right, **spline_options)))

    combined = terms[0]
    for term in terms[1:]:
        combined = combined + term
    return combined


def build_gam(
    feature_names, n_splines, lam, spline_basis, spline_order, interaction_terms,
    *, last_feature_linear=False, normalize_names=False, distribution="normal",
    link="identity", fit_intercept=True, max_iter=200, tol=1e-4, verbose=False,
):
    from pygam import GAM

    terms = build_terms(
        feature_names, n_splines, lam, spline_basis, spline_order, interaction_terms,
        last_feature_linear, normalize_names=normalize_names,
    )
    return GAM(
        terms=terms, distribution=distribution, link=link, fit_intercept=fit_intercept,
        max_iter=max_iter, tol=tol, verbose=verbose,
    )


def build_study_gam(
    feature_names, n_splines, lam, interaction_terms, last_feature_linear,
    *, spline_basis, spline_order, **model_options,
):
    """Keep the feature-study interface and its normalized feature lookup."""
    return build_gam(
        feature_names, n_splines, lam, spline_basis, spline_order, interaction_terms,
        last_feature_linear=last_feature_linear, normalize_names=True, **model_options,
    )


def prepare_xy(df, feature_columns, target_column, *, drop_missing_rows=True):
    import pandas as pd

    features = list(feature_columns)
    numeric = df.loc[:, features + [target_column]].apply(pd.to_numeric, errors="coerce")
    if drop_missing_rows:
        numeric = numeric.dropna().reset_index(drop=True)
    if numeric.empty:
        raise ValueError("No rows remain after numeric conversion / dropping missing values")
    feature_values = numeric[features].to_numpy(dtype=float)
    target_values = numeric[target_column].to_numpy(dtype=float)
    return feature_values, target_values, numeric


def fit_and_score(model, X_train, y_train, X_val, y_val, *, metric_function):
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    return metric_function(y_train, train_pred), metric_function(y_val, val_pred)


def _metric_values(metrics):
    if metrics is None:
        return dict.fromkeys(("mae", "rmse", "r2"), float("nan"))
    return metrics if isinstance(metrics, dict) else vars(metrics)


def sweep_row(n_splines, lam, train_metrics=None, val_metrics=None, *, error_message=None):
    row = {"n_splines": n_splines, "lam": lam}
    for split, metrics in (("train", train_metrics), ("val", val_metrics)):
        values = _metric_values(metrics)
        for name in ("mae", "rmse", "r2"):
            row[f"{split}_{name}"] = values[name]
    row["status"] = "ok" if error_message is None else "error"
    row["error_message"] = "" if error_message is None else error_message
    return row


def compare_metrics(base_train, base_val, candidate_train, candidate_val):
    baseline = {"train": _metric_values(base_train), "val": _metric_values(base_val)}
    candidate = {"train": _metric_values(candidate_train), "val": _metric_values(candidate_val)}
    result = {}
    for prefix, values in (
        ("baseline_subset_train", baseline["train"]),
        ("baseline_subset_val", baseline["val"]),
        ("candidate_train", candidate["train"]),
        ("candidate_val", candidate["val"]),
    ):
        for name in ("mae", "rmse", "r2"):
            result[f"{prefix}_{name}"] = float(values[name])
    for split in ("train", "val"):
        for name in ("mae", "rmse", "r2"):
            result[f"delta_{split}_{name}"] = float(candidate[split][name] - baseline[split][name])
    for split in ("train", "val"):
        for name in ("mae", "rmse"):
            original = baseline[split][name]
            delta = result[f"delta_{split}_{name}"]
            percent_change = float(100.0 * delta / original) if original != 0 else float("nan")
            result[f"pct_delta_{split}_{name}"] = percent_change
    result["improves_val_mae"] = bool(result["delta_val_mae"] < 0)
    result["improves_val_rmse"] = bool(result["delta_val_rmse"] < 0)
    result["improves_both_val_mae_rmse"] = result["improves_val_mae"] and result["improves_val_rmse"]
    result.update(status="ok", error_message="")
    return result


def make_metric_grid(results_df, metric_column, n_splines_values, lam_values):
    import numpy as np

    if len(lam_values) == 0 or len(n_splines_values) == 0:
        return np.full((len(lam_values), len(n_splines_values)), np.nan, dtype=float)
    grid_columns = ["lam", "n_splines"]
    valid_rows = results_df.dropna(subset=grid_columns)
    unique_rows = valid_rows.drop_duplicates(grid_columns)
    grid = unique_rows.pivot(index="lam", columns="n_splines", values=metric_column)
    ordered_grid = grid.reindex(index=lam_values, columns=n_splines_values)
    return ordered_grid.to_numpy(dtype=float)


def save_metric_heatmap(
    results_df,
    metric_column,
    metric_title,
    n_splines_values,
    lam_values,
    output_path,
):
    import numpy as np
    import matplotlib.pyplot as plt

    grid = make_metric_grid(results_df, metric_column, n_splines_values, lam_values)

    fig, ax = plt.subplots(figsize=(10, 7))
    image = ax.imshow(grid, aspect="auto", origin="lower")

    ax.set_title(metric_title)
    ax.set_xlabel("n_splines")
    ax.set_ylabel("lambda")
    ax.set_xticks(range(len(n_splines_values)))
    ax.set_xticklabels([str(x) for x in n_splines_values], rotation=45, ha="right")
    ax.set_yticks(range(len(lam_values)))
    ax.set_yticklabels([model_utils.format_float(v) for v in lam_values])

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label(metric_title)

    # annotate cells
    for row_idx in range(grid.shape[0]):
        for col_idx in range(grid.shape[1]):
            value = grid[row_idx, col_idx]
            label = "NaN" if np.isnan(value) else model_utils.format_float(value)
            ax.text(col_idx, row_idx, label, ha="center", va="center", fontsize=8)

    fig.tight_layout()
    output_path = Path(output_path)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap: {output_path}")
