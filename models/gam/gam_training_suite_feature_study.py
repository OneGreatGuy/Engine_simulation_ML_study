#!/usr/bin/env python3
"""
GAM engineered-feature study suite for tabular numeric regression.
- loads a CSV of labeled numeric data
- chooses a baseline feature set
- optionally runs a baseline n_splines / lambda sweep to select hyperparameters
- evaluates a baseline GAM
- tests candidate engineered features one at a time by adding each feature to the baseline set
- writes CSV files showing:
    * baseline sweep results
    * one-at-a-time candidate feature study results
    * ranked candidate improvements based on validation RMSE / MAE deltas
- saves bar charts ranking candidate effects on validation RMSE and validation MAE

Typical usage:
    1) edit the globals in the CONFIG section
    2) run: python gam_training_suite_feature_study.py
"""

from __future__ import annotations
import sys
import itertools
from pathlib import Path
from functools import partial
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
from models.gam import gam_utils
import json
import math
from dataclasses import asdict, dataclass
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CSV_PATH = "../../data/processed/merged_out.csv"
TARGET_COLUMN = "target"
BASE_FEATURE_COLUMNS = None

OUTPUT_DIR = "outputs/gam_engineered_feature_study_outputs"
DROP_MISSING_ROWS = True

VALIDATION_FRACTION = 0.20
RANDOM_STATE = 42
SHUFFLE_DATA = True

AUTO_SELECT_HYPERPARAMS = True

N_SPLINES_MIN = 10
N_SPLINES_MAX = 22
N_SPLINES_STEP = 2

LAMBDA_MIN = 0.01
LAMBDA_MAX = 1000.0
LAMBDA_STEP = None

LAMBDA_VALUES = [0.01, 0.1, 0.6, 1.0, 10.0, 100.0, 1000.0]

FIXED_N_SPLINES = 16
FIXED_LAM = 0.6

# GAM options
DISTRIBUTION_FAMILY = "normal"
LINK_FUNCTION = "identity"
SPLINE_BASIS = "ps"
SPLINE_ORDER = 3
MAX_ITER = 200
TOL = 1e-4
VERBOSE = False
FIT_INTERCEPT = True

BASE_INTERACTION_TERMS = []

CANDIDATE_ENGINEERED_FEATURES = [
    "intake_valve_lift_sq",
    "intake_valve_lift_cu",
    "intake_lift_x_duration",
    "exhuast_lift_x_duration",
    "intake_to_exhuast_lift_ratio",
    "intake_valve_lift_over_runner_diameter",
    "exhuast_valve_lift_over_exhuast_diameter",
    "runner_to_exhuast_diameter_ratio",
    "runner_area_to_exhuast_area_ratio",
    "runner_to_exhuast_length_ratio",
    "intake_event_strength_over_plenum_diameter",
    "exhuast_event_strength_over_exhuast_length",
    "runner_converging_frac",
    "intake_path_length_over_runner_diameter",
    "exhuast_path_length_over_exhuast_diameter",
    "speed_over_runner_length",
    "speed_x_intake_lift_x_duration",
    "speed_x_exhuast_lift_x_duration",
    "cr_x_intake_lift_x_duration",
    "afr_x_intake_lift_x_duration",
]

FEATURE_NAME_ALIASES = {
    "speed_x_exhuast_event_strength/diameter": "speed_x_exhuast_event_strength_over_exhuast_diameter",
    "(Speed_x_intake_valve_du)^2": "speed_x_intake_valve_dur_sq_term",
    "(Speed_x_intake_valve_du)^3": "speed_x_intake_valve_dur_cu_term",
    "Runner_diameter^2": "runner_diameter_sq",
    "Runner_diameter^3": "runner_diameter_cu",
    "Plenum_to_runner_ratio^2": "plenum_to_runner_ratio_sq",
    "Plenum_to_runner_ratio^3": "plenum_to_runner_ratio_cu",
    "Exhuast_valve_lift^2": "exhuast_valve_lift_sq",
    "Exhuast_valve_lift^3": "exhuast_valve_lift_cu",
    "exhuast_slenderness^2": "exhuast_slenderness_sq",
    "exhuast_slenderness^3": "exhuast_slenderness_cu",
    "Exhuast_event_strength^2": "exhuast_event_strength_sq",
    "Exhuast_event_strength^3": "exhuast_event_strength_cu",
    "exhuast_valve_lift^2_x_exhuast_valve_dur": "exhuast_valve_lift_sq_x_exhuast_valve_dur",
    "speed_x_exhuast_valve_lift^2": "speed_x_exhuast_valve_lift_sq",
    "exhuast_runner_length_plus_diverging_length": "exhuast_length_plus_diverging_length",
    "runner_length_x_runner_diameter^2_x_pi": "runner_length_x_runner_diameter_sq_x_pi",
    "exhuast_runner_length_x_exhuast_diameter^2_x_pi": "exhuast_length_x_exhuast_diameter_sq_x_pi",
    "sin(cam_phase_split)": "sin_cam_phase_split",
}

CANDIDATE_AS_SPLINE = True

@dataclass
class BaselineParams:
    n_splines: int
    lam: float


@dataclass
class MetricBundle:
    mae: float
    rmse: float
    r2: float


def canonical_feature_name(name):
    norm_name = gam_utils.normalize_name(name)

    alias_norm_map = {gam_utils.normalize_name(alias): target for alias, target in FEATURE_NAME_ALIASES.items()}

    if norm_name in alias_norm_map:
        return alias_norm_map[norm_name]

    for candidate in CANDIDATE_ENGINEERED_FEATURES:
        if gam_utils.normalize_name(candidate) == norm_name:
            return candidate
    return name


def get_lambda_values():
    if LAMBDA_STEP is None:
        if not LAMBDA_VALUES:
            raise ValueError("Provide LAMBDA_VALUES when LAMBDA_STEP is None")
        return [float(x) for x in LAMBDA_VALUES]
    return model_utils.inclusive_float_range(LAMBDA_MIN, LAMBDA_MAX, LAMBDA_STEP)


def safe_divide(numerator, denominator, eps=1e-12):
    denom = denominator.astype(float)
    num = numerator.astype(float)
    result = pd.Series(np.nan, index=num.index, dtype=float)
    valid = denom.abs() > eps
    result.loc[valid] = num.loc[valid] / denom.loc[valid]
    return result


compute_regression_metrics = partial(
    model_utils.regression_metrics,
    metric_names=('mae', 'rmse', 'r2'),
    result_factory=MetricBundle,
)


def build_column_lookup(df):
    return {gam_utils.normalize_name(column): column for column in df.columns}


def resolve_existing_column_name(df, ref_name):
    lookup = build_column_lookup(df)
    canonical = canonical_feature_name(ref_name)
    for candidate in [ref_name, canonical]:
        norm = gam_utils.normalize_name(candidate)
        if norm in lookup:
            return lookup[norm]
    raise KeyError(f"Could not resolve column '{ref_name}' in dataframe columns")


def series_by_name(df, ref_name):
    return df[resolve_existing_column_name(df, ref_name)].astype(float)


def existing_column_for_candidate(df, candidate_name):
    lookup = build_column_lookup(df)
    canonical = canonical_feature_name(candidate_name)
    possibilities = [candidate_name, canonical]
    possibilities.extend(
        raw_name for raw_name, target in FEATURE_NAME_ALIASES.items()
        if canonical_feature_name(raw_name) == canonical or target == canonical
    )
    for name in possibilities:
        normalized = gam_utils.normalize_name(name)
        if normalized in lookup:
            return lookup[normalized]
    return None


def base_dataframe_numeric(csv_path, target_column):
    df = pd.read_csv(csv_path)

    if target_column not in df.columns:
        raise KeyError(f"TARGET_COLUMN '{target_column}' not found in CSV columns")

    numeric_df = df.apply(pd.to_numeric, errors="coerce")
    if DROP_MISSING_ROWS:
        numeric_df = numeric_df.dropna(axis=0, subset=[target_column]).reset_index(drop=True)

    if numeric_df.empty:
        raise ValueError("No rows remain after numeric conversion / dropping missing target values")
    return numeric_df


def compute_engineered_feature(df, feature_name):
    existing = existing_column_for_candidate(df, feature_name)
    if existing is not None:
        return df[existing].astype(float)

    canonical_name = canonical_feature_name(feature_name)

    afr = lambda: series_by_name(df, "AFR")
    speed = lambda: series_by_name(df, "SPEED")
    cr = lambda: series_by_name(df, "CR")
    runner_diameter = lambda: series_by_name(df, "runner_diameter")
    runner_length = lambda: series_by_name(df, "Runner_length")
    runner_converging_length = lambda: series_by_name(df, "runner_converging_length")
    plenum_diameter = lambda: series_by_name(df, "Plenum_diameter")
    intake_valve_dur = lambda: series_by_name(df, "intake_valve_dur")
    intake_valve_lift = lambda: series_by_name(df, "intake_valve_lift")
    exhuast_valve_dur = lambda: series_by_name(df, "exhuast_valve_dur")
    exhuast_valve_lift = lambda: series_by_name(df, "exhuast_valve_lift")
    exhuast_diameter = lambda: series_by_name(df, "exhuast_diameter")
    exhuast_length = lambda: series_by_name(df, "exhuast_length")
    converging_restrictor_length = lambda: series_by_name(df, "converging_restrictor_length")
    restrictor_diverging_length = lambda: series_by_name(df, "restrictor_diverging_length")
    exhuast_expansion_length = lambda: series_by_name(df, "Exhuast_expansion_length")

    def intake_event_strength():
        return intake_valve_lift() * intake_valve_dur()

    def exhuast_event_strength():
        return exhuast_valve_lift() * exhuast_valve_dur()

    def intake_path_length():
        return (
            converging_restrictor_length()
            + restrictor_diverging_length()
            + runner_length()
            + runner_converging_length()
        )

    def exhuast_path_length():
        return exhuast_length() + exhuast_expansion_length()

    def runner_area():
        return math.pi * (runner_diameter() / 2.0) ** 2

    def exhuast_area():
        return math.pi * (exhuast_diameter() / 2.0) ** 2

    feature_map = {
        "intake_valve_lift_sq": lambda: intake_valve_lift() ** 2,
        "intake_valve_lift_cu": lambda: intake_valve_lift() ** 3,
        "intake_lift_x_duration": intake_event_strength,
        "exhuast_lift_x_duration": exhuast_event_strength,
        "intake_to_exhuast_lift_ratio": lambda: safe_divide(intake_valve_lift(), exhuast_valve_lift()),
        "intake_valve_lift_over_runner_diameter": lambda: safe_divide(intake_valve_lift(), runner_diameter()),
        "exhuast_valve_lift_over_exhuast_diameter": lambda: safe_divide(exhuast_valve_lift(), exhuast_diameter()),
        "runner_to_exhuast_diameter_ratio": lambda: safe_divide(runner_diameter(), exhuast_diameter()),
        "runner_area_to_exhuast_area_ratio": lambda: safe_divide(runner_area(), exhuast_area()),
        "runner_to_exhuast_length_ratio": lambda: safe_divide(runner_length(), exhuast_length()),
        "intake_event_strength_over_plenum_diameter": lambda: safe_divide(intake_event_strength(), plenum_diameter()),
        "exhuast_event_strength_over_exhuast_length": lambda: safe_divide(exhuast_event_strength(), exhuast_length()),
        "runner_converging_frac": lambda: safe_divide(
            runner_converging_length(),
            runner_length() + runner_converging_length(),
        ),
        "intake_path_length_over_runner_diameter": lambda: safe_divide(intake_path_length(), runner_diameter()),
        "exhuast_path_length_over_exhuast_diameter": lambda: safe_divide(exhuast_path_length(), exhuast_diameter()),
        "speed_over_runner_length": lambda: safe_divide(speed(), runner_length()),
        "speed_x_intake_lift_x_duration": lambda: speed() * intake_valve_lift() * intake_valve_dur(),
        "speed_x_exhuast_lift_x_duration": lambda: speed() * exhuast_valve_lift() * exhuast_valve_dur(),
        "cr_x_intake_lift_x_duration": lambda: cr() * intake_valve_lift() * intake_valve_dur(),
        "afr_x_intake_lift_x_duration": lambda: afr() * intake_valve_lift() * intake_valve_dur(),
    }

    if canonical_name not in feature_map:
        raise KeyError(
            f"No engineered feature formula implemented for '{feature_name}' "
            f"(canonicalized to '{canonical_name}')"
        )

    result = feature_map[canonical_name]().astype(float)
    result.name = canonical_name
    return result


def choose_base_feature_columns(df, target_column):
    if BASE_FEATURE_COLUMNS is not None:
        column_lookup = build_column_lookup(df)
        missing = [
            column for column in BASE_FEATURE_COLUMNS
            if gam_utils.normalize_name(column) not in column_lookup
        ]
        if missing:
            raise KeyError(
                "BASE_FEATURE_COLUMNS contains columns not found in CSV: "
                f"{missing}"
            )
        return [resolve_existing_column_name(df, c) for c in BASE_FEATURE_COLUMNS]

    excluded_norms = {gam_utils.normalize_name(target_column)}
    for feature_name in CANDIDATE_ENGINEERED_FEATURES:
        excluded_norms.add(gam_utils.normalize_name(feature_name))
        excluded_norms.add(gam_utils.normalize_name(canonical_feature_name(feature_name)))
    for alias_name in FEATURE_NAME_ALIASES:
        excluded_norms.add(gam_utils.normalize_name(alias_name))

    base_cols = []
    for col in df.columns:
        if gam_utils.normalize_name(col) not in excluded_norms:
            base_cols.append(col)

    return base_cols


build_gam = partial(
    gam_utils.build_study_gam,
    spline_basis=SPLINE_BASIS, spline_order=SPLINE_ORDER,
    distribution=DISTRIBUTION_FAMILY, link=LINK_FUNCTION,
    fit_intercept=FIT_INTERCEPT, max_iter=MAX_ITER, tol=TOL, verbose=VERBOSE,
)


def fit_and_score(
    X_train,
    y_train,
    X_val,
    y_val,
    feature_names,
    n_splines,
    lam,
    interaction_terms,
    last_feature_linear=False,
):
    model = build_gam(
        feature_names=feature_names, n_splines=n_splines, lam=lam,
        interaction_terms=interaction_terms, last_feature_linear=last_feature_linear,
    )
    return gam_utils.fit_and_score(
        model, X_train, y_train, X_val, y_val,
        metric_function=compute_regression_metrics,
    )


prepare_xy = partial(gam_utils.prepare_xy, drop_missing_rows=DROP_MISSING_ROWS)


def split_xy(X, y):
    return train_test_split(
        X,
        y,
        test_size=VALIDATION_FRACTION,
        random_state=RANDOM_STATE,
        shuffle=SHUFFLE_DATA,
    )


def run_baseline_sweep(X, y, feature_names, output_dir):
    X_train, X_val, y_train, y_val = split_xy(X, y)
    n_splines_values = model_utils.inclusive_int_range(N_SPLINES_MIN, N_SPLINES_MAX, N_SPLINES_STEP)
    lam_values = get_lambda_values()

    rows = []

    total_jobs = len(n_splines_values) * len(lam_values)

    grid = itertools.product(lam_values, n_splines_values)
    for job_index, (lam, n_splines) in enumerate(grid, start=1):
        print(
            f"[baseline sweep {job_index:>4}/{total_jobs}] "
            f"n_splines={n_splines}, lam={model_utils.format_float(lam)}"
        )
        try:
            train_metrics, val_metrics = fit_and_score(
                X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                feature_names=feature_names, n_splines=n_splines, lam=lam,
                interaction_terms=BASE_INTERACTION_TERMS, last_feature_linear=False,
            )
            rows.append(gam_utils.sweep_row(n_splines, lam, train_metrics, val_metrics))
        except Exception as exc:
            rows.append(gam_utils.sweep_row(n_splines, lam, error_message=str(exc)))
            print(f"    failed: {exc}")

    sweep_df = pd.DataFrame(rows)
    sweep_df.to_csv(output_dir / "baseline_sweep_results.csv", index=False)

    ok_df = sweep_df[sweep_df["status"] == "ok"].copy()
    if ok_df.empty:
        raise RuntimeError("No successful baseline sweep runs completed")

    ok_df = ok_df.sort_values(
        by=["val_rmse", "val_mae", "val_r2", "train_rmse"],
        ascending=[True, True, False, True],
    )
    best = ok_df.iloc[0]
    params = BaselineParams(
        n_splines=int(best["n_splines"]),
        lam=float(best["lam"]),
    )
    return params, sweep_df


def study_one_candidate(
    raw_df,
    base_feature_columns,
    target_column,
    candidate_feature_name,
    params,
):
    canonical = canonical_feature_name(candidate_feature_name)

    candidate_series = compute_engineered_feature(raw_df, canonical)
    study_df = raw_df.copy()
    candidate_col_name = canonical
    study_df[candidate_col_name] = pd.to_numeric(candidate_series, errors="coerce")

    # for fairness, compare candidate-vs-baseline on the exact same subset of rows
    subset_cols = list(base_feature_columns) + [candidate_col_name, target_column]
    subset_df = study_df.loc[:, subset_cols].apply(pd.to_numeric, errors="coerce")
    if DROP_MISSING_ROWS:
        subset_df = subset_df.dropna(axis=0).reset_index(drop=True)

    if subset_df.empty:
        raise ValueError("No valid rows remain after adding candidate feature")

    X_base = subset_df[list(base_feature_columns)].to_numpy(dtype=float)
    X_candidate = subset_df[list(base_feature_columns) + [candidate_col_name]].to_numpy(dtype=float)
    y = subset_df[target_column].to_numpy(dtype=float)

    Xb_train, Xb_val, y_train, y_val = split_xy(X_base, y)
    Xc_train, Xc_val, _, _ = split_xy(X_candidate, y)

    base_train_metrics, base_val_metrics = fit_and_score(
        X_train=Xb_train,
        y_train=y_train,
        X_val=Xb_val,
        y_val=y_val,
        feature_names=list(base_feature_columns),
        n_splines=params.n_splines,
        lam=params.lam,
        interaction_terms=BASE_INTERACTION_TERMS,
        last_feature_linear=False,
    )

    candidate_feature_names = list(base_feature_columns) + [candidate_col_name]
    candidate_train_metrics, candidate_val_metrics = fit_and_score(
        X_train=Xc_train,
        y_train=y_train,
        X_val=Xc_val,
        y_val=y_val,
        feature_names=candidate_feature_names,
        n_splines=params.n_splines,
        lam=params.lam,
        interaction_terms=BASE_INTERACTION_TERMS,
        last_feature_linear=not CANDIDATE_AS_SPLINE,
    )

    return {
        "feature_name_requested": candidate_feature_name,
        "feature_name_canonical": canonical,
        "rows_used": int(len(subset_df)),
        "num_base_features": int(len(base_feature_columns)),
        "num_features_with_candidate": int(len(candidate_feature_names)),
        "n_splines": int(params.n_splines),
        "lam": float(params.lam),
        **gam_utils.compare_metrics(
            base_train_metrics, base_val_metrics,
            candidate_train_metrics, candidate_val_metrics,
        ),
    }


def run_engineered_feature_study(raw_df, base_feature_columns, target_column, params, output_dir):
    rows = []

    for i, candidate in enumerate(CANDIDATE_ENGINEERED_FEATURES, start=1):
        print(f"[feature study {i:>3}/{len(CANDIDATE_ENGINEERED_FEATURES)}] {candidate}")
        try:
            rows.append(
                study_one_candidate(
                    raw_df=raw_df,
                    base_feature_columns=base_feature_columns,
                    target_column=target_column,
                    candidate_feature_name=candidate,
                    params=params,
                )
            )
        except Exception as exc:  # pylint: disable=broad-except
            # use the same metric columns and order as successful rows
            missing_metrics = gam_utils.compare_metrics(None, None, None, None)
            rows.append(
                {
                    "feature_name_requested": candidate,
                    "feature_name_canonical": canonical_feature_name(candidate),
                    "rows_used": np.nan,
                    "num_base_features": int(len(base_feature_columns)),
                    "num_features_with_candidate": np.nan,
                    "n_splines": int(params.n_splines),
                    "lam": float(params.lam),
                    **missing_metrics,
                    "status": "error",
                    "error_message": str(exc),
                }
            )
            print(f"    failed: {exc}")

    results_df = pd.DataFrame(rows)
    ok_df = results_df[results_df["status"] == "ok"].copy()

    if not ok_df.empty:
        ok_df["rank_val_rmse"] = ok_df["delta_val_rmse"].rank(method="min", ascending=True)
        ok_df["rank_val_mae"] = ok_df["delta_val_mae"].rank(method="min", ascending=True)
        ok_df["combined_rank_rmse_mae"] = ok_df["rank_val_rmse"] + ok_df["rank_val_mae"]
        ok_df = ok_df.sort_values(
            by=["combined_rank_rmse_mae", "delta_val_rmse", "delta_val_mae"],
            ascending=[True, True, True],
        )
        results_df = results_df.merge(
            ok_df[
                [
                    "feature_name_requested",
                    "rank_val_rmse",
                    "rank_val_mae",
                    "combined_rank_rmse_mae",
                ]
            ],
            on="feature_name_requested",
            how="left",
        )
    else:
        results_df["rank_val_rmse"] = np.nan
        results_df["rank_val_mae"] = np.nan
        results_df["combined_rank_rmse_mae"] = np.nan

    results_df = results_df.sort_values(
        by=["status", "combined_rank_rmse_mae", "delta_val_rmse", "delta_val_mae"],
        ascending=[True, True, True, True],
        na_position="last",
    )

    results_df.to_csv(output_dir / "engineered_feature_study_results.csv", index=False)

    ranked_ok = results_df[results_df["status"] == "ok"].copy()
    if not ranked_ok.empty:
        ranked_ok = ranked_ok.sort_values(
            by=["combined_rank_rmse_mae", "delta_val_rmse", "delta_val_mae"],
            ascending=[True, True, True],
        )
        ranked_ok.to_csv(output_dir / "engineered_feature_study_ranked.csv", index=False)

    return results_df


def save_delta_bar_chart(df, value_column, title, output_path):
    ok_df = df[df["status"] == "ok"].copy()
    if ok_df.empty:
        return

    ok_df = ok_df.sort_values(by=value_column, ascending=True)

    fig, ax = plt.subplots(figsize=(12, max(6, 0.35 * len(ok_df))))
    ax.barh(ok_df["feature_name_canonical"], ok_df[value_column])
    ax.axvline(0.0, linewidth=1.0)
    ax.set_xlabel(value_column)
    ax.set_ylabel("candidate feature")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


# MAIN


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = base_dataframe_numeric(CSV_PATH, TARGET_COLUMN)
    base_feature_columns = choose_base_feature_columns(raw_df, TARGET_COLUMN)
    base_X, base_y, base_clean_df = prepare_xy(raw_df, base_feature_columns, TARGET_COLUMN)

    print("=" * 80)
    print("GAM engineered feature study")
    print(f"CSV_PATH                 : {CSV_PATH}")
    print(f"TARGET_COLUMN            : {TARGET_COLUMN}")
    print(f"ROWS_WITH_TARGET         : {len(raw_df)}")
    print(f"BASE_ROWS_AFTER_CLEAN    : {len(base_clean_df)}")
    print(f"NUM_BASE_FEATURES        : {len(base_feature_columns)}")
    print(f"BASE_FEATURE_COLUMNS     : {base_feature_columns}")
    print(f"CANDIDATE_COUNT          : {len(CANDIDATE_ENGINEERED_FEATURES)}")
    print(f"DISTRIBUTION             : {DISTRIBUTION_FAMILY}")
    print(f"LINK                     : {LINK_FUNCTION}")
    print(f"SPLINE_BASIS             : {SPLINE_BASIS}")
    print(f"BASE_INTERACTION_TERMS   : {BASE_INTERACTION_TERMS}")
    print("=" * 80)

    config_snapshot = {
        "CSV_PATH": CSV_PATH,
        "TARGET_COLUMN": TARGET_COLUMN,
        "BASE_FEATURE_COLUMNS": list(base_feature_columns),
        "OUTPUT_DIR": OUTPUT_DIR,
        "DROP_MISSING_ROWS": DROP_MISSING_ROWS,
        "VALIDATION_FRACTION": VALIDATION_FRACTION,
        "RANDOM_STATE": RANDOM_STATE,
        "SHUFFLE_DATA": SHUFFLE_DATA,
        "AUTO_SELECT_HYPERPARAMS": AUTO_SELECT_HYPERPARAMS,
        "N_SPLINES_MIN": N_SPLINES_MIN,
        "N_SPLINES_MAX": N_SPLINES_MAX,
        "N_SPLINES_STEP": N_SPLINES_STEP,
        "LAMBDA_MIN": LAMBDA_MIN,
        "LAMBDA_MAX": LAMBDA_MAX,
        "LAMBDA_STEP": LAMBDA_STEP,
        "LAMBDA_VALUES": LAMBDA_VALUES,
        "FIXED_N_SPLINES": FIXED_N_SPLINES,
        "FIXED_LAM": FIXED_LAM,
        "DISTRIBUTION_FAMILY": DISTRIBUTION_FAMILY,
        "LINK_FUNCTION": LINK_FUNCTION,
        "SPLINE_BASIS": SPLINE_BASIS,
        "SPLINE_ORDER": SPLINE_ORDER,
        "MAX_ITER": MAX_ITER,
        "TOL": TOL,
        "VERBOSE": VERBOSE,
        "FIT_INTERCEPT": FIT_INTERCEPT,
        "BASE_INTERACTION_TERMS": BASE_INTERACTION_TERMS,
        "CANDIDATE_ENGINEERED_FEATURES": CANDIDATE_ENGINEERED_FEATURES,
        "CANDIDATE_AS_SPLINE": CANDIDATE_AS_SPLINE,
    }
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, indent=2)

    if AUTO_SELECT_HYPERPARAMS:
        params, _ = run_baseline_sweep(
            X=base_X,
            y=base_y,
            feature_names=base_feature_columns,
            output_dir=output_dir,
        )
        print(
            f"Selected baseline hyperparameters from sweep: "
            f"n_splines={params.n_splines}, lam={model_utils.format_float(params.lam)}"
        )
    else:
        params = BaselineParams(
            n_splines=FIXED_N_SPLINES,
            lam=FIXED_LAM,
        )

    with open(output_dir / "selected_baseline_params.json", "w", encoding="utf-8") as f:
        json.dump(asdict(params), f, indent=2)

    X_train, X_val, y_train, y_val = split_xy(base_X, base_y)
    baseline_train_metrics, baseline_val_metrics = fit_and_score(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        feature_names=base_feature_columns,
        n_splines=params.n_splines,
        lam=params.lam,
        interaction_terms=BASE_INTERACTION_TERMS,
        last_feature_linear=False,
    )

    pd.DataFrame(
        [
            {
                "n_splines": params.n_splines,
                "lam": params.lam,
                "train_mae": baseline_train_metrics.mae,
                "train_rmse": baseline_train_metrics.rmse,
                "train_r2": baseline_train_metrics.r2,
                "val_mae": baseline_val_metrics.mae,
                "val_rmse": baseline_val_metrics.rmse,
                "val_r2": baseline_val_metrics.r2,
                "num_rows": len(base_clean_df),
                "num_features": len(base_feature_columns),
            }
        ]
    ).to_csv(output_dir / "baseline_selected_model_metrics.csv", index=False)

    study_df = run_engineered_feature_study(
        raw_df=raw_df,
        base_feature_columns=base_feature_columns,
        target_column=TARGET_COLUMN,
        params=params,
        output_dir=output_dir,
    )

    save_delta_bar_chart(
        study_df,
        value_column="delta_val_rmse",
        title="Validation RMSE change after adding one engineered feature",
        output_path=output_dir / "candidate_delta_val_rmse.png",
    )
    save_delta_bar_chart(
        study_df,
        value_column="delta_val_mae",
        title="Validation MAE change after adding one engineered feature",
        output_path=output_dir / "candidate_delta_val_mae.png",
    )

    print("=" * 80)
    print(f"Done. Outputs written to: {output_dir.resolve()}")
    print(f"Selected baseline params: n_splines={params.n_splines}, lam={model_utils.format_float(params.lam)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
