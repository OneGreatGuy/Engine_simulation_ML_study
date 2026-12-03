"""Run the bounded or unbounded training-size sweep."""

import sys
from pathlib import Path

from functools import partial


# Support running this file directly as well as importing it as a package
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.linear_regression"

from models import model_utils

from . import linear_regression_utils
from .config import (
    BASE_AUGMENT_FEATURES,
    DATASET_PATH,
    FEATURE_COLUMNS,
    FINAL_BOUNDS,
    FULL_THROTTLE_ANGLE,
    OUTPUT_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
)

DEFAULT_N_RUNS = 10


def run_training_size_sweep(
    csv_path=DATASET_PATH,
    output_dir=OUTPUT_DIR / "followup_training_size_bounded",
    target_column=TARGET_COLUMN,
    random_state=RANDOM_STATE,
    val_fraction=0.15,
    test_fraction=0.15,
    throttle_angle=FULL_THROTTLE_ANGLE,
    n_runs=DEFAULT_N_RUNS,
    *,
    bounded=True,
):
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1.")
    make_pipeline = partial(
        model_utils.make_linear_pipeline,
        engineered_features=BASE_AUGMENT_FEATURES,
        feature_columns=FEATURE_COLUMNS,
        feature_builder_class=linear_regression_utils.TrainingSizeFeatureBuilder,
    )
    load_dataset = partial(
        model_utils.load_and_prepare_dataset,
        feature_columns=FEATURE_COLUMNS,
        apply_all_bounds=model_utils.apply_all_bounds,
    )
    evaluate_fraction = partial(
        model_utils.evaluate_single_fraction,
        compute_metrics=partial(model_utils.regression_metrics, metric_names=("mae", "rmse", "r2")),
        make_pipeline=make_pipeline,
    )
    return linear_regression_utils.run_training_size_sweep(
        csv_path, output_dir, target_column, random_state, val_fraction, test_fraction,
        throttle_angle, n_runs,
        load_and_prepare_dataset=load_dataset,
        evaluate_single_fraction=evaluate_fraction,
        feature_columns=FEATURE_COLUMNS, engineered_features=BASE_AUGMENT_FEATURES,
        bounds=FINAL_BOUNDS if bounded else None, count_all_rows=True,
    )


def main(*, bounded=True):
    kind = "bounded" if bounded else "unbounded"
    args = linear_regression_utils.parse_training_size_args(
        output_dir=OUTPUT_DIR / f"followup_training_size_{kind}",
        target_column=TARGET_COLUMN, random_state=RANDOM_STATE,
        throttle_angle=FULL_THROTTLE_ANGLE, n_runs=DEFAULT_N_RUNS,
    )
    if args.throttle_angle < 0:
        args.throttle_angle = None
    run_training_size_sweep(**vars(args), bounded=bounded)


if __name__ == "__main__":
    main()
