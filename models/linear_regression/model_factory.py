from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LinearRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from functools import partial

from models import model_utils

from .config import ELASTICNET_ALPHAS, ELASTICNET_L1_RATIOS, MODEL_SPECS, RIDGE_ALPHAS
from .feature_builders import LinearFeatureBuilder

from .config import FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE, VAL_SIZE


load_dataset = partial(
    model_utils.load_tabular_dataset,
    feature_columns=FEATURE_COLUMNS,
    target_column=TARGET_COLUMN,
)
split_dataset = partial(
    model_utils.split_dataframe_dataset,
    test_size=TEST_SIZE,
    val_size=VAL_SIZE,
    random_state=RANDOM_STATE,
)
get_xy = partial(model_utils.get_xy, feature_columns=FEATURE_COLUMNS, target_column=TARGET_COLUMN)
get_x_only = partial(model_utils.get_x_only, feature_columns=FEATURE_COLUMNS)


def save_splits(output_dir, train, val, test):
    for name, frame in zip(("train", "val", "test"), (train, val, test)):
        frame.to_csv(output_dir / f"{name}_split.csv", index=False)


def make_estimator(name):
    if name == "ols":
        return LinearRegression()
    if name == "ridge":
        return RidgeCV(alphas=RIDGE_ALPHAS, cv=5)
    if name == "elasticnet":
        return ElasticNetCV(
            alphas=ELASTICNET_ALPHAS,
            l1_ratio=ELASTICNET_L1_RATIOS,
            cv=5,
            max_iter=50000,
            random_state=42,
        )
    raise ValueError(f"Unknown estimator name: {name}")


def make_pipeline(feature_level, estimator_name):
    return Pipeline(
        steps=[
            ("features", LinearFeatureBuilder(level=feature_level)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", make_estimator(estimator_name)),
        ]
    )


def get_model_suite():
    return {
        model_name: make_pipeline(spec["feature_level"], spec["estimator"])
        for model_name, spec in MODEL_SPECS.items()
    }
