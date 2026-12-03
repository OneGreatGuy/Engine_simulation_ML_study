from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import MODEL_SPECS, RANDOM_STATE
from feature_builders import EngineFeatureBuilder


def make_estimator(*, hidden_layer_sizes, alpha, learning_rate_init, max_iter):
    return MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size="auto",
        learning_rate="adaptive",
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        shuffle=True,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=25,
        tol=1e-4,
    )


def make_pipeline(*, feature_level, hidden_layer_sizes, alpha, learning_rate_init, max_iter):
    regressor = Pipeline(
        steps=[
            ("features", EngineFeatureBuilder(level=feature_level)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                make_estimator(
                    hidden_layer_sizes=hidden_layer_sizes,
                    alpha=alpha,
                    learning_rate_init=learning_rate_init,
                    max_iter=max_iter,
                ),
            ),
        ]
    )

    return TransformedTargetRegressor(
        regressor=regressor,
        transformer=StandardScaler(),
        check_inverse=False,
    )


def get_model_suite():
    return {
        model_name: make_pipeline(
            feature_level=spec["feature_level"],
            hidden_layer_sizes=spec["hidden_layer_sizes"],
            alpha=spec["alpha"],
            learning_rate_init=spec["learning_rate_init"],
            max_iter=spec["max_iter"],
        )
        for model_name, spec in MODEL_SPECS.items()
    }
