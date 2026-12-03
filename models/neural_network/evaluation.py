import sys
from pathlib import Path

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import pandas as pd
from sklearn.inspection import permutation_importance

from config import PERMUTATION_REPEATS, RANDOM_STATE


def save_network_summary(model, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pipeline = model.regressor_
    estimator = pipeline.named_steps["model"]
    feature_builder = pipeline.named_steps["features"]

    feature_names = list(feature_builder.get_feature_names_out())
    summary_lines = [
        f"hidden_layer_sizes={estimator.hidden_layer_sizes}",
        f"n_layers_={getattr(estimator, 'n_layers_', 'NA')}",
        f"n_outputs_={getattr(estimator, 'n_outputs_', 'NA')}",
        f"activation={estimator.activation}",
        f"solver={estimator.solver}",
        f"alpha={estimator.alpha}",
        f"learning_rate_init={estimator.learning_rate_init}",
        f"max_iter={estimator.max_iter}",
        f"n_iter_={getattr(estimator, 'n_iter_', 'NA')}",
        f"loss_={getattr(estimator, 'loss_', 'NA')}",
        f"best_validation_score_={getattr(estimator, 'best_validation_score_', 'NA')}",
        f"n_features_after_transform={len(feature_names)}",
    ]
    output_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    pd.DataFrame({"feature": feature_names}).to_csv(output_path.with_name("feature_names.csv"), index=False)


def save_permutation_importance(model, X, y, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = permutation_importance(
        model,
        X,
        y,
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": list(X.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance_df.to_csv(output_path, index=False)
    return importance_df
