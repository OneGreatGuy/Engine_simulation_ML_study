import sys
from pathlib import Path
from functools import partial

# keep standalone execution working while using project-package imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils


import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler


CSV_PATH = "../../data/processed/merged_out.csv"
TARGET_COLUMN = "brake_torque"
OUTPUT_DIR = "outputs/kmeans_raw_grid_out"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

RAW_FEATURES = [
    "AFR",
    "SPEED",
    "converging_restrictor_length",
    "restrictor_diverging_length",
    "runner_diameter",
    "Runner_length",
    "runner_converging_length",
    "Plenum_diameter",
    "intake_valve_dur",
    "intake_valve_lift",
    "Intake_cycle",
    "CR",
    "exhuast_valve_dur",
    "exhuast_valve_lift",
    "Exhuast_cycle",
    "exhuast_diameter",
    "Exhuast_expansion_length",
    "exhuast_length",
]

# Grid across KMeans hyperparameters
KMEANS_GRID = {
    "n_clusters": [2, 3, 4, 5, 6, 8, 10, 12],
    "init": ["k-means++", "random"],
    "n_init": [10, 20],
    "max_iter": [300, 600],
    "algorithm": ["lloyd", "elkan"],
}


load_dataset = partial(
    model_utils.load_tabular_dataset,
    feature_columns=RAW_FEATURES,
    target_column=TARGET_COLUMN,
    drop_missing=True,
)


split_dataset = partial(
    model_utils.split_xy_dataset,
    feature_columns=RAW_FEATURES,
    drop_missing_target=False,
    validate_target=False,
)


def prepare_features(X_train_raw, X_val_raw, X_test_raw):
    """
    Median-impute and standard-scale using TRAIN ONLY.
    Then transform validation/test with the fitted training preprocessors.
    """
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train_raw)
    X_val_imp = imputer.transform(X_val_raw)
    X_test_imp = imputer.transform(X_test_raw)

    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    return X_train_scaled, X_val_scaled, X_test_scaled, imputer, scaler


metric_bundle = partial(model_utils.regression_metrics, metric_names=('mae', 'mse', 'rmse', 'r2'))


def build_cluster_target_map(train_labels, y_train):
    """
    Map each cluster index to the mean training target value in that cluster.
    Also return the global training mean as a safe fallback.
    """
    training_targets = np.asarray(y_train)
    global_mean = float(np.mean(training_targets))

    cluster_to_target_mean = {}
    for label in np.unique(train_labels):
        cluster_targets = training_targets[train_labels == label]
        cluster_to_target_mean[int(label)] = float(np.mean(cluster_targets))

    return cluster_to_target_mean, global_mean


def predict_from_clusters(labels, cluster_to_target_mean, fallback_value):
    return np.array(
        [cluster_to_target_mean.get(int(label), fallback_value) for label in labels],
        dtype=float,
    )


def evaluate_single_config(config_id, params, X_train, X_val, X_test, y_train, y_val, y_test):
    model = KMeans(
        **params,
        random_state=RANDOM_STATE,
    )

    model.fit(X_train)

    cluster_to_target_mean, global_mean = build_cluster_target_map(model.labels_, y_train)

    val_labels = model.predict(X_val)
    test_labels = model.predict(X_test)

    val_pred = predict_from_clusters(val_labels, cluster_to_target_mean, global_mean)
    test_pred = predict_from_clusters(test_labels, cluster_to_target_mean, global_mean)

    val_metrics = metric_bundle(y_val, val_pred)
    test_metrics = metric_bundle(y_test, test_pred)

    return {
        "config_id": config_id,
        **params,
        "train_inertia": float(model.inertia_),
        "train_n_iter": int(model.n_iter_),
        "val_mae": val_metrics["mae"],
        "val_mse": val_metrics["mse"],
        "val_rmse": val_metrics["rmse"],
        "val_r2": val_metrics["r2"],
        "test_mae": test_metrics["mae"],
        "test_mse": test_metrics["mse"],
        "test_rmse": test_metrics["rmse"],
        "test_r2": test_metrics["r2"],
    }


save_json = partial(model_utils.save_json, numpy_values=True)


def run_grid_search(csv_path=CSV_PATH, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    model_utils.ensure_dir(output_dir)

    print(f"Loading data from: {csv_path}")
    df = load_dataset(csv_path)
    print(f"Loaded dataset with shape: {df.shape}")

    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = split_dataset(
        df=df,
        target_col=TARGET_COLUMN,
        test_size=TEST_SIZE,
        val_size=VAL_SIZE,
        random_state=RANDOM_STATE,
    )

    raw_splits = {
        "X_train_raw.csv": X_train_raw,
        "X_val_raw.csv": X_val_raw,
        "X_test_raw.csv": X_test_raw,
        "y_train.csv": y_train,
        "y_val.csv": y_val,
        "y_test.csv": y_test,
    }
    for filename, split in raw_splits.items():
        split.to_csv(output_dir / filename, index=False)

    # Train-only preprocessing
    X_train, X_val, X_test, imputer, scaler = prepare_features(
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_test_raw=X_test_raw,
    )

    meta = {
        "csv_path": str(csv_path),
        "target_column": TARGET_COLUMN,
        "raw_features": RAW_FEATURES,
        "grid": KMEANS_GRID,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "val_size": VAL_SIZE,
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "train_rows": int(X_train.shape[0]),
        "val_rows": int(X_val.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "n_features_used": int(X_train.shape[1]),
        "scoring_logic": (
            "Fit KMeans on X_train only. "
            "For each cluster, use the mean y_train of that cluster as the prediction value. "
            "Score val/test by assigning rows to training-fit clusters with predict()."
        ),
    }
    save_json(output_dir / "run_metadata.json", meta)

    grid = list(ParameterGrid(KMEANS_GRID))
    num_configs = len(grid)
    print(f"Evaluating {num_configs} KMeans configurations...")

    results = []
    for config_id, params in enumerate(grid, start=1):
        row = evaluate_single_config(
            config_id=config_id,
            params=params,
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
        )
        results.append(row)

        print(
            f"[{config_id}/{num_configs}] "
            f"val_rmse={row['val_rmse']:.4f} "
            f"val_mae={row['val_mae']:.4f} "
            f"val_r2={row['val_r2']:.4f} "
            f"params={params}"
        )

    results_df = pd.DataFrame(results)

    results_path = output_dir / "kmeans_grid_results.csv"
    results_df.to_csv(results_path, index=False)

    # Helpful rankings
    results_df.sort_values(["val_rmse", "val_mae"], ascending=[True, True]).to_csv(
        output_dir / "kmeans_ranked_by_val_rmse.csv",
        index=False,
    )
    results_df.sort_values(["val_mae", "val_rmse"], ascending=[True, True]).to_csv(
        output_dir / "kmeans_ranked_by_val_mae.csv",
        index=False,
    )
    results_df.sort_values("val_r2", ascending=False).to_csv(
        output_dir / "kmeans_ranked_by_val_r2.csv",
        index=False,
    )

    best_index = int(results_df["val_rmse"].idxmin())
    best_row = results_df.loc[best_index].to_dict()
    best_config_path = output_dir / "best_by_val_rmse.json"
    save_json(best_config_path, best_row)

    print(f"Done. Results saved to: {output_dir}")
    print(f"Main CSV: {results_path}")
    print(f"Best config JSON: {best_config_path}")

    return results_df


if __name__ == "__main__":
    run_grid_search(
        csv_path=CSV_PATH,
        output_dir=OUTPUT_DIR,
    )
