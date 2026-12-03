import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# Support running this file directly as well as importing it as a package
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.linear_regression"

from models import model_utils
from .config import DATASET_PATH, FEATURE_COLUMNS, OUTPUT_DIR as SAVED_OUTPUTS, TARGET_COLUMN

from .model_factory import load_dataset
from .feature_builders import LinearFeatureBuilder


def make_scatter_plot(x, y, x_name, y_name, output_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y, s=1, alpha=0.12)
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title(f"{y_name} vs {x_name}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def screening_columns(df):
    columns = FEATURE_COLUMNS.copy()
    if "THROTTLE_ANGLE" in df:
        columns.insert(2, "THROTTLE_ANGLE")
    if "throttle_size" in df:
        columns.append("throttle_size")
    return columns


def plot_raw_features(df, output_dir):
    raw_dir = output_dir / "raw_features"
    raw_dir.mkdir(parents=True, exist_ok=True)

    y = df[TARGET_COLUMN]

    for col in screening_columns(df):
        make_scatter_plot(
            x=df[col],
            y=y,
            x_name=col,
            y_name=TARGET_COLUMN,
            output_path=raw_dir / f"{model_utils.sanitize_filename(col)}.png",
        )


def plot_mapped_features(df, output_dir):
    mapped_dir = output_dir / "mapped_features"
    mapped_dir.mkdir(parents=True, exist_ok=True)

    raw_columns = screening_columns(df)
    y = df[TARGET_COLUMN]
    builder = LinearFeatureBuilder(level="mapped")
    mapped = builder.fit_transform(df)
    mapped = mapped.drop(columns=FEATURE_COLUMNS)

    if "THROTTLE_ANGLE" in df:
        throttle = df["THROTTLE_ANGLE"] / builder.full_throttle_angle
        mapped.insert(4, "throttle_norm", throttle)
        mapped.insert(5, "throttle_norm_sq", throttle ** 2)
    if "throttle_size" in df:
        position = mapped.columns.get_loc("exhuast_diameter_sq") + 1
        mapped.insert(position, "throttle_size_sq", df["throttle_size"] ** 2)

    X_mapped = pd.concat([df[raw_columns], mapped], axis=1)

    mapped_csv_path = output_dir / "mapped_features_preview.csv"
    pd.concat([X_mapped, y], axis=1).to_csv(mapped_csv_path, index=False)

    for col in mapped:
        make_scatter_plot(
            x=X_mapped[col],
            y=y,
            x_name=col,
            y_name=TARGET_COLUMN,
            output_path=mapped_dir / f"{model_utils.sanitize_filename(col)}.png",
        )


def main(csv_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(csv_path)

    plot_raw_features(df, output_dir)
    plot_mapped_features(df, output_dir)

    print(f"Saved plots to: {output_dir}")
    print(f"Raw plots: {output_dir / 'raw_features'}")
    print(f"Mapped plots: {output_dir / 'mapped_features'}")
    print(f"Mapped feature preview CSV: {output_dir / 'mapped_features_preview.csv'}")


if __name__ == "__main__":
    main(DATASET_PATH, (SAVED_OUTPUTS / "baseline_feature_screening"))
