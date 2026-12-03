from __future__ import annotations

from pathlib import Path
from collections import Counter
import argparse
import sys

import pandas as pd


def rows_to_counter(df: pd.DataFrame) -> Counter:
    """
    Convert a DataFrame into a multiset of rows.
    Each row is treated as a tuple of values.
    """
    return Counter(tuple(row) for row in df.itertuples(index=False, name=None))


def format_column_mismatch(expected_cols: list[str], actual_cols: list[str], file_path: Path) -> str:
    expected_set = set(expected_cols)
    actual_set = set(actual_cols)

    missing = [col for col in expected_cols if col not in actual_set]
    extra = [col for col in actual_cols if col not in expected_set]

    parts = [f"Column mismatch in file: {file_path}"]

    if missing:
        parts.append(f"  Missing columns: {missing}")
    if extra:
        parts.append(f"  Extra columns: {extra}")

    if not missing and not extra and expected_cols != actual_cols:
        parts.append("  Same column names found, but column order is different.")
        parts.append(f"  Expected order: {expected_cols}")
        parts.append(f"  Actual order:   {actual_cols}")

    return "\n".join(parts)


def read_csv_strict(file_path: Path, canonical_columns: list[str] | None) -> tuple[pd.DataFrame, list[str]]:
    """
    Read CSV as strings so values are preserved exactly.
    If canonical_columns is provided, verify schema and reorder safely.
    """
    df = pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
    )

    # reject duplicate column names inside a single CSV
    if df.columns.duplicated().any():
        duplicated = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"File has duplicate column names: {file_path}\n  Duplicates: {duplicated}")

    actual_columns = df.columns.tolist()

    if canonical_columns is None:
        return df, actual_columns

    if set(actual_columns) != set(canonical_columns):
        raise ValueError(format_column_mismatch(canonical_columns, actual_columns, file_path))

    if actual_columns != canonical_columns:
        print(f"[INFO] Reordering columns in {file_path} to match the first CSV.")
        print(format_column_mismatch(canonical_columns, actual_columns, file_path))
        df = df[canonical_columns]

    return df, canonical_columns


def verify_merged_contains_all_original_data(frames: list[pd.DataFrame], merged_df: pd.DataFrame) -> None:
    """
    Verify the merged dataframe contains exactly all rows from the originals,
    including repeated rows.
    """
    originals_counter = Counter()
    for df in frames:
        originals_counter.update(rows_to_counter(df))

    merged_counter = rows_to_counter(merged_df)

    if originals_counter != merged_counter:
        missing_rows = originals_counter - merged_counter
        extra_rows = merged_counter - originals_counter

        msg = ["Merged verification failed."]

        if missing_rows:
            msg.append(f"  Missing row instances: {sum(missing_rows.values())}")
            sample_missing = list(missing_rows.items())[:5]
            msg.append(f"  Sample missing rows: {sample_missing}")

        if extra_rows:
            msg.append(f"  Extra row instances: {sum(extra_rows.values())}")
            sample_extra = list(extra_rows.items())[:5]
            msg.append(f"  Sample extra rows: {sample_extra}")

        raise ValueError("\n".join(msg))

    print("[OK] Verified merged data contains all rows from the original CSV files.")


def verify_deduped_still_contains_all_unique_rows(frames: list[pd.DataFrame], deduped_df: pd.DataFrame) -> None:
    """
    After duplicates are removed, verify that every unique row from the originals
    still exists in the final output.
    """
    original_unique_rows = set()
    for df in frames:
        original_unique_rows.update(tuple(row) for row in df.itertuples(index=False, name=None))

    deduped_rows = set(tuple(row) for row in deduped_df.itertuples(index=False, name=None))

    if original_unique_rows != deduped_rows:
        missing_unique = original_unique_rows - deduped_rows
        extra_unique = deduped_rows - original_unique_rows

        msg = ["Deduplicated verification failed."]

        if missing_unique:
            msg.append(f"  Missing unique rows: {len(missing_unique)}")
            msg.append(f"  Sample missing unique rows: {list(missing_unique)[:5]}")

        if extra_unique:
            msg.append(f"  Extra unique rows: {len(extra_unique)}")
            msg.append(f"  Sample extra unique rows: {list(extra_unique)[:5]}")

        raise ValueError("\n".join(msg))

    print("[OK] Verified deduplicated output still contains every unique row from the originals.")


def merge_csv_files(csv_files: list[str | Path], output_file: str | Path) -> None:
    if not csv_files:
        raise ValueError("No CSV files were provided.")

    csv_paths = [Path(p) for p in csv_files]
    output_path = Path(output_file)

    for path in csv_paths:
        if not path.exists():
            raise FileNotFoundError(f"Input file does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Input path is not a file: {path}")

    print("[INFO] Reading and validating CSV files...")

    frames: list[pd.DataFrame] = []
    canonical_columns: list[str] | None = None

    for i, path in enumerate(csv_paths, start=1):
        print(f"[INFO] Processing file {i}/{len(csv_paths)}: {path}")
        df, canonical_columns = read_csv_strict(path, canonical_columns)
        frames.append(df)

    print("[INFO] Concatenating CSV files...")
    merged_df = pd.concat(frames, ignore_index=True)

    expected_row_count = sum(len(df) for df in frames)
    actual_row_count = len(merged_df)

    if expected_row_count != actual_row_count:
        raise ValueError(
            f"Row count mismatch after concatenation.\n"
            f"  Expected total rows: {expected_row_count}\n"
            f"  Actual merged rows:  {actual_row_count}"
        )

    verify_merged_contains_all_original_data(frames, merged_df)

    duplicate_count = int(merged_df.duplicated().sum())
    print(f"[INFO] Number of duplicated rows found: {duplicate_count}")

    deduped_df = merged_df.drop_duplicates(ignore_index=True)

    verify_deduped_still_contains_all_unique_rows(frames, deduped_df)

    deduped_df.to_csv(output_path, index=False)
    print(f"[OK] Final merged CSV written to: {output_path}")
    print(f"[OK] Final row count after removing duplicates: {len(deduped_df)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge multiple CSV files into one, verify correctness, and remove duplicate rows."
    )
    parser.add_argument(
        "output_file",
        help="Path to the final merged CSV file."
    )
    parser.add_argument(
        "csv_files",
        nargs="+",
        help="One or more input CSV files to merge."
    )

    args = parser.parse_args()

    try:
        merge_csv_files(args.csv_files, args.output_file)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()