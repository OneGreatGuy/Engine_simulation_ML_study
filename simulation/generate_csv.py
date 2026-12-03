from __future__ import annotations

import csv
import random
from pathlib import Path


def generate_csv(
    num_rows: int,
    template_csv: str | Path = "case_template.csv",
    output_csv: str | Path = "generated_cases.csv",
) -> Path:
    """
    Read case_template.csv, use its first non-comment data row as defaults,
    generate `num_rows` randomized rows, and write them to output_csv.

    The template's original sample row is NOT copied to the output.
    """
    if num_rows <= 0:
        raise ValueError("num_rows must be > 0")

    template_csv = Path(template_csv)
    output_csv = Path(output_csv)

    if not template_csv.exists():
        raise FileNotFoundError(f"Template CSV not found: {template_csv}")

    def non_comment_lines(path: Path):
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for line in f:
                if line.strip().startswith("#") or not line.strip():
                    continue
                yield line

    reader = csv.DictReader(non_comment_lines(template_csv))
    fieldnames = reader.fieldnames
    if not fieldnames:
        raise ValueError("Template CSV has no header row.")

    template_row = next(reader, None)
    if template_row is None:
        raise ValueError("Template CSV must contain one data row to use as defaults.")

    def value_col(name: str) -> str:
        return f"block[BAS:CONSTANTS]/constant[{name}]@value"

    def units_col(name: str) -> str:
        return f"block[BAS:CONSTANTS]/constant[{name}]@units"

    def format_value(value) -> str:
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            return f"{value:.6f}".rstrip("0").rstrip(".")
        return str(value)

    def set_constant(row: dict[str, str], name: str, value, units: str | None = None) -> None:
        row[value_col(name)] = format_value(value)
        ucol = units_col(name)
        if units is not None and ucol in row:
            row[ucol] = units

    generated_rows: list[dict[str, str]] = []

    for i in range(1, num_rows + 1):
        row = dict(template_row)
        row["case@number"] = str(i)

        # Randomized parameters
        set_constant(row, "AFR", random.uniform(10, 16))
        set_constant(row, "SPEED", random.randint(3000, 12000), "rpm")
        set_constant(row, "THROTTLE_ANGLE", 90, "deg")
        set_constant(row, "converging_restrictor_length", random.uniform(1, 100), "mm")
        set_constant(row, "restrictor_diverging_length", random.uniform(1, 200), "mm")
        set_constant(row, "runner_diameter", random.uniform(10, 120), "mm")
        set_constant(row, "Runner_length", random.uniform(1, 300), "mm")
        set_constant(row, "runner_converging_length", random.uniform(5, 100), "mm")
        set_constant(row, "Plenum_diameter", random.uniform(10, 300), "mm")
        set_constant(row, "intake_valve_dur", random.uniform(0.5, 1.5))
        set_constant(row, "intake_valve_lift", random.uniform(0.5, 2.0))
        set_constant(row, "Intake_cycle", random.uniform(450, 480))
        set_constant(row, "CR", random.uniform(8, 15))
        set_constant(row, "exhuast_valve_dur", random.uniform(0.5, 1.5))
        set_constant(row, "exhuast_valve_lift", random.uniform(0.5, 2.0))
        set_constant(row, "Exhuast_cycle", random.uniform(240, 265), "deg")
        set_constant(row, "exhuast_diameter", random.uniform(10, 120), "mm")
        set_constant(row, "Exhuast_expansion_length", random.uniform(1, 100), "mm")
        set_constant(row, "exhuast_length", random.uniform(1, 1000), "mm")
        set_constant(row, "throttle_size", 30, "mm")

        generated_rows.append(row)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(generated_rows)

    return output_csv