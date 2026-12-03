import csv
import re
from pathlib import Path


PARAMETER_MAP = {
    "AFR": "AFR",
    "SPEED": "SPEED",
    "THROTTLE_ANGLE": "THROTTLE_ANGLE",
    "CONVERGING_RESTRICTOR_LENGTH": "converging_restrictor_length",
    "RESTRICTOR_DIVERGING_LENGTH": "restrictor_diverging_length",
    "RUNNER_DIAMETER": "runner_diameter",
    "RUNNER_LENGTH": "Runner_length",
    "RUNNER_CONVERGING_LENGTH": "runner_converging_length",
    "PLENUM_DIAMETER": "Plenum_diameter",
    "INTAKE_VALVE_DUR": "intake_valve_dur",
    "INTAKE_VALVE_LIFT": "intake_valve_lift",
    "INTAKE_CYCLE": "Intake_cycle",
    "CR": "CR",
    "EXHUAST_VALVE_DUR": "exhuast_valve_dur",
    "EXHUAST_VALVE_LIFT": "exhuast_valve_lift",
    "EXHUAST_CYCLE": "Exhuast_cycle",
    "EXHUAST_DIAMETER": "exhuast_diameter",
    "EXHUAST_EXPANSION_LENGTH": "Exhuast_expansion_length",
    "EXHUAST_LENGTH": "exhuast_length",
    "THROTTLE_SIZE": "throttle_size",
}

RESULT_HEADERS = list(PARAMETER_MAP.values()) + ["brake_torque"]

NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$")

CONSTANTS_BLOCK_RE = re.compile(
    r"BAS:CONSTANTS\s*(.*?)(?=\n\s*[A-Z]+:[A-Z ][A-Z: ]*|\Z)",
    re.IGNORECASE | re.DOTALL,
)

BRAKE_TORQUE_RE = re.compile(
    r"BRAKE\s+TORQUE\s*\[N\*m\]\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)",
    re.IGNORECASE,
)


def _parse_value(raw: str):
    raw = raw.strip()
    if NUMBER_RE.fullmatch(raw):
        value = float(raw)
        if value.is_integer():
            return int(value)
        return value
    return raw


def _extract_parameters_from_constants_block(block_text: str) -> dict[str, object]:
    row: dict[str, object] = {}

    for block_name, output_name in PARAMETER_MAP.items():
        match = re.search(
            rf"\b{re.escape(block_name)}\s*=\s*([^,\n]+)",
            block_text,
            re.IGNORECASE,
        )
        row[output_name] = _parse_value(match.group(1)) if match else ""

    return row


def extract_case_results(file_path: str | Path) -> list[dict[str, object]]:
    """
    Parse a WAVE .out file and return one result row per case, where each row contains:
      - the selected BAS:CONSTANTS parameters
      - the associated brake torque

    Pairing rule:
      For each BAS:CONSTANTS block, take the first BRAKE TORQUE value that appears
      before the next BAS:CONSTANTS block. If another BAS:CONSTANTS block appears first,
      the older block is ignored.
    """
    file_path = Path(file_path)
    text = file_path.read_text(encoding="utf-8", errors="ignore")

    constants_matches = list(CONSTANTS_BLOCK_RE.finditer(text))
    if not constants_matches:
        return []

    results: list[dict[str, object]] = []

    for i, constants_match in enumerate(constants_matches):
        block_text = constants_match.group(1)
        search_start = constants_match.end()
        search_end = (
            constants_matches[i + 1].start()
            if i + 1 < len(constants_matches)
            else len(text)
        )

        torque_match = BRAKE_TORQUE_RE.search(text, search_start, search_end)
        if not torque_match:
            continue

        row = _extract_parameters_from_constants_block(block_text)
        row["brake_torque"] = _parse_value(torque_match.group(1))
        results.append(row)

    return results


def append_results_to_csv(rows: list[dict[str, object]], csv_path: str | Path = "results.csv") -> Path:
    csv_path = Path(csv_path)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_HEADERS)
        if write_header:
            writer.writeheader()

        for row in rows:
            writer.writerow({key: row.get(key, "") for key in RESULT_HEADERS})

    return csv_path


def process_out_file_and_append_results(results_csv: str | Path = "results.csv") -> list[dict[str, object]]:
    cwd = Path.cwd()

    out_files = list(cwd.glob("*.out"))
    if not out_files:
        raise FileNotFoundError("No .out file found in the working directory.")
    if len(out_files) > 1:
        raise RuntimeError(
            f"Expected exactly one .out file, found {len(out_files)}: {[f.name for f in out_files]}"
        )

    rows = extract_case_results(out_files[0])
    if not rows:
        raise RuntimeError("No BAS:CONSTANTS + BRAKE TORQUE pairs were found in the .out file.")

    append_results_to_csv(rows, results_csv)

    protected_files = {"engine_sim_stock_cp2_cams.wvm"}

    for pattern in ("*.out", "*.wvd", "*.wvm"):
        for file_path in cwd.glob(pattern):
            if file_path.name in protected_files:
                continue
            file_path.unlink()

    return rows
