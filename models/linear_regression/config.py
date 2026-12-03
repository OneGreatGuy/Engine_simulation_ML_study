"""Dataset paths and settings shared by the linear regression studies."""

import json
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
DATASET_PATH = STUDY_DIR.parents[1] / 'data' / 'processed' / 'merged_out.csv'
OUTPUT_DIR = STUDY_DIR / 'outputs'

FEATURE_COLUMNS = [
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

TARGET_COLUMN = "brake_torque"

RANDOM_STATE = 42
TEST_SIZE = 0.10
VAL_SIZE = 0.10
FULL_THROTTLE_ANGLE = 90.0
EPS = 1e-8

RIDGE_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
ELASTICNET_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
ELASTICNET_L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]

MODEL_SPECS = {
    "L0_raw_ols": {"feature_level": "raw", "estimator": "ols"},
    "L1_mapped_ols": {"feature_level": "mapped", "estimator": "ols"},
    "L2_engineered_ols": {"feature_level": "engineered", "estimator": "ols"},
    "L3_interaction_ols": {"feature_level": "interaction", "estimator": "ols"},
    "L4_ridge": {"feature_level": "interaction", "estimator": "ridge"},
    "L5_elasticnet": {"feature_level": "interaction", "estimator": "elasticnet"},
}

FINAL_BOUNDS = {
    "AFR": {"min": 10, "max": 15},
    "SPEED": {"min": 4000, "max": 12000},
    "converging_restrictor_length": {"min": None, "max": None},
    "restrictor_diverging_length": {"min": None, "max": None},
    "runner_diameter": {"min": 20, "max": 80},
    "Runner_length": {"min": 30, "max": 300},
    "runner_converging_length": {"min": None, "max": None},
    "Plenum_diameter": {"min": 50, "max": 200},
    "intake_valve_dur": {"min": 0.6, "max": 1.2},
    "intake_valve_lift": {"min": 0.9, "max": 1.7},
    "Intake_cycle": {"min": 455, "max": 475},
    "CR": {"min": 8, "max": 14},
    "exhuast_valve_dur": {"min": 0.7, "max": 1.4},
    "exhuast_valve_lift": {"min": 0.6, "max": 1.6},
    "Exhuast_cycle": {"min": 243, "max": 257},
    "exhuast_diameter": {"min": 20, "max": 110},
    "Exhuast_expansion_length": {"min": None, "max": None},
    "exhuast_length": {"min": 100, "max": 800},
}

BASE_AUGMENT_FEATURES = [
    "exhuast_valve_dur_sq",
    "intake_valve_dur_sq",
    "exhuast_slenderness",
    "intake_event_strength",
    "exhuast_diameter_sq",
    "exhuast_event_strength",
    "speed_sq",
    "speed_cu",
    "speed_x_intake_valve_dur",
    "speed_x_intake_event_strength",
    "speed_x_exhuast_event_strength",
    "speed_x_exhuast_valve_dur",
    "plenum_to_runner_ratio",
    "intake_event_strength_over_runner_diameter",
    "speed_x_intake_event_strength_sq",
    "speed_x_exhuast_event_strength_over_exhuast_diameter",
    "exhuast_valve_lift_sq",
    "exhuast_valve_lift_cu",
    "intake_event_strength_over_runner_diameter_sq",
    "runner_diameter_sq",
    "runner_slenderness",
    "exhuast_valve_lift_sq_x_exhuast_valve_dur",
    "exhuast_length_x_exhuast_diameter_sq_x_pi",
    "exhuast_event_strength_sq",
    "intake_event_strength_x_plenum_to_runner_ratio",
    "runner_diameter_cu",
    "exhuast_event_strength_cu",
    "speed_x_exhuast_valve_lift_sq",
    "intake_event_strength_over_exhuast_event_strength",
    "runner_to_exhuast_diameter_ratio",
    "runner_area_to_exhuast_area_ratio",
    "exhuast_valve_lift_over_exhuast_diameter",
    "exhuast_path_length_over_exhuast_diameter"
]



def study_settings():
    with (STUDY_DIR / "study_settings.json").open(encoding="utf-8") as file:
        return json.load(file)
