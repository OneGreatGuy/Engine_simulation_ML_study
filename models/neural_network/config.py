FEATURE_COLUMNS = [
    "AFR",
    "SPEED",
    "THROTTLE_ANGLE",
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
    "throttle_size",
]

TARGET_COLUMN = "brake_torque"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
FULL_THROTTLE_ANGLE = 90.0
EPS = 1e-8

PERMUTATION_REPEATS = 10

MODEL_SPECS = {
    "NN0_raw_small": {
        "feature_level": "raw",
        "hidden_layer_sizes": (64, 32),
        "alpha": 1e-4,
        "learning_rate_init": 1e-3,
        "max_iter": 600,
    },
    "NN1_mapped_small": {
        "feature_level": "mapped",
        "hidden_layer_sizes": (64, 32),
        "alpha": 1e-4,
        "learning_rate_init": 1e-3,
        "max_iter": 700,
    },
    "NN2_engineered_medium": {
        "feature_level": "engineered",
        "hidden_layer_sizes": (128, 64),
        "alpha": 3e-4,
        "learning_rate_init": 7e-4,
        "max_iter": 800,
    },
    "NN3_interaction_medium": {
        "feature_level": "interaction",
        "hidden_layer_sizes": (128, 64),
        "alpha": 5e-4,
        "learning_rate_init": 6e-4,
        "max_iter": 900,
    },
    "NN4_interaction_large": {
        "feature_level": "interaction",
        "hidden_layer_sizes": (256, 128, 64),
        "alpha": 1e-3,
        "learning_rate_init": 5e-4,
        "max_iter": 1000,
    },
}
