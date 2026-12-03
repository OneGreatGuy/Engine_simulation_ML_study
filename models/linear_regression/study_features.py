"""Feature formulas used by the feature and bounds studies."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import FEATURE_COLUMNS


FEATURE_NAME_ALIASES = {
    "speed_x_exhuast_event_strength/diameter": "speed_x_exhuast_event_strength_over_exhuast_diameter",
    "(Speed_x_intake_valve_du)^2": "speed_x_intake_valve_dur_sq_term",
    "(Speed_x_intake_valve_du)^3": "speed_x_intake_valve_dur_cu_term",
    "Runner_diameter^2": "runner_diameter_sq",
    "Runner_diameter^3": "runner_diameter_cu",
    "Plenum_to_runner_ratio^2": "plenum_to_runner_ratio_sq",
    "Plenum_to_runner_ratio^3": "plenum_to_runner_ratio_cu",
    "Exhuast_valve_lift^2": "exhuast_valve_lift_sq",
    "Exhuast_valve_lift^3": "exhuast_valve_lift_cu",
    "exhuast_slenderness^2": "exhuast_slenderness_sq",
    "exhuast_slenderness^3": "exhuast_slenderness_cu",
    "Exhuast_event_strength^2": "exhuast_event_strength_sq",
    "Exhuast_event_strength^3": "exhuast_event_strength_cu",
    "exhuast_valve_lift^2_x_exhuast_valve_dur": "exhuast_valve_lift_sq_x_exhuast_valve_dur",
    "speed_x_exhuast_valve_lift^2": "speed_x_exhuast_valve_lift_sq",
    "exhuast_runner_length_plus_diverging_length": "exhuast_length_plus_diverging_length",
    "runner_length_x_runner_diameter^2_x_pi": "runner_length_x_runner_diameter_sq_x_pi",
    "exhuast_runner_length_x_exhuast_diameter^2_x_pi": "exhuast_length_x_exhuast_diameter_sq_x_pi",
    "sin(cam_phase_split)": "sin_cam_phase_split",
}


def normalize_feature_names(names):
    return list(dict.fromkeys(FEATURE_NAME_ALIASES.get(name, name) for name in names))


def shared_engineered_features(df, eps):
    intake_event_strength = df["intake_valve_dur"] * df["intake_valve_lift"]
    exhuast_event_strength = df["exhuast_valve_dur"] * df["exhuast_valve_lift"]

    speed_sq = df["SPEED"] ** 2
    speed_cu = df["SPEED"] ** 3
    exhuast_slenderness = df["exhuast_length"] / (df["exhuast_diameter"] + eps)
    runner_slenderness = df["Runner_length"] / (df["runner_diameter"] + eps)
    plenum_to_runner_ratio = df["Plenum_diameter"] / (df["runner_diameter"] + eps)
    intake_event_strength_over_runner_diameter = intake_event_strength / (df["runner_diameter"] + eps)
    exhuast_event_strength_over_exhuast_diameter = exhuast_event_strength / (df["exhuast_diameter"] + eps)

    return {
        "exhuast_valve_dur_sq": df["exhuast_valve_dur"] ** 2,
        "intake_valve_dur_sq": df["intake_valve_dur"] ** 2,
        "exhuast_slenderness": exhuast_slenderness,
        "intake_event_strength": intake_event_strength,
        "exhuast_diameter_sq": df["exhuast_diameter"] ** 2,
        "exhuast_event_strength": exhuast_event_strength,
        "speed_sq": speed_sq,
        "speed_cu": speed_cu,
        "speed_x_intake_valve_dur": df["SPEED"] * df["intake_valve_dur"],
        "speed_x_intake_event_strength": df["SPEED"] * intake_event_strength,
        "speed_x_exhuast_event_strength": df["SPEED"] * exhuast_event_strength,
        "speed_x_exhuast_valve_dur": df["SPEED"] * df["exhuast_valve_dur"],
        "plenum_to_runner_ratio": plenum_to_runner_ratio,
        "intake_event_strength_over_runner_diameter": intake_event_strength_over_runner_diameter,
        "speed_x_intake_event_strength_sq": (df["SPEED"] * intake_event_strength) ** 2,
        "speed_x_exhuast_event_strength_over_exhuast_diameter": (
            df["SPEED"] * exhuast_event_strength_over_exhuast_diameter
        ),
        "exhuast_valve_lift_sq": df["exhuast_valve_lift"] ** 2,
        "exhuast_valve_lift_cu": df["exhuast_valve_lift"] ** 3,
        "intake_event_strength_over_runner_diameter_sq": intake_event_strength_over_runner_diameter ** 2,
        "runner_diameter_sq": df["runner_diameter"] ** 2,
        "runner_slenderness": runner_slenderness,
        "exhuast_valve_lift_sq_x_exhuast_valve_dur": (
            (df["exhuast_valve_lift"] ** 2) * df["exhuast_valve_dur"]
        ),
        "exhuast_length_x_exhuast_diameter_sq_x_pi": (
            df["exhuast_length"] * (df["exhuast_diameter"] ** 2) * np.pi
        ),
        "exhuast_event_strength_sq": exhuast_event_strength ** 2,
        "intake_event_strength_x_plenum_to_runner_ratio": intake_event_strength * plenum_to_runner_ratio,
        "runner_diameter_cu": df["runner_diameter"] ** 3,
        "exhuast_event_strength_cu": exhuast_event_strength ** 3,
        "speed_x_exhuast_valve_lift_sq": df["SPEED"] * (df["exhuast_valve_lift"] ** 2),
        "intake_event_strength_over_exhuast_event_strength": (
            intake_event_strength / (exhuast_event_strength + eps)
        ),
        "runner_to_exhuast_diameter_ratio": (
            df["runner_diameter"] / (df["exhuast_diameter"] + eps)
        ),
        "runner_area_to_exhuast_area_ratio": (
            (df["runner_diameter"] ** 2) / ((df["exhuast_diameter"] ** 2) + eps)
        ),
        "exhuast_valve_lift_over_exhuast_diameter": (
            df["exhuast_valve_lift"] / (df["exhuast_diameter"] + eps)
        ),
        "exhuast_path_length_over_exhuast_diameter": (
            (df["Exhuast_expansion_length"] + df["exhuast_length"])
            / (df["exhuast_diameter"] + eps)
        ),
    }


class LeanLinearFeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        *,
        base_features=None,
        dropped_base_features=None,
        added_engineered_features=None,
        eps=1e-08,
    ):
        self.base_features = base_features if base_features is not None else list(FEATURE_COLUMNS)
        self.dropped_base_features = dropped_base_features if dropped_base_features is not None else []
        self.added_engineered_features = added_engineered_features if added_engineered_features is not None else []
        self.eps = eps

    def fit(self, X, y=None):
        self._validate_input(X)
        self.afr_mean_ = float(X["AFR"].mean())
        out = self._build_features(X)
        self.feature_names_out_ = out.columns.to_numpy()
        return self

    def transform(self, X):
        self._validate_input(X)
        return self._build_features(X)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def _validate_input(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("LeanLinearFeatureBuilder expects a pandas DataFrame.")
        missing = sorted(set(FEATURE_COLUMNS) - set(X.columns))
        if missing:
            raise ValueError(f"Missing required raw feature columns: {missing}")

    def _engineered_feature_map(self, df):
        shared = shared_engineered_features(df, self.eps)
        intake_event_strength_over_runner_diameter = shared["intake_event_strength_over_runner_diameter"]
        exhuast_slenderness = shared["exhuast_slenderness"]
        plenum_to_runner_ratio = shared["plenum_to_runner_ratio"]
        exhuast_event_strength = shared["exhuast_event_strength"]
        intake_event_strength = shared["intake_event_strength"]
        speed_sq = shared["speed_sq"]
        exhuast_event_strength_over_exhuast_diameter = (
            exhuast_event_strength / (df["exhuast_diameter"] + self.eps)
        )

        afr_centered = df["AFR"] - self.afr_mean_

        restrictor_total_length = (
            df["converging_restrictor_length"] + df["restrictor_diverging_length"]
        )

        speed_x_exhuast_diameter = df["SPEED"] * df["exhuast_diameter"]
        cam_phase_split = df["Intake_cycle"] - df["Exhuast_cycle"]
        intake_lift_x_duration = df["intake_valve_lift"] * df["intake_valve_dur"]
        exhuast_lift_x_duration = df["exhuast_valve_lift"] * df["exhuast_valve_dur"]

        intake_to_exhuast_lift_ratio = (
            df["intake_valve_lift"] / (df["exhuast_valve_lift"] + self.eps)
        )
        intake_valve_lift_over_runner_diameter = (
            df["intake_valve_lift"] / (df["runner_diameter"] + self.eps)
        )

        runner_to_exhuast_length_ratio = (
            df["Runner_length"] / (df["exhuast_length"] + self.eps)
        )

        intake_event_strength_over_plenum_diameter = (
            intake_event_strength / (df["Plenum_diameter"] + self.eps)
        )
        exhuast_event_strength_over_exhuast_length = (
            exhuast_event_strength / (df["exhuast_length"] + self.eps)
        )

        runner_converging_frac = (
            df["runner_converging_length"] / (df["Runner_length"] + self.eps)
        )

        intake_path_length = (
            df["converging_restrictor_length"]
            + df["restrictor_diverging_length"]
            + df["Runner_length"]
            + df["runner_converging_length"]
        )
        intake_path_length_over_runner_diameter = intake_path_length / (df["runner_diameter"] + self.eps)

        speed_over_runner_length = df["SPEED"] / (df["Runner_length"] + self.eps)
        speed_x_intake_lift_x_duration = (
            df["SPEED"] * df["intake_valve_lift"] * df["intake_valve_dur"]
        )
        speed_x_exhuast_lift_x_duration = (
            df["SPEED"] * df["exhuast_valve_lift"] * df["exhuast_valve_dur"]
        )

        cr_x_intake_lift_x_duration = (
            df["CR"] * df["intake_valve_lift"] * df["intake_valve_dur"]
        )
        afr_x_intake_lift_x_duration = (
            df["AFR"] * df["intake_valve_lift"] * df["intake_valve_dur"]
        )

        return {
            **shared,
            "afr_centered": afr_centered,
            "afr_centered_sq": afr_centered ** 2,
            "plenum_diameter_sq": df["Plenum_diameter"] ** 2,
            "runner_length_sq": df["Runner_length"] ** 2,
            "exhuast_length_sq": df["exhuast_length"] ** 2,
            "cr_sq": df["CR"] ** 2,
            "restrictor_total_length": restrictor_total_length,
            "plenum_to_runner_ratio_sq": plenum_to_runner_ratio ** 2,
            "plenum_to_runner_ratio_cu": plenum_to_runner_ratio ** 3,
            "exhuast_slenderness_sq": exhuast_slenderness ** 2,
            "exhuast_slenderness_cu": exhuast_slenderness ** 3,
            "intake_event_strength_sq": intake_event_strength ** 2,
            "cam_phase_split": cam_phase_split,
            "sin_cam_phase_split": np.sin(cam_phase_split),
            "speed_x_runner_length": df["SPEED"] * df["Runner_length"],
            "speed_x_runner_diameter": df["SPEED"] * df["runner_diameter"],
            "speed_x_plenum_diameter": df["SPEED"] * df["Plenum_diameter"],
            "speed_x_exhuast_length": df["SPEED"] * df["exhuast_length"],
            "afr_x_cr": df["AFR"] * df["CR"],

            "speed_x_exhuast_diameter": speed_x_exhuast_diameter,
            "runner_length_plus_converging_length": (
                df["Runner_length"] + df["converging_restrictor_length"]
            ),
            "exhuast_length_plus_diverging_length": (
                df["exhuast_length"] + df["restrictor_diverging_length"]
            ),
            "intake_valve_dur_over_exhuast_valve_dur": (
                df["intake_valve_dur"] / (df["exhuast_valve_dur"] + self.eps)
            ),
            "exhuast_event_strength_over_exhuast_diameter": exhuast_event_strength_over_exhuast_diameter,
            "exhuast_event_strength_over_exhuast_diameter_sq": (
                exhuast_event_strength_over_exhuast_diameter ** 2
            ),
            "restrictor_length_ratio": (
                df["converging_restrictor_length"] / (df["restrictor_diverging_length"] + self.eps)
            ),
            "restrictor_conv_frac": (
                df["converging_restrictor_length"] / (restrictor_total_length + self.eps)
            ),
            "restrictor_div_frac": (
                df["restrictor_diverging_length"] / (restrictor_total_length + self.eps)
            ),
            "restrictor_length_product": (
                df["converging_restrictor_length"] * df["restrictor_diverging_length"]
            ),
            "restrictor_assymetry": (
                df["converging_restrictor_length"] - df["restrictor_diverging_length"]
            ),

            # new higher-order / interaction terms
            "speed_x_plenum_to_runner_ratio": df["SPEED"] * plenum_to_runner_ratio,
            "speed_x_intake_event_strength_over_runner_diameter": (
                df["SPEED"] * intake_event_strength_over_runner_diameter
            ),
            "speed_x_exhuast_diameter_sq": speed_x_exhuast_diameter ** 2,

            "speed_x_intake_valve_dur_sq_term": (df["SPEED"] * df["intake_valve_dur"]) ** 2,
            "speed_x_intake_valve_dur_cu_term": (df["SPEED"] * df["intake_valve_dur"]) ** 3,
            "speed_sq_intake_event_strength": speed_sq * intake_event_strength,
            "speed_sq_exhuast_event_strength": speed_sq * exhuast_event_strength,
            "speed_x_intake_valve_lift": df["SPEED"] * df["intake_valve_lift"],
            "speed_x_exhuast_valve_lift": df["SPEED"] * df["exhuast_valve_lift"],
            "speed_x_intake_event_strength_x_plenum_to_runner_ratio": (
                df["SPEED"] * intake_event_strength * plenum_to_runner_ratio
            ),
            "speed_sq_plenum_to_runner_ratio": speed_sq * plenum_to_runner_ratio,
            "runner_length_x_runner_diameter_sq_x_pi": (
                df["Runner_length"] * (df["runner_diameter"] ** 2) * np.pi
            ),
            "intake_valve_lift_sq": df["intake_valve_lift"] ** 2,
            "intake_valve_lift_cu": df["intake_valve_lift"] ** 3,
            "intake_lift_x_duration": intake_lift_x_duration,
            "exhuast_lift_x_duration": exhuast_lift_x_duration,
            "intake_to_exhuast_lift_ratio": intake_to_exhuast_lift_ratio,
            "intake_valve_lift_over_runner_diameter": intake_valve_lift_over_runner_diameter,
            "runner_to_exhuast_length_ratio": runner_to_exhuast_length_ratio,
            "intake_event_strength_over_plenum_diameter": intake_event_strength_over_plenum_diameter,
            "exhuast_event_strength_over_exhuast_length": exhuast_event_strength_over_exhuast_length,
            "runner_converging_frac": runner_converging_frac,
            "intake_path_length_over_runner_diameter": intake_path_length_over_runner_diameter,
            "speed_over_runner_length": speed_over_runner_length,
            "speed_x_intake_lift_x_duration": speed_x_intake_lift_x_duration,
            "speed_x_exhuast_lift_x_duration": speed_x_exhuast_lift_x_duration,
            "cr_x_intake_lift_x_duration": cr_x_intake_lift_x_duration,
            "afr_x_intake_lift_x_duration": afr_x_intake_lift_x_duration,
        }

    def _build_features(self, X):
        df = X.copy()
        dropped = set(self.dropped_base_features)
        active_base = [column for column in self.base_features if column not in dropped]
        out = df[active_base].copy()

        engineered_map = self._engineered_feature_map(df)
        normalized_features = normalize_feature_names(self.added_engineered_features)

        for feat in normalized_features:
            if feat not in engineered_map:
                available = ", ".join(sorted(engineered_map.keys()))
                raise ValueError(
                    f"Unknown engineered feature requested: {feat}\n"
                    f"Available engineered features are:\n{available}"
                )
            out[feat] = engineered_map[feat]

        return out


