import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from config import EPS, FEATURE_COLUMNS, FULL_THROTTLE_ANGLE


class EngineFeatureBuilder(BaseEstimator, TransformerMixin):
    """
    Build progressively richer tabular feature sets for neural-network regression.

    Levels:
        raw -> original columns only
        mapped -> raw + nonlinear univariate mappings
        engineered -> mapped + physics-inspired engineered features
        interaction -> engineered + selected domain-driven interactions
    """

    def __init__(self, level='raw', full_throttle_angle=FULL_THROTTLE_ANGLE):
        self.level = level
        self.full_throttle_angle = full_throttle_angle

    def fit(self, X, y=None):
        self._validate_input(X)
        self.afr_mean_ = float(X["AFR"].mean())
        self.feature_names_out_ = self._build_features(X).columns.to_numpy()
        return self

    def transform(self, X):
        self._validate_input(X)
        return self._build_features(X)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def _validate_input(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("EngineFeatureBuilder expects a pandas DataFrame as input.")
        missing = sorted(set(FEATURE_COLUMNS) - set(X.columns))
        if missing:
            raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    def _build_features(self, X):
        df = X[FEATURE_COLUMNS].copy()

        if self.level in {"mapped", "engineered", "interaction"}:
            df["speed_sq"] = df["SPEED"] ** 2
            df["speed_cu"] = df["SPEED"] ** 3

            df["afr_centered"] = df["AFR"] - self.afr_mean_
            df["afr_centered_sq"] = df["afr_centered"] ** 2

            df["throttle_norm"] = df["THROTTLE_ANGLE"] / self.full_throttle_angle
            df["throttle_norm_sq"] = df["throttle_norm"] ** 2

            df["runner_diameter_sq"] = df["runner_diameter"] ** 2
            df["plenum_diameter_sq"] = df["Plenum_diameter"] ** 2
            df["exhuast_diameter_sq"] = df["exhuast_diameter"] ** 2
            df["throttle_size_sq"] = df["throttle_size"] ** 2
            df["runner_length_sq"] = df["Runner_length"] ** 2
            df["exhuast_length_sq"] = df["exhuast_length"] ** 2
            df["cr_sq"] = df["CR"] ** 2

        if self.level in {"engineered", "interaction"}:
            df["restrictor_total_length"] = (
                df["converging_restrictor_length"] + df["restrictor_diverging_length"]
            )
            df["runner_slenderness"] = df["Runner_length"] / (df["runner_diameter"] + EPS)
            df["plenum_to_runner_ratio"] = df["Plenum_diameter"] / (df["runner_diameter"] + EPS)
            df["exhuast_slenderness"] = df["exhuast_length"] / (df["exhuast_diameter"] + EPS)
            df["intake_event_strength"] = df["intake_valve_dur"] * df["intake_valve_lift"]
            df["exhuast_event_strength"] = df["exhuast_valve_dur"] * df["exhuast_valve_lift"]
            df["cam_phase_split"] = df["Intake_cycle"] - df["Exhuast_cycle"]
            df["runner_area_proxy"] = df["runner_diameter_sq"]
            df["exhuast_area_proxy"] = df["exhuast_diameter_sq"]
            df["throttle_area_proxy"] = df["throttle_size_sq"]

        if self.level == "interaction":
            df["speed_x_runner_length"] = df["SPEED"] * df["Runner_length"]
            df["speed_x_runner_diameter"] = df["SPEED"] * df["runner_diameter"]
            df["speed_x_plenum_diameter"] = df["SPEED"] * df["Plenum_diameter"]
            df["speed_x_exhuast_length"] = df["SPEED"] * df["exhuast_length"]
            df["speed_x_intake_event_strength"] = df["SPEED"] * df["intake_event_strength"]
            df["speed_x_exhuast_event_strength"] = df["SPEED"] * df["exhuast_event_strength"]
            df["throttle_x_throttle_size"] = df["THROTTLE_ANGLE"] * df["throttle_size"]
            df["afr_x_cr"] = df["AFR"] * df["CR"]
            df["runner_length_x_diameter"] = df["Runner_length"] * df["runner_diameter"]
            df["exhuast_length_x_diameter"] = df["exhuast_length"] * df["exhuast_diameter"]

        return df
