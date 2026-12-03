"""GAM workflow regressions using a deterministic substitute for pyGAM fitting."""

import contextlib
import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from models.gam import gam_utils


class Term:
    def __init__(self, parts):
        self.parts = parts

    def __add__(self, other):
        return Term(self.parts + other.parts)


def fake_pygam(failures=()):
    module = types.ModuleType("pygam")
    module.s = lambda index, **options: Term([("spline", index, options)])
    module.l = lambda index, **options: Term([("linear", index, options)])
    module.te = lambda *terms: Term([("tensor", [term.parts for term in terms])])
    module.fits = []

    class GAM:
        def __init__(self, terms, **options):
            self.options = terms.parts[0][2]

        def fit(self, X, y):
            setting = (self.options["lam"], self.options["n_splines"])
            module.fits.append(setting)
            if setting in failures:
                raise ValueError("")
            self.mean = float(np.mean(y))
            return self

        def predict(self, X):
            offset = self.options["n_splines"] / 100 + self.options["lam"] / 10
            return np.full(len(X), self.mean + offset + X.shape[1] / 1000)

    module.GAM = GAM
    return module


def load_script(name):
    path = PROJECT / "models" / "gam" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_gam_regression_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fixture_frame():
    values = np.arange(40, dtype=float)
    return pd.DataFrame({
        "AFR": 10 + values / 10,
        "SPEED": 3000 + values * 100,
        "intake_valve_lift": 0.5 + values / 40,
        "brake_torque": 20 + values / 10 + np.sin(values),
    })


def expected_sweep(X, y, failures=()):
    """Reference the original lambda-first grid, score definitions, and CSV fields."""
    train, val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
    rows = []
    for lam in (0.1, 0.4):
        for n_splines in (5, 6):
            row = {"n_splines": n_splines, "lam": lam}
            failed = (lam, n_splines) in failures
            for split, values, target in (("train", train, y_train), ("val", val, y_val)):
                prediction = np.full(len(values), float(np.mean(y_train)) + n_splines / 100 + lam / 10 + X.shape[1] / 1000)
                scores = (
                    metrics.mean_absolute_error(target, prediction),
                    math.sqrt(metrics.mean_squared_error(target, prediction)),
                    metrics.r2_score(target, prediction),
                )
                for name, score in zip(("mae", "rmse", "r2"), scores):
                    row[f"{split}_{name}"] = np.nan if failed else score
            row.update(status="error" if failed else "ok", error_message=np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


class GamHelperRegressionTests(unittest.TestCase):
    def test_preparation_preserves_missing_value_policy_and_input(self):
        frame = pd.DataFrame({"x": ["1", "bad", "3"], "y": [4, 5, 6], "unused": [None] * 3}, index=[10, 20, 30])
        original = frame.copy(deep=True)
        X, y, clean = gam_utils.prepare_xy(frame, ["x"], "y")
        np.testing.assert_array_equal(X, [[1.0], [3.0]])
        np.testing.assert_array_equal(y, [4.0, 6.0])
        self.assertEqual(list(clean.index), [0, 1])
        X, _, clean = gam_utils.prepare_xy(frame, ["x"], "y", drop_missing_rows=False)
        self.assertTrue(np.isnan(X[1, 0]))
        self.assertEqual(list(clean.index), [10, 20, 30])
        pd.testing.assert_frame_equal(frame, original)

    def test_result_schema_and_empty_error_message_are_preserved(self):
        scores = types.SimpleNamespace(mae=1.0, rmse=2.0, r2=0.5)
        row = gam_utils.sweep_row(6, 0.2, scores, vars(scores))
        self.assertEqual(list(row), [
            "n_splines", "lam", "train_mae", "train_rmse", "train_r2",
            "val_mae", "val_rmse", "val_r2", "status", "error_message",
        ])
        self.assertEqual((row["status"], row["error_message"]), ("ok", ""))
        failed = gam_utils.sweep_row(6, 0.2, error_message="")
        self.assertEqual((failed["status"], failed["error_message"]), ("error", ""))
        self.assertTrue(np.isnan(failed["val_rmse"]))

    def test_metric_changes_preserve_zero_denominators_and_improvement_flags(self):
        result = gam_utils.compare_metrics(
            dict(mae=2.0, rmse=4.0, r2=0.5), dict(mae=0.0, rmse=4.0, r2=0.5),
            dict(mae=1.0, rmse=2.0, r2=0.75), dict(mae=0.0, rmse=2.0, r2=0.75),
        )
        self.assertEqual(result["delta_train_mae"], -1.0)
        self.assertEqual(result["pct_delta_train_mae"], -50.0)
        self.assertTrue(np.isnan(result["pct_delta_val_mae"]))
        self.assertFalse(result["improves_val_mae"])
        self.assertTrue(result["improves_val_rmse"])
        self.assertFalse(result["improves_both_val_mae_rmse"])

    def test_heatmap_preserves_first_duplicates_missing_points_and_axis_order(self):
        frame = pd.DataFrame({
            "lam": [1.0, 1.0, 2.0, 2.0, np.nan],
            "n_splines": [5, 5, 5, 6, 6], "metric": [np.nan, 9.0, 4.0, 7.0, 12.0],
        })
        actual = gam_utils.make_metric_grid(frame, "metric", [6, 5, 7], [2.0, 1.0, 3.0, np.nan])
        expected = np.full((4, 3), np.nan)
        expected[0, :2] = [7.0, 4.0]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(gam_utils.make_metric_grid(pd.DataFrame(), "metric", [5], []).shape, (0, 1))


class GamWorkflowRegressionTests(unittest.TestCase):
    def test_basic_sweep_keeps_grid_order_scores_selection_and_artifact_names(self):
        module = load_script("gam_training_suite")
        frame = fixture_frame()
        fake = fake_pygam()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            csv = directory / "data.csv"
            frame.to_csv(csv, index=False)
            output = directory / "results"
            module.CSV_PATH, module.OUTPUT_DIR = str(csv), str(output)
            module.FEATURE_COLUMNS = ["AFR", "SPEED"]
            module.N_SPLINES_MIN, module.N_SPLINES_MAX, module.N_SPLINES_STEP = 5, 6, 1
            module.LAMBDA_MIN, module.LAMBDA_MAX, module.LAMBDA_STEP = 0.1, 0.4, 0.3
            with patch.dict(sys.modules, {"pygam": fake}), contextlib.redirect_stdout(io.StringIO()):
                module.run_sweep()
            actual = pd.read_csv(output / "gam_sweep_results.csv")
            expected = expected_sweep(frame[["AFR", "SPEED"]].to_numpy(), frame.brake_torque.to_numpy())
            pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-12, rtol=1e-12)
            self.assertEqual(fake.fits, [(0.1, 5), (0.1, 6), (0.4, 5), (0.4, 6)])
            best = json.loads((output / "best_by_val_rmse.json").read_text())
            winner = expected.loc[expected.val_rmse.idxmin()]
            self.assertEqual((best["n_splines"], best["lam"]), (winner.n_splines, winner.lam))
            self.assertEqual(len(list(output.glob("*.png"))), 6)
            self.assertEqual(len(list(output.iterdir())), 9)

    def test_feature_study_keeps_failed_rows_paired_samples_and_ranked_outputs(self):
        module = load_script("gam_training_suite_feature_study")
        frame = fixture_frame()
        frame.loc[0, "intake_valve_lift"] = np.nan
        failures = {(0.4, 5)}
        fake = fake_pygam(failures)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            csv = directory / "data.csv"
            frame.to_csv(csv, index=False)
            output = directory / "results"
            module.CSV_PATH, module.OUTPUT_DIR = str(csv), str(output)
            module.TARGET_COLUMN = "brake_torque"
            module.BASE_FEATURE_COLUMNS = ["AFR", "SPEED"]
            module.CANDIDATE_ENGINEERED_FEATURES = ["intake_valve_lift_sq", "unknown_feature"]
            module.N_SPLINES_MIN, module.N_SPLINES_MAX, module.N_SPLINES_STEP = 5, 6, 1
            module.LAMBDA_STEP, module.LAMBDA_VALUES = None, [0.1, 0.4]
            with patch.dict(sys.modules, {"pygam": fake}), contextlib.redirect_stdout(io.StringIO()):
                module.main()
            actual = pd.read_csv(output / "baseline_sweep_results.csv")
            expected = expected_sweep(frame[["AFR", "SPEED"]].to_numpy(), frame.brake_torque.to_numpy(), failures)
            pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-12, rtol=1e-12)
            self.assertEqual(fake.fits[:4], [(0.1, 5), (0.1, 6), (0.4, 5), (0.4, 6)])
            results = pd.read_csv(output / "engineered_feature_study_results.csv").set_index("feature_name_requested")
            self.assertEqual(results.loc["intake_valve_lift_sq", "rows_used"], 39)
            self.assertEqual(results.loc["intake_valve_lift_sq", "status"], "ok")
            self.assertEqual(results.loc["unknown_feature", "status"], "error")
            self.assertTrue((output / "engineered_feature_study_ranked.csv").exists())
            self.assertTrue((output / "selected_baseline_params.json").exists())
            self.assertEqual(len(list(output.glob("*.png"))), 2)


if __name__ == "__main__":
    unittest.main()
