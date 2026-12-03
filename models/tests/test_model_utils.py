"""Regression checks for the shared helpers; no full model searches are run."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import unittest
from types import SimpleNamespace
from dataclasses import make_dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"x": np.arange(20), "brake_torque": np.arange(20)})

    def test_train_first_membership_matches_original_scripts(self):
        split = model_utils.split_dataset(self.df, "brake_torque", 0.2, 0.2, 42)
        # Captured from the original decision_tree_tuning.py implementation
        expected = (
            [18, 16, 13, 2, 9, 19, 4, 12, 7, 10, 14, 6],
            [15, 8, 1, 11],
            [17, 5, 0, 3],
        )
        for label, indexes in zip(("train", "val", "test"), expected):
            self.assertEqual(list(getattr(split, "X_" + label).index), indexes)
            self.assertEqual(list(getattr(split, "y_" + label).index), indexes)

    def test_test_first_membership_matches_data_utils(self):
        frames = model_utils.split_dataframe_dataset(self.df, test_size=0.2, val_size=0.2, random_state=42)
        # Captured from the original linear/neural data_utils implementations
        expected = (
            [10, 12, 9, 19, 11, 6, 18, 2, 4, 7, 3, 13],
            [8, 5, 16, 14],
            [0, 17, 15, 1],
        )
        for frame, values in zip(frames, expected):
            self.assertEqual(list(frame.x), values)
            self.assertEqual(list(frame.index), list(range(len(frame))))

    def test_whole_frame_train_first_preserves_same_membership(self):
        frames = model_utils.split_dataframes(self.df, 42, 0.2, 0.2)
        split = model_utils.split_dataset(self.df, "brake_torque", 0.2, 0.2, 42)
        for frame, label in zip(frames, ("train", "val", "test")):
            self.assertEqual(list(frame.x), list(getattr(split, "X_" + label).x))

    def test_splits_are_disjoint_and_cover_all_usable_rows(self):
        self.df.loc[4, "brake_torque"] = np.nan
        original = self.df.copy(deep=True)
        split = model_utils.split_dataset(self.df, "brake_torque", 0.2, 0.2, 42)
        indexes = [set(getattr(split, "X_" + label).index) for label in ("train", "val", "test")]
        self.assertEqual(set.union(*indexes), set(self.df.index) - {4})
        self.assertFalse(indexes[0] & indexes[1] or indexes[0] & indexes[2] or indexes[1] & indexes[2])
        pd.testing.assert_frame_equal(self.df, original)

    def test_tuple_variant_keeps_selected_features_and_missing_targets(self):
        self.df["other"] = 5
        self.df.loc[4, "brake_torque"] = np.nan
        parts = model_utils.split_xy_dataset(
            self.df, "brake_torque", 0.2, 0.2, 42,
            feature_columns=["x"], drop_missing_target=False,
        )
        self.assertEqual(len(parts), 6)
        self.assertTrue(all(list(frame) == ["x"] for frame in parts[:3]))
        self.assertEqual(sum(series.isna().sum() for series in parts[3:]), 1)

    def test_invalid_fractions_are_rejected(self):
        for val_size, test_size in ((0, 0.2), (0.2, 1), (0.6, 0.6)):
            with self.subTest(val_size=val_size, test_size=test_size), self.assertRaises(ValueError):
                model_utils.split_dataframes(self.df, 42, val_size, test_size)

    def test_missing_target_error(self):
        with self.assertRaisesRegex(ValueError, "Target column 'absent' not found"):
            model_utils.split_dataset(self.df, "absent", 0.2, 0.2, 42)


class MetricTests(unittest.TestCase):
    def test_known_regression_scores_and_key_order(self):
        scores = model_utils.regression_metrics([1, 3, 8], [2, 2, 6])
        self.assertEqual(list(scores), ["rmse", "mae", "r2"])
        self.assertAlmostEqual(scores["rmse"], math.sqrt(2))
        self.assertAlmostEqual(scores["mae"], 4 / 3)
        self.assertAlmostEqual(scores["r2"], 10 / 13)

    def test_mse_and_dataclass_output_variants(self):
        scores = model_utils.regression_metrics([1, 3, 8], [2, 2, 6], metric_names=("mae", "mse", "rmse", "r2"))
        self.assertEqual(list(scores), ["mae", "mse", "rmse", "r2"])
        self.assertEqual(scores["mse"], 2)
        bundle = make_dataclass("Metrics", [("mae", float), ("rmse", float), ("r2", float)])
        result = model_utils.regression_metrics([1, 3, 8], [2, 2, 6], metric_names=("mae", "rmse", "r2"), result_factory=bundle)
        self.assertIsInstance(result, bundle)
        self.assertAlmostEqual(result.mae, 4 / 3)

    def test_constant_target_policies_remain_distinct(self):
        self.assertEqual(model_utils.regression_metrics([2, 2, 2], [1, 1, 1])["r2"], 0)
        # the existing PyTorch calculation returns 1 for any constant target
        self.assertEqual(model_utils.compute_array_metrics([2, 2, 2], [1, 1, 1])["r2"], 1)


class PreprocessingTests(unittest.TestCase):
    def test_imputation_is_learned_from_training_only_and_unknown_categories_work(self):
        train = pd.DataFrame({"n": [1.0, np.nan, 5.0], "category": ["a", "b", "a"]})
        preprocessor = model_utils.build_preprocessor(train)
        preprocessor.fit(train)
        transformed = preprocessor.transform(pd.DataFrame({"n": [np.nan], "category": ["new"]}))
        np.testing.assert_array_equal(transformed, [[3.0, 0.0, 0.0]])

    def test_model_pipeline_and_scoring(self):
        from sklearn.tree import DecisionTreeRegressor

        frame = pd.DataFrame({"x": np.arange(40), "brake_torque": np.arange(40) * 2})
        split = model_utils.split_dataset(frame, "brake_torque", 0.2, 0.2, 42)
        builder = partial(model_utils.build_regression_pipeline, model_class=DecisionTreeRegressor)
        scores = model_utils.fit_and_score({"max_depth": 3, "random_state": 42}, split, build_pipeline=builder)
        self.assertEqual(set(scores), {f"{label}_{metric}" for label in ("train", "val", "test") for metric in ("mae", "rmse", "r2")})
        self.assertTrue(all(np.isfinite(value) for value in scores.values()))


class OutputTests(unittest.TestCase):
    def test_coefficients_and_intercept_output(self):
        model = SimpleNamespace(named_steps={
            "model": SimpleNamespace(coef_=np.array([1.0, -3.0]), intercept_=2.5),
            "features": SimpleNamespace(get_feature_names_out=lambda: ["a", "b"]),
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "coefficients.csv"
            result = model_utils.save_coefficients(model, path)
            self.assertEqual(list(result.feature), ["b", "a"])
            self.assertEqual(list(pd.read_csv(path).coefficient), [-3.0, 1.0])
            self.assertEqual(path.with_name("coefficients_intercept.txt").read_text(), "intercept=2.5\n")

    def test_prediction_schemas_and_return_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "predictions.csv"
            result = model_utils.save_predictions([1, 2], [2, 4], path)
            self.assertIsNone(result)
            frame = pd.read_csv(path)
            self.assertEqual(list(frame), ["y_true", "y_pred", "residual"])
            self.assertEqual(list(frame.residual), [-1, -2])
            result = model_utils.save_predictions(np.array([[1], [2]]), np.array([[2], [4]]), path,
                                            include_residual=False, flatten=True, return_frame=True)
            self.assertEqual(list(result), ["y_true", "y_pred"])
            self.assertEqual(list(pd.read_csv(path)), ["y_true", "y_pred"])

    def test_json_strict_and_numpy_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            with self.assertRaises(TypeError):
                model_utils.save_json(path, {"n": np.int64(3)})
            model_utils.save_json(path, {"n": np.int64(3), "x": np.float32(1.5)}, numpy_values=True)
            self.assertEqual(json.loads(path.read_text()), {"n": 3, "x": 1.5})

    def test_grid_profiles_preserve_missing_value_matching_policy(self):
        results = pd.DataFrame({
            "config_id": [1, 2, 3], "max_depth": [2, 5, None],
            "val_mae": [3.0, 2.0, 1.0], "val_rmse": [4.0, 3.0, 2.0], "val_r2": [0.1, 0.2, 0.3],
        })
        default = model_utils.build_best_profile(results, "max_depth", [2, 5, None], "rmse")
        recovery = model_utils.build_best_profile(results, "max_depth", [2, 5, None], "rmse", match_missing=True)
        self.assertEqual(list(default.config_id), [1, 2])
        self.assertEqual(list(recovery.config_id), [1, 2, 3])
        self.assertEqual(list(recovery.label), ["2", "5", "None"])


class SearchTests(unittest.TestCase):
    def test_training_size_derivatives_use_the_selected_row_count(self):
        frame = pd.DataFrame({"n_train_used": [10, 20, 40]})
        for metric in ("mae", "rmse", "r2"):
            frame[f"train_{metric}"] = [1.0, 2.0, 4.0]
            frame[f"val_{metric}"] = [2.0, 4.0, 8.0]
        first = model_utils.add_derivative_columns(frame)
        second = model_utils.add_derivative_columns(frame.rename(columns={"n_train_used": "n_rows_fit_used"}), x_column="n_rows_fit_used")
        for metric in ("mae", "rmse", "r2"):
            np.testing.assert_allclose(first[f"d_train_{metric}_dn"], 0.1)
            np.testing.assert_allclose(first[f"d_val_{metric}_dn"], 0.2)
            np.testing.assert_allclose(first[f"d_val_{metric}_dn"], second[f"d_val_{metric}_dn"])

    def test_width_snapping_and_seeds(self):
        clamp = partial(model_utils.clamp_width, size_min=20, size_max=256, size_step=2)
        self.assertEqual([clamp(value) for value in (-1, 21, 23, 999)], [20, 20, 24, 256])
        self.assertEqual(model_utils.architecture_seed(3, 64, random_state=42), 3106)
        self.assertEqual(model_utils.architecture_seed(3, 64, 2, random_state=42), 203106)
        self.assertEqual(model_utils.repeated_hidden_sizes(32, 3), (32, 32, 32))

    def test_random_start_respects_script_settings_and_exclusions(self):
        settings = dict(depth_values=[2, 3], size_min=20, size_max=22, size_step=2)
        remaining = model_utils.choose_random_start(np.random.default_rng(42), {(2, 20), (2, 22), (3, 20)}, **settings)
        self.assertEqual(remaining, (3, 22))
        self.assertIsNone(model_utils.choose_random_start(np.random.default_rng(42), {(2, 20), (2, 22), (3, 20), (3, 22)}, **settings))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed in this test runtime")
    def test_torch_loss_and_activation_helpers(self):
        import torch

        predictions, targets = torch.tensor([1.0, 3.0]), torch.tensor([2.0, 2.0])
        self.assertEqual(model_utils.compute_loss("MSE", predictions, targets).item(), 1)
        self.assertEqual(model_utils.compute_loss("MAE", predictions, targets).item(), 1)
        self.assertEqual(model_utils.compute_loss("Huber", predictions, targets).item(), 0.5)
        self.assertIsInstance(model_utils.get_activation("tanh"), torch.nn.Tanh)
        with self.assertRaises(ValueError):
            model_utils.get_activation("tanh", activation_names=("relu",))


if __name__ == "__main__":
    unittest.main()
