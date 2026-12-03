"""Behavior checks for helpers shared within individual model directories."""

import importlib.util
import sys
import types
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import model_utils
from models.gam import gam_utils
from models.linear_regression import linear_regression_utils
from models.neural_network import neural_network_utils


class Term:
    def __init__(self, parts):
        self.parts = parts

    def __add__(self, other):
        return Term(self.parts + other.parts)


def fake_pygam():
    module = types.ModuleType("pygam")
    module.s = lambda index, **kwargs: Term([("spline", index, kwargs)])
    module.l = lambda index, **kwargs: Term([("linear", index, kwargs)])
    module.te = lambda *terms: Term([("tensor", [term.parts for term in terms])])
    module.GAM = lambda **kwargs: types.SimpleNamespace(options=kwargs)
    return module


class GamUtilityTests(unittest.TestCase):
    def test_feature_matching_keeps_strict_and_normalized_modes(self):
        names = ["SPEED", "Runner_length"]
        self.assertEqual(gam_utils.resolve_feature_index("SPEED", names), 0)
        with self.assertRaises(KeyError):
            gam_utils.resolve_feature_index("runner length", names)
        self.assertEqual(gam_utils.resolve_feature_index("runner length", names, normalize_names=True), 1)
        with self.assertRaises(IndexError):
            gam_utils.resolve_feature_index(2, names)

    def test_terms_preserve_linear_feature_and_tensor_interaction(self):
        with patch.dict(sys.modules, {"pygam": fake_pygam()}):
            term = gam_utils.build_terms(
                np.array(["SPEED", "Runner_length"]), 6, 0.2, "ps", 3,
                [("speed", "runner length")], True, normalize_names=True,
            )
        self.assertEqual([part[0] for part in term.parts], ["spline", "linear", "tensor"])
        self.assertEqual([part[1] for part in term.parts[:2]], [0, 1])
        marginals = term.parts[2][1]
        self.assertEqual([part[0][1] for part in marginals], [0, 1])
        self.assertEqual(marginals[0][0][2]["n_splines"], 6)

    def test_model_constructor_keeps_script_options(self):
        with patch.dict(sys.modules, {"pygam": fake_pygam()}):
            model = gam_utils.build_study_gam(
                ["SPEED"], 8, 0.5, [], False, spline_basis="ps", spline_order=3,
                distribution="normal", link="identity", max_iter=17, tol=0.002,
                fit_intercept=False, verbose=True,
            )
        self.assertEqual(model.options["max_iter"], 17)
        self.assertEqual(model.options["tol"], 0.002)
        self.assertFalse(model.options["fit_intercept"])
        self.assertTrue(model.options["verbose"])


class LinearUtilityTests(unittest.TestCase):
    def test_shared_feature_builder_preserves_columns_and_formulas(self):
        names = [
            "AFR", "SPEED", "intake_valve_dur", "intake_valve_lift",
            "exhuast_valve_dur", "exhuast_valve_lift", "exhuast_length",
            "exhuast_diameter", "Runner_length", "runner_diameter", "Plenum_diameter",
            "Exhuast_expansion_length",
        ]
        frame = pd.DataFrame({name: [2.0, 4.0] for name in names})
        builder = linear_regression_utils.TrainingSizeFeatureBuilder(
            ["AFR", "SPEED"], ["speed_sq", "runner_slenderness"], eps=0.5,
        )
        transformed = builder.fit_transform(frame)
        self.assertEqual(list(transformed), ["AFR", "SPEED", "speed_sq", "runner_slenderness"])
        np.testing.assert_array_equal(transformed.speed_sq, [4.0, 16.0])
        np.testing.assert_allclose(transformed.runner_slenderness, [2 / 2.5, 4 / 4.5])
        np.testing.assert_array_equal(builder.get_feature_names_out(), transformed.columns)

    def test_training_size_axes_and_splits_remain_distinct(self):
        frame = pd.DataFrame({"x": np.arange(500), "target": np.arange(500)})

        def evaluate(**kwargs):
            fraction = kwargs["fraction_pct"]
            size = round(len(kwargs["X_train_full"]) * fraction / 100)
            row = {"train_fraction_pct": fraction, "n_train_used": size}
            for prefix, multiplier in (("train", 1), ("val", 2)):
                for metric in ("mae", "rmse", "r2"):
                    row[f"{prefix}_{metric}"] = multiplier * size
            return row

        for count_all_rows in (False, True):
            with self.subTest(count_all_rows=count_all_rows):
                results, train, val, test = linear_regression_utils.run_one_sweep(
                    frame, run_id=1, target_column="target", base_random_state=42,
                    val_fraction=0.2, test_fraction=0.2, feature_columns=["x"],
                    evaluate_single_fraction=evaluate, count_all_rows=count_all_rows,
                )
                self.assertEqual((len(results), len(train), len(val), len(test)), (96, 300, 100, 100))
                self.assertEqual("n_rows_fit_total" in results, count_all_rows)
                np.testing.assert_allclose(results.d_train_mae_dn, 0.6 if count_all_rows else 1)


class NeuralUtilityTests(unittest.TestCase):
    def test_device_preparation_keeps_cpu_arrays_and_disables_tensor_cache(self):
        variant = {"x_train": np.ones((3, 2)), "y_train": np.ones(3)}
        for device, enabled in (("cpu", True), ("cuda", False)):
            result = neural_network_utils.maybe_move_variant_to_device(
                "fixture", variant, types.SimpleNamespace(type=device), enabled,
            )
            self.assertFalse(result["on_device"])
            self.assertIs(result["x_train"], variant["x_train"])
            self.assertIsNone(result["x_train_t"])
            self.assertNotIn("on_device", variant)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_cached_training_returns_model_and_epoch_history(self):
        import torch

        class Regressor(torch.nn.Module):
            def __init__(self, input_dim, hidden_sizes, activation, output_activation):
                super().__init__()
                self.network = neural_network_utils.build_mlp_layers(
                    input_dim, hidden_sizes, activation, output_activation,
                )

            def forward(self, x):
                return self.network(x).squeeze(-1)

        x = np.arange(24, dtype=np.float32).reshape(12, 2) / 24
        y = x.sum(axis=1)
        model, artifacts = neural_network_utils.train_cached_model(
            x_train=x, y_train=y, x_val=x, y_val=y,
            x_train_t=None, y_train_t=None, x_val_t=None, y_val_t=None,
            hidden_layer_sizes=(4,), activation_name="tanh", loss_name="MSE",
            output_activation_name="linear", learning_rate=0.001, weight_decay=0,
            max_epochs=2, batch_size=12, eval_batch_size=12, patience=2,
            device=torch.device("cpu"), use_amp=False, seed=42, model_factory=Regressor,
            set_seed=torch.manual_seed,
            make_optimizer=partial(model_utils.make_optimizer, use_fused_adam=False),
            pin_best_state_to_cpu=False,
        )
        self.assertIsInstance(model, Regressor)
        self.assertEqual(artifacts["epochs_ran"], 2)
        self.assertTrue(np.isfinite(artifacts["best_val_loss"]))


if __name__ == "__main__":
    unittest.main()
