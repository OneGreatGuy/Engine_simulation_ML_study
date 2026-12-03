"""Integration checks that model entry points actually use the shared helpers."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODELS.parent))
from models import model_utils


class ModelImportTests(unittest.TestCase):
    def test_shared_package_imports_from_project_root_without_bootstrap(self):
        result = subprocess.run(
            [sys.executable, "-c",
             "from models import model_utils; "
             "assert model_utils.split_dataset.__module__ == 'models.model_utils'"],
            cwd=MODELS.parent, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_training_entry_points_use_the_shared_module(self):
        for directory, module_name in (
            ("linear_regression", "train_linear_suite"),
            ("neural_network", "train_neural_suite"),
        ):
            with self.subTest(module=module_name):
                code = (
                    f"import {module_name} as entry; from models import model_utils; "
                    "assert entry.model_utils is model_utils; "
                    "assert entry.model_utils.regression_metrics([1, 2], [1, 2])['rmse'] == 0"
                )
                result = subprocess.run(
                    [sys.executable, "-c", code], cwd=MODELS / directory,
                    env={**os.environ, "MPLBACKEND": "Agg"},
                    capture_output=True, text=True, timeout=45,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_decision_tree_entry_point_creates_outputs_using_shared_helpers(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            rng = np.random.default_rng(42)
            x = rng.normal(size=80)
            csv_path = directory / "data.csv"
            pd.DataFrame({"x": x, "z": rng.normal(size=80), "brake_torque": 10 + x * 2}).to_csv(csv_path, index=False)
            output = directory / "new_outputs"
            result = subprocess.run(
                [sys.executable, str(MODELS / "decision_tree" / "decision_tree_tuning.py"),
                 "--csv_path", str(csv_path), "--output_dir", str(output)],
                cwd=directory, env={**os.environ, "MPLBACKEND": "Agg"},
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = pd.read_csv(output / "best_validation_settings_summary.csv")
            self.assertEqual(set(summary.sweep), {"max_depth", "min_samples_leaf", "min_samples_split", "ccp_alpha"})
            self.assertTrue((output / "run_metadata.json").exists())
            self.assertEqual(len(list(output.glob("*.png"))), 4)

    def test_shared_imports_resolve_in_every_consumer(self):
        consumers = []
        for path in MODELS.rglob("*.py"):
            if path.name == "model_utils.py" or "tests" in path.relative_to(MODELS).parts:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            except SyntaxError:
                self.assertEqual(path.relative_to(MODELS).as_posix(), "gam/gam_engineered_study.py")
                continue
            function_imports = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "models.model_utils"]
            self.assertFalse(function_imports, f"Function imports remain in {path}")
            imports = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "models"
                       and any(alias.name == "model_utils" for alias in node.names)]
            if imports:
                consumers.append(path)
            for node in imports:
                for alias in node.names:
                    self.assertEqual(alias.name, "model_utils")
                    self.assertIsNone(alias.asname, f"Module alias remains in {path}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "model_utils":
                    self.assertTrue(hasattr(model_utils, node.attr), f"{path}: missing {node.attr}")
        self.assertGreaterEqual(len(consumers), 33)

    def test_split_logic_is_not_redefined_in_consuming_scripts(self):
        for path in MODELS.rglob("*.py"):
            if path.name == "model_utils.py" or "tests" in path.relative_to(MODELS).parts:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    self.assertNotEqual(node.name, "split_dataset", f"Local splitter remains in {path}")


if __name__ == "__main__":
    unittest.main()
