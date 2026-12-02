"""Integration tests use a temporary demo pipeline, not the final project model."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from predict import CATEGORIES, FEATURES, predict, validate_input

HERE = Path(__file__).resolve().parent
SAMPLE = dict(age=27, sex="female", bmi=23.4, children=1,
              smoker="no", region="northeast")


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.model_path = Path(cls.temp.name) / "demo.joblib"
        data = pd.read_csv(HERE.parent / "data/insurance.csv").drop_duplicates()
        train, _ = train_test_split(data, test_size=0.2, random_state=42,
                                    stratify=data.smoker)
        cls.model = make_pipeline(
            ColumnTransformer([
                ("category", OneHotEncoder(handle_unknown="ignore"), list(CATEGORIES)),
                ("number", "passthrough", ["age", "bmi", "children"]),
            ]),
            GradientBoostingRegressor(random_state=42),
        ).fit(train[FEATURES], train.charges)
        joblib.dump(cls.model, cls.model_path)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(HERE / "predict.py"), "--model",
             str(self.model_path), *args], capture_output=True, text=True,
            cwd=self.temp.name,
        )

    def test_new_samples_dict_csv_and_cli(self):
        csv_path = HERE / "examples/new_customers.csv"
        rows = pd.read_csv(csv_path)
        expected = self.model.predict(rows[FEATURES])
        np.testing.assert_allclose(predict(SAMPLE, self.model), expected[:1])
        np.testing.assert_allclose(predict(csv_path, self.model), expected)
        for args, values in [(("--json", json.dumps(SAMPLE)), expected[:1]),
                             (("--csv", str(csv_path)), expected)]:
            result = self.cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            np.testing.assert_allclose(json.loads(result.stdout)["predicted_charges"], values)
        print("Demo predictions (USD):", expected.tolist())

    def test_normalization_and_column_order(self):
        data = dict(reversed(list(SAMPLE.items())))
        data.update(sex=" FEMALE ", age="27", bmi="23.4")
        self.assertEqual(list(validate_input(data)), FEATURES)
        np.testing.assert_allclose(predict(data, self.model), predict(SAMPLE, self.model))

    def test_invalid_inputs(self):
        cases = [[], {}, {**SAMPLE, "charges": 10},
                 {key: value for key, value in SAMPLE.items() if key != "age"}]
        for name, values in {
            "age": [-1, 2.5, True, None, float("inf"), "oops"],
            "children": [-1, 1.5, False],
            "bmi": [0, -1, float("nan"), complex(2, 3)],
            "sex": ["other", "", ["female"]],
            "smoker": ["maybe"], "region": ["unknown"],
        }.items():
            cases.extend({**SAMPLE, name: value} for value in values)
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                predict(data, self.model)

    def test_invalid_csv(self):
        path = Path(self.temp.name) / "invalid.csv"
        for content in ["", ",".join(FEATURES) + "\n",
                        "age,age\n1,2\n",
                        ",".join(FEATURES) + "\n27,female,,1,no,northeast\n"]:
            path.write_text(content)
            with self.subTest(content=content), self.assertRaises(ValueError):
                predict(path, self.model)

    def test_cli_errors(self):
        for args in [("--json", "{"), ("--json", "[]"),
                     ("--csv", str(Path(self.temp.name) / "missing.csv"))]:
            result = self.cli(*args)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "")
            self.assertIn("Lỗi:", result.stderr)
        result = self.cli("--json", json.dumps(SAMPLE), "--model", "missing.joblib")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Lỗi:", result.stderr)

    def test_invalid_model_output(self):
        class BadModel:
            def predict(self, frame):
                return [float("nan")]
        with self.assertRaises(ValueError):
            predict(SAMPLE, BadModel())


if __name__ == "__main__":
    unittest.main()
