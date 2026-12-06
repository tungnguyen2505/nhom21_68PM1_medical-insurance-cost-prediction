"""Regression tests for the persisted demo model, its CLI and the age scenario."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from train_model import MODEL_PATH

HERE = Path(__file__).resolve().parent


class DemoTests(unittest.TestCase):
    def test_age_groups_in_shipped_model(self):
        ages = [18, 24, 25, 34, 35, 44, 45, 54, 55, 64]
        expected = ["18-24", "25-34", "35-44", "45-54", "55+"]
        model = joblib.load(MODEL_PATH)["model"]
        frame = pd.DataFrame({"age": ages, "bmi": 25.0, "smoker": "no"})
        groups = model.named_steps["features"].transform(frame)["age_group"]
        self.assertEqual(groups.tolist(), [label for label in expected for _ in range(2)])
        encoded = model.named_steps["prep"].get_feature_names_out()
        for label in expected[1:]:  # The encoder drops the first category.
            self.assertIn(f"cat__age_group_{label}", encoded)

    def test_json_before_and_after_automatic_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "data").mkdir()
            for name in ("demo_predict.py", "model_utils.py", "train_model.py", "data/insurance.csv"):
                shutil.copyfile(HERE / name, root / name)
            command = [sys.executable, "-X", "utf8", "demo_predict.py", "--json"]
            first, second = [
                subprocess.run(command, cwd=root, capture_output=True, encoding="utf-8", check=True)
                for _ in range(2)
            ]
            self.assertIn("huấn luyện", first.stderr)
            self.assertEqual(json.loads(first.stdout), json.loads(second.stdout))
            self.assertGreater(json.loads(first.stdout)["prediction_usd"], 0)

    def test_age_scenario_at_upper_limit(self):
        app = AppTest.from_file(str(HERE / "app.py"), default_timeout=30).run()
        for age, increase in ((59, 5), (60, 4), (63, 1), (64, 0)):
            with self.subTest(age=age):
                app.slider(key="age").set_value(age)
                app.button[0].click().run()
                self.assertFalse(list(app.exception))
                labels = [m.label for m in app.metric if m.label.startswith("Nếu thêm")]
                self.assertEqual(labels, [f"Nếu thêm {increase} tuổi"] if increase else [])
                if not increase:
                    self.assertTrue(any("giới hạn 64 tuổi" in c.value for c in app.caption))


if __name__ == "__main__":
    unittest.main()
