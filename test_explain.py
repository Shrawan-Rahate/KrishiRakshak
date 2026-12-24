"""Verify local explanations against the trusted, pre-existing Phase 2 bundle."""
from math import fsum
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import shap

from backend.ml import explain, predict
from backend.ml.schema import FEATURES, NOMINAL

SAMPLE = dict(temperature_avg=29, humidity_avg=72, rainfall_mm=4, wind_speed=12,
              crop="Cotton", soil_type="Laterite", crop_stage="Harvesting")


class ExplanationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models, _ = predict.load_bundle()

    def test_direct_tree_shap_and_grouping(self):
        # Independently derive groups by transformed feature names, including zero-valued levels.
        frame = pd.DataFrame([SAMPLE])
        result = predict.predict(SAMPLE)
        for task, pipeline in self.models.items():
            with self.subTest(task=task):
                item = result["explanations"][task]
                self.assertEqual(item["status"], "available")
                prep = pipeline["preprocess"]
                x = prep.transform(frame)
                ref = shap.TreeExplainer(pipeline["forest"], feature_perturbation="tree_path_dependent")
                values = ref.shap_values(x)[0]
                bases = np.atleast_1d(ref.expected_value)
                if task == "risk":
                    baseline = bases[0]
                    self.assertIsNone(item["candidate"])
                    self.assertEqual(item["unit"], "risk_index_points")
                else:
                    idx = list(pipeline.classes_).index(result[task + "s"][0]["name"])
                    self.assertEqual(item["candidate"], pipeline.classes_[idx])
                    self.assertEqual(item["unit"], "class_score_fraction")
                    values, baseline = values[:, idx], bases[idx]
                self.assertAlmostEqual(item["baseline"], baseline, places=12)
                self.assertEqual(list(item["contributions"]), FEATURES)
                names = [key.split("__", 1)[1] for key in prep.get_feature_names_out()]
                for key in FEATURES:
                    # "crop_" is also a prefix of "crop_stage_". Match complete level names.
                    levels = {f"{key}_{v}" for v in NOMINAL[key]} if key in NOMINAL else {key}
                    total = fsum(v for name, v in zip(names, values, strict=True) if name in levels)
                    self.assertAlmostEqual(item["contributions"][key], total, places=12)

    def test_multiple_classes_and_additivity(self):
        seen = {"pest": set(), "disease": set()}
        for crop in ("Tomato", "Rice", "Maize", "Cotton", "Wheat"):
            inputs = dict(SAMPLE, crop=crop)
            frame = pd.DataFrame([inputs])
            result = predict.predict(inputs)
            for task, pipeline in self.models.items():
                with self.subTest(task=task, crop=crop):
                    item = result["explanations"][task]
                    self.assertEqual(item["status"], "available")
                    if task == "risk":
                        actual = pipeline.predict(frame)[0]
                        self.assertEqual(round(float(actual), 2), result["risk_index"])
                    else:
                        scores = pipeline.predict_proba(frame)[0]
                        idx = np.argmax(scores)
                        seen[task].add(idx)
                        self.assertEqual(item["candidate"], pipeline.classes_[idx])
                        self.assertEqual(item["candidate"], result[task + "s"][0]["name"])
                        actual = scores[idx]
                    self.assertEqual(item["output"], actual)
                    reconstructed = item["baseline"] + fsum(item["contributions"].values())
                    self.assertLessEqual(abs(reconstructed - actual), 1e-6)
        for indices in seen.values():
            self.assertGreater(len(indices), 1)

    def test_cache_and_determinism(self):
        explain._explainer.cache_clear()
        first = predict.predict(SAMPLE)
        second = predict.predict(SAMPLE)
        self.assertEqual(first, second)
        self.assertEqual(explain._explainer.cache_info().hits, 3)
        self.assertEqual(explain._explainer.cache_info().misses, 3)

    def test_wrong_output_rejected(self):
        frame = pd.DataFrame([SAMPLE])
        forest = self.models["risk"]
        actual = float(forest.predict(frame)[0])
        with self.assertRaisesRegex(ValueError, "reconstruction"):
            explain.explain_one(forest, frame, actual + 0.01)

    def test_partial_failure_isolated(self):
        expected = predict.predict(SAMPLE)
        real = explain._explainer

        def fail_one(forest):
            if forest is self.models["pest"]["forest"]:
                raise RuntimeError("Private failure details")
            return real(forest)

        with patch.object(explain, "_explainer", side_effect=fail_one):
            actual = predict.predict(SAMPLE)
        expected["explanations"]["pest"] = {"status": "unavailable"}
        self.assertEqual(actual, expected)
        self.assertEqual(actual["explanations"]["risk"]["status"], "available")
