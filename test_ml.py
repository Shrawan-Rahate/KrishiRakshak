"""Offline, including a full repeat of training in an isolated directory."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backend.ml import predict, train_model
from backend.ml.schema import CSV, FEATURES, MODELS


class ForestTests(unittest.TestCase):
    def test_repeat_training(self):
        expected = json.loads((MODELS / "evaluation.json").read_text())
        with TemporaryDirectory() as tmp, patch("requests.sessions.Session.request", side_effect=AssertionError):
            directory = Path(tmp)
            meta = train_model.train(directory)
            actual = json.loads((directory / "evaluation.json").read_text())
            self.assertEqual(actual["holdout"], expected["holdout"])
            self.assertEqual(actual["cv_folds"], expected["cv_folds"])
            self.assertEqual(meta["version"], expected["version"])
            original, _ = predict.load_bundle()
            repeat, _ = predict.load_bundle(directory)
            frame = pd.read_csv(CSV)[FEATURES]
            for task in original:
                np.testing.assert_array_equal(original[task].predict(frame), repeat[task].predict(frame))
                if task != "risk":
                    np.testing.assert_array_equal(original[task].predict_proba(frame), repeat[task].predict_proba(frame))

    def test_splits(self):
        data = json.loads((MODELS / "evaluation.json").read_text())
        holdout = data["holdout"]
        seen = set()
        for fold in data["cv_folds"]:
            self.assertFalse(seen.intersection(fold["test_farmers"]))
            seen.update(fold["test_farmers"])
            self.assertEqual(set(fold["test_farmers"] + fold["train_farmers"]), set(holdout["train_farmers"]))
        self.assertEqual(seen, set(holdout["train_farmers"]))
        for split in [holdout, *data["cv_folds"]]:
            self.assertFalse(set(split["train_farmers"]).intersection(split["test_farmers"]))
            for task in ("pest", "disease"):
                for scores in split[task]["scores"].values():
                    self.assertEqual(np.sum(scores["confusion_matrix"]), split["test_rows"])
        self.assertTrue(any("Pink Bollworm" in f["pest"]["missing_train"] for f in data["cv_folds"]))

    def test_validation(self):
        df = pd.read_csv(CSV)
        for bad in [df.drop(columns="crop"), df.assign(crop="unknown"), df.assign(wind_speed=-1),
                    df.assign(humidity_avg=np.nan), df.assign(record_id="duplicate")]:
            with self.assertRaises(ValueError):
                train_model.validate(bad)
        frame = df[FEATURES].iloc[:1].copy()
        frame["crop"] = "unknown"
        with self.assertRaises(ValueError):
            predict.load_bundle()[0]["pest"].predict(frame)

    def test_corrupt_or_incompatible_never_deserialized(self):
        with TemporaryDirectory() as tmp, patch("joblib.load") as load:
            root = Path(tmp)
            meta = json.loads((MODELS / "model_meta.json").read_text())
            (root / "forest.joblib").write_bytes(b"invalid")
            for field in ("checksum", "version"):
                if field == "version":
                    meta["versions"]["scikit-learn"] = "1.6.1"
                    (root / "forest.joblib").write_bytes((MODELS / "forest.joblib").read_bytes())
                (root / "model_meta.json").write_text(json.dumps(meta))
                with self.assertRaises(predict.ModelUnavailable):
                    predict.load_bundle(root)
            load.assert_not_called()

    def test_learned_class_mapping(self):
        df = pd.read_csv(CSV)
        subset = df[df.pest_detected.isin(["Whitefly", "Aphids"])]
        model = train_model.pipeline("pest").fit(subset[FEATURES], subset.pest_detected)
        sample = df.iloc[:1][FEATURES]
        scores = model.predict_proba(sample)[0]
        expected = {name: round(float(p), 6) for name, p in zip(model.classes_, scores) if p > 0}
        actual = predict.candidates(model, sample)
        self.assertEqual({r["name"]: r["probability"] for r in actual}, expected)
        self.assertEqual(actual[0]["name"], model.predict(sample)[0])
