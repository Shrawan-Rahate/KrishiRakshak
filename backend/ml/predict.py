"""Read only the locally generated Phase 2 bundle. No training or provider imports."""
import json
from functools import lru_cache
from io import BytesIO

import joblib
import numpy as np
import pandas as pd

from backend.ml.explain import explain
from backend.ml.schema import CSV, FEATURES, FORMAT, MODELS, NOMINAL, NUMERIC, TASKS, digest, versions


class ModelUnavailable(Exception):
    pass


@lru_cache(maxsize=1)
def _deserialize(data):
    models = joblib.load(BytesIO(data))
    if set(models) != set(TASKS) or any(list(m.feature_names_in_) != FEATURES for m in models.values()):
        raise ModelUnavailable()
    return models


def load_bundle(directory=MODELS):
    # Only trusted local files. A checksum detects drift, not malicious replacement.
    try:
        meta = json.loads((directory / "model_meta.json").read_text())
        if (meta["format"] != FORMAT or meta["versions"] != versions()
                or meta["features"] != FEATURES or meta["dataset_sha256"] != digest(CSV.read_bytes())):
            raise ModelUnavailable()
        public_meta(meta)
        for task in ("pest", "disease"):
            if not 0 <= meta["holdout"][task]["forest"]["accuracy"] <= 1:
                raise ModelUnavailable()
        data = (directory / "forest.joblib").read_bytes()
        if digest(data) != meta["bundle_sha256"]:
            raise ModelUnavailable()
        return _deserialize(data), meta
    except Exception as exc:
        raise ModelUnavailable() from exc


def public_meta(meta):
    return {k: meta[k] for k in ("version", "train_rows", "test_rows", "holdout", "units", "risk")}


def candidates(model, frame, scores=None):
    if scores is None:
        scores = model.predict_proba(frame)[0]
    return [{"name": str(model.classes_[i]), "probability": round(float(scores[i]), 6)}
            for i in np.argsort(-scores, kind="stable")[:3] if scores[i] > 0]


def predict(values):
    for key, allowed in NOMINAL.items():
        if values.get(key) not in allowed:
            raise ValueError(f"Unsupported {key}")
    for key, (low, high, unit) in NUMERIC.items():
        value = values.get(key)
        if type(value) not in (float, int) or not low <= value <= high:
            raise ValueError(f"Invalid {key} ({unit})")
    models, meta = load_bundle()
    frame = pd.DataFrame([values], columns=FEATURES)
    try:
        risk = float(models["risk"].predict(frame)[0])
        result = {"risk_index": round(risk, 2), "model": public_meta(meta)}
        outputs = {"risk": (risk, None)}
        for task in ("pest", "disease"):
            model = models[task]
            scores = model.predict_proba(frame)[0]
            ranked = candidates(model, frame, scores)
            result[task + "s"] = ranked
            outputs[task] = (float(scores.max()), ranked[0]["name"])
    except Exception as exc:
        raise ModelUnavailable() from exc
    result["explanations"] = explain(models, frame, outputs)
    return result
