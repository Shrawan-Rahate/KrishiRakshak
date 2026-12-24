"""Local TreeSHAP for the three fitted Phase 2 pipelines. No training data needed."""
from functools import lru_cache
from math import fsum, isclose, isfinite

import numpy as np

from backend.ml.schema import FEATURES, NOMINAL, NUMERIC

ATOL = 1e-6


@lru_cache(maxsize=3)
def _explainer(forest):
    # Cache by fitted estimator identity. A reloaded forest gets a new explainer.
    # Keep import failures inside the optional explanation path.
    from shap import TreeExplainer
    return TreeExplainer(forest, feature_perturbation="tree_path_dependent", model_output="raw")


def group_contributions(preprocess, vector):
    """Sum signed values for every encoded level, including inactive levels."""
    columns = {name: list(keys) for name, _, keys in preprocess.transformers_}
    encoder = preprocess.named_transformers_["categories"]
    if (columns["weather"] != list(NUMERIC) or columns["categories"] != list(NOMINAL)
            or encoder.drop is not None or encoder.min_frequency is not None
            or encoder.max_categories is not None):
        raise ValueError("Unexpected encoder layout")
    indices = preprocess.output_indices_
    numeric = vector[indices["weather"]]
    categorical = vector[indices["categories"]]
    grouped = dict(zip(columns["weather"], map(float, numeric), strict=True))
    offset = 0
    for name, levels in zip(columns["categories"], encoder.categories_, strict=True):
        end = offset + len(levels)
        grouped[name] = fsum(categorical[offset:end])
        offset = end
    if offset != len(categorical) or len(vector) != offset + len(numeric) or list(grouped) != FEATURES:
        raise ValueError("Unexpected transformed feature count")
    return grouped


def explain_one(pipeline, frame, output, candidate=None):
    preprocess, forest = pipeline["preprocess"], pipeline["forest"]
    # sklearn forests convert inputs to float32 before traversing their trees.
    x = np.asarray(preprocess.transform(frame), dtype=np.float32)
    explainer = _explainer(forest)
    values = np.asarray(explainer.shap_values(x, check_additivity=True))
    bases = np.asarray(explainer.expected_value).reshape(-1)
    if candidate is None:
        if values.shape != x.shape or bases.size != 1:
            raise ValueError("Unexpected regression SHAP shape")
        vector, baseline = values[0], float(bases[0])
    else:
        classes = list(forest.classes_)
        if values.shape != (*x.shape, len(classes)) or bases.size != len(classes):
            raise ValueError("Unexpected classifier SHAP shape")
        index = classes.index(candidate)
        vector, baseline = values[0, :, index], float(bases[index])

    grouped = group_contributions(preprocess, vector)
    reconstructed = fsum([baseline, *grouped.values()])
    if not isfinite(output) or not isclose(reconstructed, output, abs_tol=ATOL, rel_tol=0):
        raise ValueError("SHAP reconstruction failed")
    return {"status": "available", "candidate": candidate,
            "unit": "risk_index_points" if candidate is None else "class_score_fraction",
            "baseline": baseline, "output": output, "contributions": grouped}


def explain(models, frame, outputs):
    results = {}
    for task, (output, candidate) in outputs.items():
        try:
            results[task] = explain_one(models[task], frame, output, candidate)
        except Exception:
            # A failed attribution must not suppress the prediction or expose internals.
            results[task] = {"status": "unavailable"}
    return results
