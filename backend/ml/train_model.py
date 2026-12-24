"""Offline training. No provider, API or legacy artifact imports."""
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             mean_absolute_error, root_mean_squared_error)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from backend.ml.schema import (CSV, FEATURES, FORMAT, MODELS, NOMINAL, NUMERIC,
                               TASKS, digest, versions)

SEED = 42
SEVERITY = {"Low": 30, "Medium": 60, "High": 85}
COLUMNS = ("record_id farmer_id crop district soil_type crop_stage temperature_avg humidity_avg "
           "rainfall_mm pest_detected disease_detected severity_level affected_area_percent "
           "outbreak_date wind_speed crop_age_days outbreak_density_score").split()


def counts(values):
    return values.value_counts().sort_index().to_dict()


def validate(df):
    if list(df) != COLUMNS or len(df) != 100:
        raise ValueError("Expected the original 100-row historical schema")
    if df.isna().any().any() or df.astype(str).apply(lambda s: s.str.strip().eq("")).any().any():
        raise ValueError("Missing historical data")
    if not df.record_id.is_unique or df.drop(columns="record_id").duplicated().any():
        raise ValueError("Duplicate observation or record ID")
    if not df.farmer_id.str.fullmatch(r"FR[0-9]{5}").all():
        raise ValueError("Invalid farmer ID")
    pd.to_datetime(df.outbreak_date, format="%Y-%m-%d", errors="raise")
    for key, allowed in {**NOMINAL, "severity_level": list(SEVERITY)}.items():
        if not df[key].isin(allowed).all():
            raise ValueError(f"Unsupported {key}")
    bounds = {**NUMERIC, "affected_area_percent": (0, 100), "outbreak_density_score": (0, 1),
              "crop_age_days": (0, 3650)}
    for key, (low, high, *_) in bounds.items():
        if not pd.api.types.is_numeric_dtype(df[key]) or not df[key].between(low, high).all():
            raise ValueError(f"Invalid {key}")
    return {
        "rows": len(df), "missing": 0, "duplicates_excluding_record_id": 0,
        "duplicate_feature_vectors": int(df.duplicated(FEATURES).sum()),
        "ranges": {k: [float(df[k].min()), float(df[k].max())] for k in bounds},
        "distributions": {k: counts(df[k]) for k in [*NOMINAL, "pest_detected", "disease_detected", "severity_level"]},
        "farmer_count": df.farmer_id.nunique(), "rows_per_farmer": counts(df.farmer_id),
        "farmers_by_record_count": counts(df.farmer_id.value_counts()),
        "farmers_per_label": {k: df.groupby(k).farmer_id.nunique().to_dict()
                              for k in ("pest_detected", "disease_detected")},
    }


def risk_target(df):
    return (0.45 * df.severity_level.map(SEVERITY) + 0.35 * df.affected_area_percent
            + 20 * df.outbreak_density_score)


def pipeline(task):
    encoder = ColumnTransformer([
        ("weather", "passthrough", list(NUMERIC)),
        ("categories", OneHotEncoder(handle_unknown="error", sparse_output=False), list(NOMINAL)),
    ])
    if task == "risk":
        forest = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=SEED, n_jobs=1)
    else:
        forest = RandomForestClassifier(n_estimators=300, max_depth=6, class_weight="balanced",
                                        random_state=SEED, n_jobs=1)
    return Pipeline([("preprocess", encoder), ("forest", forest)])


def metrics(y, pred, labels):
    if labels is None:
        return {"mae": mean_absolute_error(y, pred), "rmse": root_mean_squared_error(y, pred)}
    report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "macro_f1": report["macro avg"]["f1-score"],
            "weighted_f1": report["weighted avg"]["f1-score"],
            "per_class": {label: report[label] for label in labels},
            "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist()}


def evaluate(df, train, test):
    a, b = df.iloc[train], df.iloc[test]
    overlap = set(a.farmer_id) & set(b.farmer_id)
    if overlap:
        raise ValueError("Farmer leakage")
    split = {"train_rows": len(a), "test_rows": len(b), "farmer_overlap": len(overlap),
             "train_farmers": sorted(a.farmer_id.unique()), "test_farmers": sorted(b.farmer_id.unique()),
             "test_records": b.record_id.tolist()}
    models = {}
    for task in TASKS:
        regression = task == "risk"
        y = risk_target(df) if regression else df[task + "_detected"]
        tr, te = y.iloc[train], y.iloc[test]
        model = pipeline(task).fit(a[FEATURES], tr)
        models[task] = model
        predictions = {"forest": model.predict(b[FEATURES])}
        if regression:
            labels = None
            predictions["median"] = np.repeat(tr.median(), len(te))
            split[task] = {}
        else:
            # Full vocabulary is used only to score the same label set in every fold.
            labels = sorted(y.unique())
            majority = tr.mode().iloc[0]
            modes = tr.groupby(a.crop).agg(lambda x: x.mode().iloc[0])
            predictions["majority"] = np.repeat(majority, len(te))
            predictions["crop_mode"] = b.crop.map(modes).fillna(majority)
            split[task] = {"labels": labels, "missing_train": sorted(set(labels) - set(tr)),
                           "missing_test": sorted(set(labels) - set(te))}
        split[task]["scores"] = {k: metrics(te, v, labels) for k, v in predictions.items()}
    return split, models


def summary(split):
    return {task: {name: {k: float(v) for k, v in scores.items() if np.isscalar(v)}
                   for name, scores in split[task]["scores"].items()} for task in TASKS}


def train(output=MODELS):
    env = versions()
    if not env["python"].startswith("3.12.") or env["scikit-learn"] != "1.4.2":
        raise RuntimeError("Use Python 3.12 and scikit-learn 1.4.2")
    data = CSV.read_bytes()
    df = pd.read_csv(BytesIO(data))
    audit = validate(df)
    audit["risk_index"] = risk_target(df).describe().to_dict()
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(outer.split(df, groups=df.farmer_id))
    subset = df.iloc[train_idx]
    folds = [evaluate(df, train_idx[i], train_idx[j])[0]
             for i, j in GroupKFold(5).split(subset, groups=subset.farmer_id)]
    holdout, models = evaluate(df, train_idx, test_idx)
    means = summary(holdout)
    summaries = [summary(f) for f in folds]
    for task, methods in means.items():
        for method, values in methods.items():
            for metric in values:
                values[metric] = float(np.mean([s[task][method][metric] for s in summaries]))
    report = {"validation": audit, "cv_folds": folds, "holdout": holdout,
              "cv_mean": means, "holdout_summary": summary(holdout)}
    meta = dict(format=FORMAT, versions=env, seed=SEED, dataset_sha256=digest(data),
                features=FEATURES, units={k: v[2] for k, v in NUMERIC.items()},
                split="GroupShuffleSplit 20% farmer_id holdout; GroupKFold(5) on training only",
                preprocessing="numeric passthrough; train-only OneHotEncoder(handle_unknown=error)",
                parameters={t: m["forest"].get_params() for t, m in models.items()},
                holdout=summary(holdout), cv_mean=means, train_rows=len(train_idx),
                test_rows=len(test_idx), risk="raw derived index, no weather blend")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        bundle = staging / "forest.joblib"
        joblib.dump(models, bundle, compress=3)
        # Joblib can serialize equivalent trees into different byte streams.
        # Identify the training recipe separately from integrity of this file.
        meta["source_sha256"] = {p.name: digest(p.read_bytes()) for p in
                                 (Path(__file__), Path(__file__).with_name("schema.py"))}
        meta["version"] = "rf-" + digest(json.dumps(meta, sort_keys=True).encode())[:12]
        meta["bundle_sha256"] = digest(bundle.read_bytes())
        report["version"] = meta["version"]
        report["dataset_sha256"] = meta["dataset_sha256"]
        for name, obj in [("evaluation.json", report), ("model_meta.json", meta)]:
            (staging / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
        # Publish the manifest last. Mixed generations fail checksum validation.
        for name in ("forest.joblib", "evaluation.json", "model_meta.json"):
            (staging / name).replace(output / name)
    return meta


if __name__ == "__main__":
    result = train()
    print(json.dumps({k: result[k] for k in ("version", "holdout", "cv_mean")}, indent=2))
