# KrishiRakshak

Phase 3 is a local FastAPI preview with the original multilingual HTML interface. The default demo uses synthetic identities, fixed sample weather and locally trained Random Forest pipelines. It sends no messages and needs no provider credentials. Do not use it for farm decisions or expose it to the internet.

## Implemented vs Planned

**Implemented through Phase 3**

- Synthetic demo accounts, OTP verification, expiring sessions and farmer-specific access checks.
- Offline Random Forest training, farmer-grouped evaluation and authenticated inference for pest and disease candidates and a derived risk index.
- English, Hindi and Marathi dashboard with sample weather and crop-specific treatment references.
- Local TreeSHAP explanations for the risk index and both top-ranked candidates, available in English, Hindi and Marathi.

**Planned for future development**

- Limited crop disease image classification using MobileNetV3 and PyTorch transfer learning.

Image classification is outside this release.

## Local files required before startup

**A fresh clone cannot start the API on its own.** Redistribution rights for the historical and treatment datasets are unconfirmed. Both CSVs, the trained models, metadata and evaluation reports stay local pending permission. Use only copies you are authorized to use. The synthetic farmer fixture is included in Git.

Place the following files at these paths relative to the repository root. FastAPI reads both at startup, even in demo mode.

| Local file | Purpose |
|---|---|
| `datasets/historic_pest_disease_100_multilang_ready.csv` | Farmer history, training, evaluation and dataset fingerprint verification |
| `datasets/organic_bio_treatment_100_multilang.csv` | Treatment reference lookup |

Then [train locally](#reproduce-the-models) or provision a trusted matching set of outputs. Inference requires `backend/models/forest.joblib` and `backend/models/model_meta.json` from the same build and the original historical CSV. The full test suite also needs `backend/models/evaluation.json`. Training generates all three files from the historical CSV alone. The local `MODEL_CARD.md` is optional documentation.

## Reproduce the SHAP explanations

Use the trusted local Phase 2 bundle and matching files listed above. There is no need to retrain for Phase 3. In the existing Python 3.12 virtual environment install the pinned SHAP package with the existing scientific versions held fixed.

```sh
.venv/bin/python -m pip install "shap==0.49.1" "numpy==1.26.4" "pandas==2.2.2" "scikit-learn==1.4.2" "scipy==1.17.1" "joblib==1.4.2"
.venv/bin/python -m pip check
DEMO_MODE=true .venv/bin/python -B -m unittest -v test_explain test_api test_fast2sms
```

Follow the demo login below and expand **Why this prediction?** under the candidate cards. Switch languages to read the same explanation in Hindi or Marathi. For a scripted check, run the dashboard test under [Offline checks](#offline-checks). The authenticated POST /api/predict response includes `prediction.explanations` with `risk`, `pest` and `disease` entries. No additional endpoint, provider or external explanation service is involved.

### How to read the table

Start at each column’s model baseline and add its seven signed values to reach the final output. The baseline comes from the forest’s weighted tree paths. It is neither a healthy reference farm nor an observed regional average.

- The risk column uses the raw regression index and index-point contributions. There is no weather blend.
- The other columns explain the top pest and disease candidates. The API returns class scores and their contributions as fractions. The dashboard multiplies both by 100, showing scores as percentages and changes as percentage points.
- Positive values raise the model output relative to its baseline. Negative values lower it. Rounding occurs only for display and the original prediction fields. A small difference between the visible sum and the final score can result from rounding.

### Implementation and limits

`backend/ml/explain.py` uses SHAP TreeExplainer with tree-path-dependent perturbation and raw forest outputs. Each fitted pipeline transforms the same request used for prediction. The explainer reads its forest without fitting or sampling extra data. A process-local cache holds up to three explainers keyed by the fitted estimator. The first request can be slower. Individual farmer explanations are not cached.

For these scikit-learn classifiers, raw forest outputs are the class scores from predict_proba. The winning label is looked up in the estimator’s own classes_ array to select both the SHAP output slice and matching expected value. The regressor has one output. The fitted column transformer identifies four numeric positions and the one-hot encoder supplies the widths of crop, soil and stage. All signed contributions within each category group are summed, including those for inactive levels.

Every available entry returns its candidate (null for regression), unit, baseline, seven contributions and unrounded output. The server checks that the baseline plus contributions matches the unrounded prediction within **1e-6 absolute tolerance** in native units, with zero relative tolerance. A missing dependency, incompatible output shape or failed check returns an unavailable status for the affected explanation. Valid scores remain visible.

SHAP describes the model’s calculation for these inputs. It cannot establish agricultural cause and effect, confirm a diagnosis or convert the risk index into a probability. Correlated features and sparse outbreak data can affect the allocation of contributions. Explanations do not change the predictions or establish improved accuracy.

## Run the safe demo

From the repository root on macOS or Linux, with the Python 3.12 virtual environment and requirements already installed, run

```sh
DEMO_MODE=true UVICORN_PORT=8012 .venv/bin/python -B -m uvicorn backend.main:app --host 127.0.0.1 --no-access-log
```

1. Open [the local app](http://127.0.0.1:8012/) and choose Login. Serve the pages through FastAPI, not a separate file server.
2. Keep the prefilled synthetic number `0000000001` and request the code once.
3. Enter the six sample digits shown on the page (`000001` for this fixture). No SMS is sent. The dashboard loads `FR00001`.
4. To try another fixture, log out first. For example, `0000000002` maps to `FR00002`. The sample code is the last six digits. Only the signed-in farmer's data is accessible.

The demo accepts only the bundled 100 fixtures and disables registration. OTP challenges expire after five minutes with five guesses and a 30-second resend interval. A single process permits 20 requests per minute across users. Sessions expire after 30 minutes. Restarting the server clears sessions and challenges. Use one worker and one browser origin. Keep access logs off because farmer IDs occur in request paths.

## Credentials and privacy

**Manually revoke or rotate all previously embedded Fast2SMS and OpenWeatherMap credentials in the provider consoles.** Removing them from files does not invalidate copies. Retire any previously shared application secrets. The new opaque session tokens need no static application secret.

No .env file is required. The backend reads an optional ignored .env with python-dotenv. Process variables take precedence. Only explicit `DEMO_MODE=false` enables provider mode. Do not enable it for a demonstration or automated test. It may incur SMS charges and transmit a mobile number or coordinates. In provider mode the app uses secure random OTPs, requires provider configuration and never accepts the sample accounts. An accepted provider request does not establish delivery.

Private registration in provider mode requires OTP verification before saving to runtime/farmers.csv. New private IDs must be FR00101 or higher. The registration form has no coordinates, so live weather remains unavailable until valid coordinates are provisioned privately. No sample weather substitutes for a live failure. Private CSV data is unencrypted. Keep runtime/ and private/ out of Git, restrict local permissions and never serve the repository root.

Only frontend/ is served. The browser uses the same origin, HttpOnly SameSite=Strict cookies and local fallback fonts. The local HTTP configuration, in-memory limits and single-process CSV writer are unsuitable for public deployment.

## Data notes

- datasets/agristack_dummy_100_farmers_multilang_with_names.csv contains 100 synthetic fixtures. The original sequential IDs, crop, soil, stage, season and language fields are retained. Names, ten-digit non-dialable identifiers, area and region labels are generated from row numbers. Coordinates and dates are empty. Alert consent defaults to false. Two extra rows and a malformed trailing row of uncertain provenance were excluded.
- datasets/historic_pest_disease_100_multilang_ready.csv is the unchanged project dataset of 100 observations across 66 IDs. Collection methodology, licensing and independent validation are unconfirmed. IDs are sample join keys. Before sanitization, 89 crop, 92 district and 81 soil comparisons disagreed across matching IDs. Do not infer stable farm identity from these joins. No historical examples were generated or corrected.
- datasets/organic_bio_treatment_100_multilang.csv contains the original 100 reference entries. Only 48 historical rows have a matching crop and at least one matching pest or disease. These are unverified educational examples. Confirm data rights before distribution.

## Reproduce the models

Use the existing Python 3.12.16 environment with scikit-learn 1.4.2, NumPy 1.26.4, pandas 2.2.2, SciPy 1.17.1 and Joblib 1.4.2. From the repository root, run

```sh
.venv/bin/python -B -m backend.ml.train_model
```

Training reads the historical CSV only. It replaces the local three-pipeline bundle and JSON reports in backend/models/. Run offline before starting the API. No credentials or old artifacts are needed.

- `backend/models/model_meta.json` records the data and source fingerprints, versions, seed, forest parameters, feature order and metrics. Model version identifies the reproducible recipe and metrics. Each Joblib file has its own checksum because serialization bytes may differ.
- `backend/models/evaluation.json` includes validation, farmer memberships, held-out record IDs, missing labels per partition, class-specific precision, recall, F1 and support, and confusion matrices for every classifier and baseline. Rows are actual and columns predicted in the listed label order.

Only load trusted local artifacts. A matching checksum detects accidental changes but cannot authenticate a replaced manifest. The loader checks the dataset, feature order, library versions and bundle checksum before deserialization. The API reports 503 for unavailable or incompatible models. Legacy pickle files are outside the serving directory.

## Verify inference

After login the dashboard requests the signed-in profile, weather and POST /api/predict using the same-origin session cookie. The default example uses Cotton, Laterite, Harvesting, 29 °C, 72% humidity, 4 mm rainfall and 12 km/h wind. Check Settings for the model version and held-out scores. Language changes reuse the same response. Only matching crop and candidate reference rows are displayed. No prediction triggers messaging.

The historical records cover outbreaks only. There is no healthy class. Candidate scores cannot confirm a diagnosis, and the derived risk index is not an outbreak probability. Treatment references require expert review.

The endpoint requires farmer_id and four JSON numbers named temperature (°C), humidity (%), rainfall (mm) and wind_speed (km/h). The dashboard explicitly sends a units map. If omitted the same fixed units apply. The crop, soil_type and crop_stage fields default to the authorized profile when omitted. Explicit nulls, unsupported categories, nonfinite values and incompatible units are rejected. GET /api/ml/status returns active model metadata.

Public SMS sending and retraining routes are removed. The scheduler is disabled. Demo startup never retrains models. The offline training command replaces the local model outputs. The reproducibility test trains a separate copy in a temporary directory and leaves the local outputs unchanged.

Before introducing uploads, remediate python-multipart 0.0.9 ([CVE-2024-53981](https://github.com/advisories/GHSA-59g5-xgcq-4qw3), affected below 0.0.18), review the FastAPI/Starlette and requests pins, scan and lock the full dependency tree, and test upload limits. No dependencies were upgraded during this phase.

## Offline checks

```sh
DEMO_MODE=true .venv/bin/python -B -m unittest -v
.venv/bin/python -B check_db.py
```

API tests use in-process HTTPX ASGI transport and intercepted provider requests. The full suite includes fitting a separate two-class test forest and repeating training into a temporary directory to compare metrics, predictions and probabilities with the existing bundle. The focused Phase 3 command above avoids all model fitting. No scheduler runs.

With the demo running, a separate optional integration check uses Node 20+ and no npm packages. Run `node test_dashboard.mjs 8012`. It signs in as the first sample account, executes dashboard scripts with a minimal DOM against real loopback HTTP endpoints, checks signed SHAP values, units and language switching, then simulates explanation and model failures. Wait 30 seconds between code requests for this account. This test does not check visual layout.
