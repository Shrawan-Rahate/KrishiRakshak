"""Feature contract shared by training and inference."""
import hashlib
import platform
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "datasets/historic_pest_disease_100_multilang_ready.csv"
MODELS = ROOT / "backend/models"
NUMERIC = {
    "temperature_avg": (-60, 65, "°C"),
    "humidity_avg": (0, 100, "%"),
    "rainfall_mm": (0, 3000, "mm"),
    "wind_speed": (0, 500, "km/h"),
}
NOMINAL = {
    "crop": ["Cotton", "Groundnut", "Maize", "Rice", "Soybean", "Sugarcane", "Tomato", "Wheat"],
    "soil_type": ["Alluvial", "Black Soil", "Laterite", "Loamy", "Red Soil", "Sandy"],
    "crop_stage": ["Flowering", "Harvesting", "Maturity", "Sowing", "Vegetative"],
}
FEATURES = [*NUMERIC, *NOMINAL]
TASKS = ["pest", "disease", "risk"]
FORMAT = "rf-pipeline-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def versions():
    return {"python": platform.python_version(), **{
        name: version(name) for name in ("scikit-learn", "numpy", "pandas", "scipy", "joblib")
    }}
