"""Local configuration. Only an explicit false enables provider mode."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", interpolate=False)
DEMO_MODE = os.getenv("DEMO_MODE", "true").strip().lower() != "false"
SMS_KEY = os.getenv("FAST2SMS_KEY", "") if not DEMO_MODE else ""
WEATHER_KEY = os.getenv("OPENWEATHER_KEY", "") if not DEMO_MODE else ""
DATA = ROOT / "datasets"
FIXTURES = DATA / "agristack_dummy_100_farmers_multilang_with_names.csv"
PRIVATE = ROOT / "runtime" / "farmers.csv"
PORT = int(os.getenv("UVICORN_PORT", "8000"))
ORIGINS = [f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"]
