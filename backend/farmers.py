"""Single-process CSV storage. Demo identities never access private registrations."""
import csv
from datetime import date
from pathlib import Path

from backend import config


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("Malformed CSV record")
        return rows


def load():
    path = config.FIXTURES if config.DEMO_MODE else config.PRIVATE
    rows = read_csv(path) if config.DEMO_MODE or path.exists() else []
    if config.DEMO_MODE:
        # Fail closed if someone replaces the demo CSV with private registrations.
        if len(rows) != 100 or any(
            row["farmer_id"] != f"FR{i:05}" or row["mobile"] != f"{i:010}"
            or row["name"] != f"Demo Farmer {i:03}" or row["latitude"] or row["longitude"]
            for i, row in enumerate(rows, 1)
        ):
            raise ValueError("Expected synthetic demo fixtures")
    records = {row["farmer_id"]: row for row in rows}
    if len(records) != len(rows) or len({r["mobile"] for r in rows}) != len(rows):
        raise ValueError("Duplicate farmer identity")
    return records


def register(fid, name, phone):
    if config.DEMO_MODE:
        raise RuntimeError("Private storage disabled in demo mode")
    row = dict(farmer_id=fid, name=name, mobile=phone, land_area_acres="",
               soil_type="Black Soil", district="", state="", crop="Cotton",
               crop_stage="Sowing", season="", latitude="", longitude="",
               preferred_language="en", alert_opt_in="False", last_alert_sent="",
               registration_date=date.today().isoformat())
    path = config.PRIVATE
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    return row
