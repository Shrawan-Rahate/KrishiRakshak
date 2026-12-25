"""KrishiRakshak local, single-worker application."""
import re
import secrets
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend import config, farmers, providers
from backend.ml import predict as ml
from backend.ml.schema import NUMERIC

app = FastAPI(title="KrishiRakshak local demo", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(CORSMiddleware, allow_origins=config.ORIGINS, allow_credentials=True,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
records = farmers.load()
history = farmers.read_csv(config.DATA / "historic_pest_disease_100_multilang_ready.csv")
treatments = farmers.read_csv(config.DATA / "organic_bio_treatment_100_multilang.csv")
lock = Lock()
OTP_TTL, COOLDOWN, MAX_ATTEMPTS, SESSION_TTL = 300, 30, 5, 1800
COOKIE = "kr_session"


@dataclass
class Challenge:
    code: str
    created: float
    registration: tuple[str, str] | None = None
    attempts: int = 0
    ready: bool = False


challenges: dict[str, Challenge] = {}
sessions: dict[str, tuple[str, float]] = {}
recent_sends = deque()


@app.middleware("http")
async def local_only(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and origin not in config.ORIGINS:
        return Response(status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "connect-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'"
    )
    return response


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    return JSONResponse({"detail": "Invalid request fields"}, status_code=422)


class Phone(BaseModel):
    phone: str = Field(pattern=r"^[0-9]{10}$")


class Verify(Phone):
    otp: str = Field(pattern=r"^[0-9]{6}$")


class Registration(Phone):
    farmer_id: str = Field(pattern=r"^FR[0-9]{5}$")
    name: str = Field(min_length=1, max_length=64)


def prune(now):
    for phone, item in list(challenges.items()):
        if now >= item.created + OTP_TTL:
            del challenges[phone]
    for token, (_, expires) in list(sessions.items()):
        if now >= expires:
            del sessions[token]
    while recent_sends and now - recent_sends[0] >= 60:
        recent_sends.popleft()


def identity(phone):
    return next((fid for fid, row in records.items() if row["mobile"] == phone), None)


def issue(phone, registration=None):
    if not config.DEMO_MODE and not re.fullmatch(r"[6-9][0-9]{9}", phone):
        raise HTTPException(400, "Invalid mobile number")
    with lock:
        now = time.monotonic()
        prune(now)
        previous = challenges.get(phone)
        if (previous and now - previous.created < COOLDOWN) or len(recent_sends) >= 20:
            raise HTTPException(429, "Please wait before requesting another code")
        if registration:
            if registration[0] in records or identity(phone):
                raise HTTPException(409, "Registration unavailable")
        elif not identity(phone):
            if not previous or not previous.registration:
                raise HTTPException(400, "Use a registered account")
            registration = previous.registration
        if config.DEMO_MODE:
            code = phone[-6:]
        else:
            code = f"{secrets.randbelow(1_000_000):06d}"
        item = Challenge(code, now, registration)
        challenges[phone] = item
        recent_sends.append(now)
    delivery = providers.send_otp(phone, code)
    with lock:
        item.ready = True
    return {"success": True, "delivery": delivery, "expires_in": OTP_TTL}


@app.post("/api/auth/send-otp")
def send_otp(req: Phone):
    return issue(req.phone)


@app.post("/api/auth/register")
def register(req: Registration):
    if config.DEMO_MODE:
        raise HTTPException(403, "Demo uses synthetic profiles only")
    name = req.name.strip()
    if not name or not name[0].isalpha() or not all(
        c.isalpha() or unicodedata.category(c).startswith("M") or c in " .'-" for c in name
    ):
        raise HTTPException(400, "Invalid name")
    # Reserve public fixture IDs so private accounts cannot inherit sample history.
    if int(req.farmer_id[2:]) <= 100:
        raise HTTPException(400, "Reserved farmer ID")
    return issue(req.phone, (req.farmer_id, name))


@app.post("/api/auth/verify-otp")
def verify(req: Verify, response: Response):
    with lock:
        now = time.monotonic()
        prune(now)
        item = challenges.get(req.phone)
        if not item or not item.ready:
            raise HTTPException(400, "Code unavailable or expired")
        if item.attempts >= MAX_ATTEMPTS:
            raise HTTPException(429, "Request a new code")
        if not secrets.compare_digest(item.code, req.otp):
            item.attempts += 1
            raise HTTPException(400, "Incorrect code")
        # Retain the cooldown after successful verification, but consume the code.
        item.ready = False
        if item.registration:
            fid, name = item.registration
            if fid in records or identity(req.phone):
                raise HTTPException(409, "Registration unavailable")
            records[fid] = farmers.register(fid, name, req.phone)
            item.registration = None
        fid = identity(req.phone)
        token = secrets.token_urlsafe(32)
        sessions[token] = (fid, now + SESSION_TTL)
    response.set_cookie(COOKIE, token, httponly=True, samesite="strict", max_age=SESSION_TTL)
    return {"success": True, "farmer_id": fid}


def current(request: Request):
    with lock:
        prune(time.monotonic())
        session = sessions.get(request.cookies.get(COOKIE))
        if not session:
            raise HTTPException(401, "Please sign in")
        return session[0]


def owner(farmer_id: str, fid: str = Depends(current)):
    if farmer_id != fid:
        raise HTTPException(403, "Access denied")
    return fid


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    with lock:
        sessions.pop(request.cookies.get(COOKIE), None)
    response.delete_cookie(COOKIE)
    return {"success": True}


@app.get("/api/auth/me")
def me(fid: str = Depends(current)):
    return {"farmer_id": fid}


@app.get("/api/farmer/{farmer_id}")
def profile(fid: str = Depends(owner)):
    row = records[fid]
    fields = ("farmer_id", "name", "crop", "district", "state", "soil_type", "crop_stage",
              "land_area_acres", "season", "preferred_language")
    return {"success": True, "farmer": {k: row[k] for k in fields} |
            {"mobile": "••••••" + row["mobile"][-4:]}}


@app.get("/api/farmer/{farmer_id}/history")
def farmer_history(fid: str = Depends(owner)):
    rows = [r for r in history if config.DEMO_MODE and r["farmer_id"] == fid]
    return {"success": True, "records": rows, "count": len(rows)}


@app.get("/api/alerts/{farmer_id}")
def alerts(fid: str = Depends(owner)):
    return {"success": True, "alerts": [], "delivery": "disabled"}


@app.get("/api/weather")
def weather(fid: str = Depends(current)):
    return {"success": True, "weather": providers.weather(records[fid])}


@app.get("/api/treatments")
def treatment_lookup(crop: str, pest: str = "", disease: str = ""):
    targets = {s.casefold() for s in (pest, disease) if s}
    rows = [r for r in treatments if r["crop"].casefold() == crop.casefold()
            and r["pest_or_disease"].casefold() in targets]
    return {"success": True, "treatments": rows[:4]}


def measurement(feature):
    low, high, unit = NUMERIC[feature]
    return Field(ge=low, le=high, strict=True, allow_inf_nan=False, description=unit)


class Prediction(BaseModel, extra="forbid"):
    farmer_id: str
    temperature: float = measurement("temperature_avg")
    humidity: float = measurement("humidity_avg")
    rainfall: float = measurement("rainfall_mm")
    wind_speed: float = measurement("wind_speed")
    units: dict[str, str] | None = None
    crop: str | None = None
    soil_type: str | None = None
    crop_stage: str | None = None


@app.exception_handler(ml.ModelUnavailable)
async def unavailable(request, exc):
    return JSONResponse({"detail": "Model bundle unavailable or incompatible"}, status_code=503)


@app.get("/api/ml/status")
def model_status():
    _, meta = ml.load_bundle()
    return {"status": "active", "meta": ml.public_meta(meta)}


@app.post("/api/predict")
def predict(req: Prediction, fid: str = Depends(current)):
    owner(req.farmer_id, fid)
    if "units" in req.model_fields_set and req.units != {
        "temperature": "°C", "humidity": "%", "rainfall": "mm", "wind_speed": "km/h"
    }:
        raise HTTPException(422, "Expected °C, %, mm and km/h")
    row = records[fid]
    values = dict(temperature_avg=req.temperature, humidity_avg=req.humidity,
                  rainfall_mm=req.rainfall, wind_speed=req.wind_speed)
    for key in ("crop", "soil_type", "crop_stage"):
        values[key] = getattr(req, key) if key in req.model_fields_set else row[key]
    try:
        result = ml.predict(values)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    names = {c["name"] for c in result["pests"] + result["diseases"]}
    result["treatments"] = [r for r in treatments if r["crop"] == values["crop"]
                            and r["pest_or_disease"] in names][:4]
    result["treatment_notice"] = "Unreviewed reference only. Confirm with an expert."
    result["interpretation"] = "Outbreak candidates only. No healthy class or calibrated disease risk."
    return {"success": True, "farmer_id": fid, "crop": values["crop"], "prediction": result}


@app.get("/api/health")
def health():
    return {"status": "ok", "demo_mode": config.DEMO_MODE, "alerts": "disabled"}


@app.post("/api/vision/scan")
async def scan_crop(request: Request, fid: str = Depends(current)):
    from backend.vision.routes import scan
    return await scan(request)


app.mount("/", StaticFiles(directory=config.ROOT / "frontend", html=True), name="frontend")
