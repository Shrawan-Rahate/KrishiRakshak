"""The only network boundary. SMS content is restricted to OTPs."""
import requests
from fastapi import HTTPException

from backend import config

SAMPLE = dict(temperature_avg=29, humidity_avg=72, rainfall_mm=4, wind_speed=12,
              feels_like=31, description="Partly cloudy", icon="⛅", source="demo")


def send_otp(phone, code):
    if config.DEMO_MODE:
        return "simulated"
    if not config.SMS_KEY:
        raise HTTPException(503, "SMS provider disabled")
    try:
        response = requests.post(
            "https://www.fast2sms.com/dev/bulkV2",
            headers={"authorization": config.SMS_KEY},
            data={"route": "q", "numbers": phone, "language": "english",
                  "message": f"Your KrishiRakshak verification code is {code}. Valid for 5 minutes."},
            timeout=8, allow_redirects=False,
        )
        if response.status_code == 200 and response.json().get("return") is True:
            return "accepted"
    except (requests.RequestException, ValueError, AttributeError):
        pass
    raise HTTPException(502, "SMS provider did not confirm acceptance")


def weather(farmer):
    if config.DEMO_MODE:
        return SAMPLE.copy()
    if not config.WEATHER_KEY or not farmer["latitude"] or not farmer["longitude"]:
        raise HTTPException(503, "Weather provider or farm location unavailable")
    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"lat": farmer["latitude"], "lon": farmer["longitude"],
                    "appid": config.WEATHER_KEY, "units": "metric"},
            timeout=8, allow_redirects=False,
        )
        if response.status_code == 200:
            data = response.json()
            return dict(temperature_avg=data["main"]["temp"], humidity_avg=data["main"]["humidity"],
                        rainfall_mm=data.get("rain", {}).get("1h", 0),
                        wind_speed=round(data["wind"]["speed"] * 3.6, 1),
                        feels_like=data["main"]["feels_like"], description=data["weather"][0]["description"],
                        icon="🌡️", source="openweathermap")
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError, AttributeError):
        pass
    raise HTTPException(502, "Weather unavailable")
