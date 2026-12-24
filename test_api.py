"""Offline ASGI tests using only synthetic records."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from backend import config, farmers
from backend import main

PHONE = "0000000001"
SEND = "/api/auth/send-otp"
VERIFY = "/api/auth/verify-otp"
PRED = dict(temperature=25, humidity=60, rainfall=10, wind_speed=6)


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.object(config, "DEMO_MODE", True))
        self.enterContext(patch.object(main, "records", farmers.load()))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Network")))
        main.sessions.clear()
        main.challenges.clear()
        main.recent_sends.clear()
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=main.app), base_url="http://localhost:8000"))

    async def send(self, phone=PHONE):
        return await self.client.post(SEND, json={"phone": phone})

    async def verify(self, code=PHONE[-6:], phone=PHONE):
        return await self.client.post(VERIFY, json={"phone": phone, "otp": code})

    async def login(self):
        result = await self.send()
        self.assertEqual(result.json()["delivery"], "simulated")
        verified = await self.verify()
        self.assertEqual(verified.status_code, 200)
        self.assertIn("httponly", verified.headers["set-cookie"].lower())
        self.assertNotIn("token", verified.json())

    async def test_demo_is_deterministic_and_private(self):
        await self.login()
        for _ in range(2):
            self.assertEqual((await self.client.get("/api/weather")).json()["weather"], main.providers.SAMPLE)
        row = (await self.client.get("/api/farmer/FR00001")).json()["farmer"]
        self.assertNotIn("latitude", row)
        self.assertNotEqual(row["mobile"], PHONE)
        self.assertEqual((await self.verify()).status_code, 400)
        self.assertEqual((await self.send("0000000999")).status_code, 400)
        reg = dict(phone=PHONE, name="Sample", farmer_id="FR00999")
        self.assertEqual((await self.client.post("/api/auth/register", json=reg)).status_code, 403)

    async def test_auth_and_ownership(self):
        paths = ["/api/farmer/FR00001", "/api/farmer/FR00001/history", "/api/alerts/FR00001"]
        self.client.cookies.set(main.COOKIE, "forged")
        for path in paths + ["/api/weather", "/api/auth/me"]:
            self.assertEqual((await self.client.get(path)).status_code, 401)
        self.client.cookies.clear()
        await self.login()
        for path in paths:
            self.assertEqual((await self.client.get(path)).status_code, 200)
            other = path.replace("FR00001", "FR00002")
            self.assertEqual((await self.client.get(other)).status_code, 403)

    async def test_no_admin_or_automatic_sms(self):
        await self.login()
        for path in ("/api/alerts/sms", "/api/ml/retrain"):
            self.assertIn((await self.client.post(path)).status_code, (404, 405))
        with patch.object(main.providers, "send_otp", side_effect=AssertionError("Unexpected SMS")):
            for fid, status in [("FR00001", 200), ("FR00002", 403)]:
                result = await self.client.post("/api/predict", json=dict(PRED, farmer_id=fid))
                self.assertEqual(result.status_code, status)
            self.assertEqual((await self.client.get("/api/ml/status")).json()["status"], "active")

    async def test_prediction_contract(self):
        body = dict(PRED, farmer_id="FR00001")
        self.assertEqual((await self.client.post("/api/predict", json=body)).status_code, 401)
        await self.login()
        for invalid in [dict(crop="Unknown"), dict(soil_type=None), dict(crop_stage=""),
                        dict(humidity=101), dict(rainfall=-1), dict(temperature="25"),
                        dict(wind_speed=None), dict(units={"wind_speed":"mph"}), dict(send_sms=True)]:
            response = await self.client.post("/api/predict", json=body | invalid)
            self.assertEqual(response.status_code, 422)
        self.assertEqual((await self.client.post("/api/predict", json={"farmer_id":"FR00001"})).status_code, 422)
        with patch.object(main.ml, "load_bundle", side_effect=main.ml.ModelUnavailable):
            self.assertEqual((await self.client.post("/api/predict", json=body)).status_code, 503)
        a = await self.client.post("/api/predict", json=body)
        b = await self.client.post("/api/predict", json=body)
        self.assertEqual(a.json(), b.json())
        result = a.json()["prediction"]
        self.assertTrue(0 <= result["risk_index"] <= 100)
        names = {item["name"] for item in result["pests"] + result["diseases"]}
        self.assertTrue(result["treatments"])
        for row in result["treatments"]:
            self.assertEqual(row["crop"], "Cotton")
            self.assertIn(row["pest_or_disease"], names)
        self.assertEqual(main.treatment_lookup("Cotton", "absent")["treatments"], [])

    async def test_explanation_access_and_failure(self):
        body = dict(PRED, farmer_id="FR00001")
        with patch("backend.ml.explain.explain_one", side_effect=RuntimeError("private details")) as compute:
            self.assertEqual((await self.client.post("/api/predict", json=body)).status_code, 401)
            await self.login()
            other = await self.client.post("/api/predict", json=dict(body, farmer_id="FR00002"))
            self.assertEqual(other.status_code, 403)
            compute.assert_not_called()
            failed = await self.client.post("/api/predict", json=body)
            self.assertEqual(failed.status_code, 200)
            self.assertNotIn("private details", failed.text)
            fallback = failed.json()["prediction"]
            self.assertEqual(fallback.pop("explanations"), {
                task: {"status": "unavailable"} for task in ("risk", "pest", "disease")
            })
        valid = (await self.client.post("/api/predict", json=body)).json()["prediction"]
        for item in valid.pop("explanations").values():
            self.assertEqual(item["status"], "available")
        self.assertEqual(valid, fallback)

    async def test_otp_limits(self):
        await self.send()
        self.assertEqual((await self.send()).status_code, 429)
        for _ in range(5):
            self.assertEqual((await self.verify("999999")).status_code, 400)
        self.assertEqual((await self.verify()).status_code, 429)
        main.challenges[PHONE].created -= main.COOLDOWN
        self.assertEqual((await self.send()).status_code, 200)
        main.challenges[PHONE].created -= main.OTP_TTL
        self.assertEqual((await self.verify()).status_code, 400)

    async def test_session_expiry_and_logout(self):
        await self.login()
        token = self.client.cookies.get(main.COOKIE)
        main.sessions[token] = ("FR00001", 0)
        self.assertEqual((await self.client.get("/api/auth/me")).status_code, 401)
        main.challenges.clear()
        await self.login()
        await self.client.post("/api/auth/logout")
        self.assertFalse(main.sessions)
        self.assertEqual((await self.client.get("/api/auth/me")).status_code, 401)

    async def test_live_mode_excludes_demo_and_defers_private_write(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(config, "DEMO_MODE", False))
        self.enterContext(patch.object(config, "PRIVATE", Path(folder) / "private.csv"))
        self.enterContext(patch.object(main, "records", farmers.load()))
        self.assertEqual((await self.send()).status_code, 400)
        phone = "6" + "0" * 9
        with patch.object(main.providers, "send_otp", return_value="accepted"), \
                patch("secrets.randbelow", return_value=234567) as secure:
            result = await self.client.post("/api/auth/register", json={
                "phone": phone, "name": "Example", "farmer_id": "FR00999"})
            self.assertEqual(result.status_code, 200)
            secure.assert_called_once()
            self.assertEqual((await self.verify(phone[-6:], phone)).status_code, 400)
            self.assertFalse(config.PRIVATE.exists())
            self.assertEqual((await self.verify("234567", phone)).status_code, 200)
            self.assertEqual(list(farmers.load()), ["FR00999"])

    async def test_same_origin_and_static_pages(self):
        self.assertEqual((await self.client.get("/api/health", headers={"Origin": "https://invalid.example"})).status_code, 403)
        for page in ["/", "/login.html", "/otp.html", "/dashboard.html"]:
            result = await self.client.get(page)
            self.assertEqual(result.status_code, 200)
            self.assertNotIn("AGRISTACK_DB", result.text)
            self.assertNotIn("openweathermap.org", result.text)
        self.assertEqual((await self.client.get("/.env")).status_code, 404)

    def test_fixtures(self):
        for path in config.DATA.glob("*.csv"):
            self.assertEqual(len(farmers.read_csv(path)), 100)
            self.assertTrue(path.read_bytes().endswith(b"\n"))
        for index, row in enumerate(main.records.values(), 1):
            self.assertEqual(len(row), 16)
            self.assertEqual(row["farmer_id"], f"FR{index:05}")
            self.assertEqual(row["mobile"], f"{index:010}")
            self.assertEqual(row["name"], f"Demo Farmer {index:03}")
            self.assertFalse(row["latitude"] or row["longitude"])
            self.assertEqual(row["alert_opt_in"], "False")
