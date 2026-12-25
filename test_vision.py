"""Local vision checks against an actual PlantVillage JPEG."""
import json
from io import BytesIO
import unittest
from unittest.mock import patch

import httpx

from backend import main
from backend.vision.inference import CLASSES, LOCAL, MAX_BYTES, classify, decode

MANIFEST = LOCAL / "subset.json"


def photo():
    folder, name = json.loads(MANIFEST.read_text())[0]
    return (LOCAL / "images" / folder / name).read_bytes()


class VisionTests(unittest.IsolatedAsyncioTestCase):
    async def test_unauthenticated_request_rejected(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                     base_url="http://localhost:8000") as client:
            with patch("backend.vision.routes.decode") as decoder:
                response = await client.post("/api/vision/scan", content=b"invalid")
                self.assertEqual(response.status_code, 401)
                decoder.assert_not_called()

    @unittest.skipUnless(MANIFEST.exists(), "Local licensed image subset required")
    async def test_upload(self):
        data = photo()
        with patch("requests.sessions.Session.request", side_effect=AssertionError("External request")):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                         base_url="http://localhost:8000") as client:
                self.assertEqual((await client.post("/api/vision/scan", content=data)).status_code, 401)
                main.challenges.clear()
                main.recent_sends.clear()
                await client.post("/api/auth/send-otp", json={"phone":"0000000001"})
                login = await client.post("/api/auth/verify-otp", json={"phone":"0000000001","otp":"000001"})
                self.assertEqual(login.status_code, 200)
                for bad in (b"", b"invalid", data[:64]):
                    self.assertEqual((await client.post("/api/vision/scan", content=bad)).status_code, 422)
                self.assertEqual((await client.post("/api/vision/scan", content=b"0"*(MAX_BYTES+1))).status_code, 413)
                with patch("backend.vision.routes.classify", side_effect=FileNotFoundError):
                    self.assertEqual((await client.post("/api/vision/scan", content=data)).status_code, 503)
                if (LOCAL / "tomato.safetensors").exists():
                    response = await client.post("/api/vision/scan", content=data)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), classify(decode(data)))

    @unittest.skipUnless(MANIFEST.exists(), "Local licensed image subset required")
    def test_format_and_decoded_dimensions(self):
        image = decode(photo())
        for size, fmt in [((16, 16), "PNG"), ((4097, 32), "JPEG"), (image.size, "GIF")]:
            with BytesIO() as payload:
                image.resize(size).save(payload, format=fmt)
                with self.assertRaises(ValueError):
                    decode(payload.getvalue())

    @unittest.skipUnless((LOCAL / "tomato.safetensors").exists(), "Local trained checkpoint required")
    def test_mapping_and_determinism(self):
        import torch
        from backend.vision.inference import load_model, preprocess

        image = decode(photo())
        first = classify(image)
        self.assertEqual(first, classify(image))
        self.assertEqual(set(first["scores"]), set(CLASSES))
        with torch.inference_mode():
            scores = load_model()(preprocess()(image).unsqueeze(0)).softmax(1)[0].tolist()
        self.assertEqual(first["scores"], dict(zip(CLASSES, scores)))
        self.assertAlmostEqual(sum(first["scores"].values()), 1, places=6)
