"""Offline boundary tests. All HTTP calls are intercepted."""
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from backend import config, providers


@patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected network"))
class ProviderTests(unittest.TestCase):
    @patch.object(config, "DEMO_MODE", True)
    def test_demo_never_connects(self, network):
        with patch.object(config, "SMS_KEY", "mock"), patch.object(config, "WEATHER_KEY", "mock"):
            self.assertEqual(providers.send_otp("unused", "unused"), "simulated")
            self.assertEqual(providers.weather({}), providers.SAMPLE)
        network.assert_not_called()

    @patch.object(config, "DEMO_MODE", False)
    @patch.object(config, "SMS_KEY", "mock")
    def test_provider_rejection_is_not_success(self, network):
        network.side_effect = None
        network.return_value.status_code = 200
        network.return_value.json.return_value = {"return": False}
        with self.assertRaises(HTTPException) as error:
            providers.send_otp("unused", "unused")
        self.assertEqual(error.exception.status_code, 502)

    @patch.object(config, "DEMO_MODE", False)
    @patch.object(config, "WEATHER_KEY", "mock")
    def test_weather_failure_is_sanitized(self, network):
        network.side_effect = providers.requests.Timeout("private provider details")
        with self.assertRaises(HTTPException) as error:
            providers.weather({"latitude": "0", "longitude": "0"})
        self.assertEqual(error.exception.detail, "Weather unavailable")
