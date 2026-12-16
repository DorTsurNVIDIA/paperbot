import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import httpx

from agent import preflight


class PreflightTests(unittest.TestCase):
    def test_gateway_failure_is_retried_before_reading_the_model_list(self):
        responses = [
            httpx.Response(502),
            httpx.Response(200, json={"data": [{"id": "allowed-model"}]}),
        ]
        client = httpx.Client(transport=httpx.MockTransport(lambda request: responses.pop(0)))
        with patch.object(preflight.httpx, "Client", return_value=client), patch.object(
            preflight.time, "sleep"
        ) as sleep, redirect_stderr(io.StringIO()):
            models = preflight._available_model_ids("https://example.com/v1", "secret")

        self.assertEqual(models, ["allowed-model"])
        sleep.assert_called_once_with(2)

    def test_persistent_gateway_failure_stops_after_three_requests(self):
        requests = []

        def unavailable(request):
            requests.append(request)
            return httpx.Response(502)

        client = httpx.Client(transport=httpx.MockTransport(unavailable))
        with patch.object(preflight.httpx, "Client", return_value=client), patch.object(
            preflight.time, "sleep"
        ) as sleep, redirect_stderr(io.StringIO()):
            with self.assertRaises(httpx.HTTPStatusError):
                preflight._available_model_ids("https://example.com/v1", "secret")

        self.assertEqual(len(requests), 3)
        self.assertEqual(sleep.call_count, 2)

    def test_forbidden_fails_without_retry_or_logging_credentials(self):
        stderr = io.StringIO()
        client = httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(403, text="private diagnostic")
        ))
        with patch.dict(os.environ, {
            "LLM_PROVIDER": "openai_compatible",
            "LLM_BASE_URL": "https://example.com/v1",
            "LLM_MODEL": "allowed-model",
            "LLM_API_KEY": "secret",
        }, clear=True), patch.object(
            preflight.httpx, "Client", return_value=client
        ), patch.object(preflight.time, "sleep") as sleep, redirect_stderr(stderr):
            result = preflight.main()

        self.assertEqual(result, 1)
        sleep.assert_not_called()
        self.assertIn("HTTP 403", stderr.getvalue())
        self.assertIn("GitHub Actions runner", stderr.getvalue())
        self.assertNotIn("private diagnostic", stderr.getvalue())
        self.assertNotIn("secret", stderr.getvalue())

    def test_reports_models_when_configured_model_is_not_available(self):
        stderr = io.StringIO()
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://example.com/v1",
                "LLM_MODEL": "wanted-model",
                "LLM_API_KEY": "secret",
            },
            clear=True,
        ), patch.object(
            preflight, "_available_model_ids", return_value=["allowed-a", "allowed-b"]
        ), redirect_stderr(stderr):
            result = preflight.main()

        self.assertEqual(result, 1)
        self.assertIn("allowed-a", stderr.getvalue())
        self.assertNotIn("secret", stderr.getvalue())

    def test_passes_when_configured_model_is_available(self):
        stdout = io.StringIO()
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://example.com/v1",
                "LLM_MODEL": "allowed-model",
                "LLM_API_KEY": "secret",
            },
            clear=True,
        ), patch.object(
            preflight, "_available_model_ids", return_value=["allowed-model"]
        ), redirect_stdout(stdout):
            result = preflight.main()

        self.assertEqual(result, 0)
        self.assertIn("configured model is available", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
