import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx

from agent import openrouter, preflight
from agent.filter import score_and_filter


class OpenRouterTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "LLM_PROVIDER": "openrouter",
            "OPENROUTER_MODEL": "provider/approved-model",
            "OPENROUTER_SSA_TOKEN_URL": "https://issuer.ssa.nvidia.com/token",
            "OPENROUTER_SSA_CLIENT_ID": "client-id",
            "OPENROUTER_SSA_CLIENT_SECRET": "client-secret",
            "OPENROUTER_SSA_SCOPE": "sample.scope",
            "OPENROUTER_FEDERATION_POLICY_ID": "sample-policy",
        }
        openrouter.workload_auth.cache_clear()
        self.addCleanup(openrouter.workload_auth.cache_clear)

    def test_preflight_and_scoring_exchange_reuse_and_refresh_workload_token(self):
        requests = []
        clock = [100.0]
        client_factory = httpx.Client

        def respond(request):
            requests.append(request)
            if request.url.path == "/token":
                self.assertTrue(request.headers["Authorization"].startswith("Basic "))
                self.assertEqual(
                    parse_qs(request.content.decode()),
                    {"grant_type": ["client_credentials"], "scope": ["sample.scope"]},
                )
                return httpx.Response(200, json={"access_token": "ssa-assertion"})
            if request.url.path == "/api/v1/oauth/token":
                self.assertNotIn("Authorization", request.headers)
                self.assertEqual(
                    parse_qs(request.content.decode()),
                    {
                        "grant_type": [openrouter.TOKEN_EXCHANGE_GRANT],
                        "subject_token_type": [openrouter.JWT_TOKEN_TYPE],
                        "subject_token": ["ssa-assertion"],
                        "federation_policy_id": ["sample-policy"],
                    },
                )
                return httpx.Response(
                    200, json={"access_token": "inference-bearer", "expires_in": 90}
                )

            self.assertEqual(str(request.url), f"{openrouter.BASE_URL}/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer inference-bearer")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], self.config["OPENROUTER_MODEL"])
            if payload["messages"][0]["content"].startswith("Reply with"):
                content = "OK"
            else:
                content = '[{"index":0,"specdec_score":9,"inference_score":9,"tags":[],"summary":"Valid"}]'
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        paper = SimpleNamespace(id="test-paper", title="Public paper", abstract="Speculative decoding")
        with patch.dict(os.environ, self.config, clear=True), patch.object(
            openrouter.httpx,
            "Client",
            side_effect=lambda **kwargs: client_factory(
                transport=httpx.MockTransport(respond), **kwargs
            ),
        ), patch.object(openrouter.time, "monotonic", side_effect=lambda: clock[0]):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(preflight.main(), 0)
            self.assertEqual(score_and_filter([paper]).accepted[0].paper.id, "test-paper")
            self.assertEqual(len(requests), 4)
            clock[0] += 65
            self.assertEqual(score_and_filter([paper]).accepted[0].paper.id, "test-paper")
            self.assertEqual(len(requests), 7)

    def test_untrusted_issuer_is_rejected_before_credentials_are_sent(self):
        self.config["OPENROUTER_SSA_TOKEN_URL"] = "https://issuer.ssa.nvidia.com.example.com/token"
        with patch.dict(os.environ, self.config, clear=True), patch.object(
            openrouter.httpx, "Client"
        ) as client, redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(preflight.main(), 1)
        self.assertIn("HTTPS SSA token endpoint", stderr.getvalue())
        client.assert_not_called()

    def test_token_issuer_denial_logs_only_the_stage_and_status(self):
        client = httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(403, text="private issuer diagnostic")
        ))
        with patch.dict(os.environ, self.config, clear=True), patch.object(
            openrouter.httpx, "Client", return_value=client
        ), redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(preflight.main(), 1)
        self.assertIn("SSA client authentication failed (HTTP 403)", stderr.getvalue())
        self.assertNotIn("private issuer diagnostic", stderr.getvalue())
        self.assertNotIn("client-secret", stderr.getvalue())
