"""OpenRouter inference using an OAuth client-credentials token exchange."""

from __future__ import annotations

import os
import time
from functools import lru_cache
from urllib.parse import urlsplit

import httpx

BASE_URL = "https://openrouter.ai/api/v1"
TOKEN_EXCHANGE_GRANT = "urn:ietf:params:oauth:grant-type:token-exchange"
JWT_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:jwt"


class OpenRouterError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _required(name: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise OpenRouterError(f"{name} is required for LLM_PROVIDER=openrouter.")
    return value


def model_name() -> str:
    model = _required("OPENROUTER_MODEL")
    if "/" not in model or model.startswith("openrouter/") or ":free" in model:
        raise OpenRouterError("OPENROUTER_MODEL must be an explicit, approved model ID.")
    return model


def _json_request(stage: str, client: httpx.Client, url: str, **kwargs) -> dict:
    try:
        response = client.post(url, **kwargs)
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise OpenRouterError(f"{stage} failed (HTTP {status}).", status) from None
    except (httpx.RequestError, httpx.InvalidURL, ValueError) as exc:
        raise OpenRouterError(f"{stage} failed ({type(exc).__name__}).") from None
    if not isinstance(data, dict):
        raise OpenRouterError(f"{stage} returned an unexpected response.")
    return data


def _access_token(data: dict, stage: str) -> str:
    token = data.get("access_token")
    if not isinstance(token, str) or not token.strip():
        raise OpenRouterError(f"{stage} returned no access token.")
    return token


class _WorkloadAuth:
    def __init__(self):
        self._issuer_url = _required("OPENROUTER_SSA_TOKEN_URL")
        try:
            url = urlsplit(self._issuer_url)
            trusted = (
                url.scheme == "https"
                and (url.hostname or "").endswith(".ssa.nvidia.com")
                and url.port in {None, 443}
                and url.username is None
                and url.password is None
                and url.path == "/token"
                and not (url.query or url.fragment)
            )
        except ValueError:
            trusted = False
        if not trusted:
            raise OpenRouterError("OPENROUTER_SSA_TOKEN_URL must be an HTTPS SSA token endpoint.")
        self._client_id = _required("OPENROUTER_SSA_CLIENT_ID")
        self._client_secret = _required("OPENROUTER_SSA_CLIENT_SECRET")
        self._scope = _required("OPENROUTER_SSA_SCOPE")
        self._policy = _required("OPENROUTER_FEDERATION_POLICY_ID")
        self._token = ""
        self._refresh_at = 0.0

    def token(self) -> str:
        if self._token and time.monotonic() < self._refresh_at:
            return self._token

        with httpx.Client(timeout=20, follow_redirects=False) as client:
            assertion = _json_request(
                "SSA client authentication",
                client,
                self._issuer_url,
                auth=(self._client_id, self._client_secret),
                data={"grant_type": "client_credentials", "scope": self._scope},
            )
            issued_at = time.monotonic()
            exchange = _json_request(
                "OpenRouter token exchange",
                client,
                f"{BASE_URL}/oauth/token",
                data={
                    "grant_type": TOKEN_EXCHANGE_GRANT,
                    "subject_token_type": JWT_TOKEN_TYPE,
                    "subject_token": _access_token(assertion, "SSA"),
                    "federation_policy_id": self._policy,
                },
            )
        lifetime = exchange.get("expires_in")
        if type(lifetime) is not int or lifetime <= 0:
            raise OpenRouterError("OpenRouter token exchange returned an invalid expiry.")
        self._token = _access_token(exchange, "OpenRouter token exchange")
        self._refresh_at = issued_at + lifetime - min(30.0, lifetime / 2)
        return self._token


@lru_cache(maxsize=1)
def workload_auth() -> _WorkloadAuth:
    return _WorkloadAuth()


def complete(model: str, prompt: str, max_tokens: int) -> str:
    token = workload_auth().token()
    with httpx.Client(timeout=60, follow_redirects=False) as client:
        result = _json_request(
            "OpenRouter chat completion",
            client,
            f"{BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "model": model,
                "max_completion_tokens": max_tokens,
                "reasoning": {"effort": "low"},
                "messages": [{"role": "user", "content": prompt}],
            },
        )
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise OpenRouterError("OpenRouter returned no completion.") from None
    if not isinstance(content, str) or not content.strip():
        raise OpenRouterError("OpenRouter returned an empty completion.")
    return content.strip()
