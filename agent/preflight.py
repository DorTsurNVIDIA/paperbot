"""Validate OpenAI-compatible model access before running the full paper pipeline."""

from __future__ import annotations

import os
import sys
import time

import httpx

_RETRY_DELAYS = (2, 5)
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def _get_model_list(client: httpx.Client, url: str, headers: dict[str, str]) -> httpx.Response:
    for delay in (*_RETRY_DELAYS, None):
        try:
            response = client.get(url, headers=headers)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if delay is None or status not in _RETRYABLE_STATUS_CODES:
                raise
            reason = f"HTTP {status}"
            retry_after = exc.response.headers.get("Retry-After", "")
            try:
                delay = min(30, max(delay, int(retry_after)))
            except ValueError:
                pass
        except httpx.TransportError as exc:
            if delay is None:
                raise
            reason = type(exc).__name__

        print(f"Provider model-list request returned {reason}. Retrying in {delay}s.", file=sys.stderr)
        time.sleep(delay)

    raise AssertionError("Provider preflight exhausted its retry loop")


def _available_model_ids(base_url: str, api_key: str) -> list[str]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(timeout=30) as client:
        response = _get_model_list(client, f"{base_url.rstrip('/')}/models", headers)
        payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("Expected a model list in the provider response")
    return sorted(
        str(item["id"])
        for item in payload["data"]
        if isinstance(item, dict) and item.get("id")
    )


def main() -> int:
    provider = (os.environ.get("LLM_PROVIDER") or "").strip().lower()
    if provider != "openai_compatible":
        print("Provider preflight skipped: LLM_PROVIDER is not openai_compatible")
        return 0

    base_url = (os.environ.get("LLM_BASE_URL") or "").strip()
    model = (os.environ.get("LLM_MODEL") or "").strip()
    api_key = os.environ.get("LLM_API_KEY") or ""
    if not base_url or not model or not api_key:
        print(
            "Provider preflight failed: LLM_BASE_URL, LLM_MODEL, and "
            "LLM_API_KEY are required",
            file=sys.stderr,
        )
        return 1

    try:
        available = _available_model_ids(base_url, api_key)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in {401, 403}:
            print(
                f"Provider denied the model-list request (HTTP {status}). Check that "
                "the configured credential and GitHub Actions runner can access "
                "the provider endpoint.",
                file=sys.stderr,
            )
        else:
            print(f"Provider model-list request failed (HTTP {status}).", file=sys.stderr)
        return 1
    except (httpx.RequestError, httpx.InvalidURL, ValueError) as exc:
        print(f"Provider model-list request failed ({type(exc).__name__}).", file=sys.stderr)
        return 1

    if model in available:
        print(f"Provider preflight passed: configured model is available ({model})")
        return 0

    print(f"Configured model is not available to this key: {model}", file=sys.stderr)
    print(f"Models available to this key ({len(available)}):", file=sys.stderr)
    for model_id in available:
        print(f"  {model_id}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
