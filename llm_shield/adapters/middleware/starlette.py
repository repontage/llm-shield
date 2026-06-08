"""
ASGI middleware for FastAPI / Starlette apps.

Usage:
  from llm_shield.adapters.middleware.starlette import LLMShieldMiddleware

  app = FastAPI()
  app.add_middleware(LLMShieldMiddleware, config="config/rules.yaml")

Any request body containing JSON with a "messages" field will be
anonymized before it reaches your route handlers, and the response
will be deanonymized before it leaves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from llm_shield.core.engine import Shield


class LLMShieldMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, config: str | Path = "config/rules.yaml", shield: Shield | None = None):
        super().__init__(app)
        self._shield = shield or Shield.from_config(config)

    async def dispatch(self, request: Request, call_next) -> Response:
        body_bytes = await request.body()

        mapping: dict[str, str] = {}
        try:
            body = json.loads(body_bytes)
            if "messages" in body:
                mapping = _anonymize_messages(self._shield, body)
                body_bytes = json.dumps(body).encode()
        except (json.JSONDecodeError, TypeError):
            pass

        # Rebuild request with modified body
        async def new_body():
            yield body_bytes

        request._body = body_bytes  # type: ignore[attr-defined]

        response = await call_next(request)

        if not mapping:
            return response

        # Deanonymize response body
        resp_body = b""
        async for chunk in response.body_iterator:
            resp_body += chunk

        try:
            resp_json = json.loads(resp_body)
            _deanonymize_response(resp_json, mapping)
            resp_body = json.dumps(resp_json).encode()
        except (json.JSONDecodeError, TypeError):
            pass

        return Response(
            content=resp_body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
        )


def _anonymize_messages(shield: Shield, body: dict[str, Any]) -> dict[str, str]:
    combined: dict[str, str] = {}
    for msg in body.get("messages", []):
        if isinstance(msg.get("content"), str):
            result = shield.anonymize(msg["content"])
            msg["content"] = result.anonymized
            combined.update(result.mapping)
    return combined


def _deanonymize_response(result: dict[str, Any], mapping: dict[str, str]) -> None:
    for choice in result.get("choices", []):
        msg = choice.get("message", {})
        if isinstance(msg.get("content"), str):
            for token, original in mapping.items():
                msg["content"] = msg["content"].replace(token, original)
