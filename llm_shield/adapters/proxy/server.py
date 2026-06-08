"""
OpenAI-compatible proxy server.

Usage:
  llm-shield proxy --port 8080 --upstream https://api.openai.com

Then point your app at http://localhost:8080 instead of api.openai.com.
No other code changes needed.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

from llm_shield.core.engine import Shield

logger = logging.getLogger("llm_shield.proxy")

_shield: Shield | None = None
_upstream: str = "https://api.openai.com"
_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _client
    _client = httpx.AsyncClient(timeout=120)
    yield
    await _client.aclose()


app = FastAPI(title="llm-shield proxy", lifespan=lifespan)


def init(shield: Shield, upstream: str) -> None:
    global _shield, _upstream
    _shield = shield
    _upstream = upstream.rstrip("/")


# ------------------------------------------------------------------
# Chat completions — anonymize request, forward, deanonymize response
# ------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    body = await request.json()
    session = _anonymize_messages(body)

    headers = _forward_headers(request)
    stream = body.get("stream", False)

    if stream:
        return StreamingResponse(
            _stream_upstream(body, headers, session),
            media_type="text/event-stream",
        )

    resp = await _client.post(f"{_upstream}/v1/chat/completions", json=body, headers=headers)
    result = resp.json()
    _deanonymize_response(result, session)
    return Response(content=json.dumps(result), status_code=resp.status_code, media_type="application/json")


# ------------------------------------------------------------------
# Pass-through for all other endpoints (embeddings, models, etc.)
# ------------------------------------------------------------------

@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def passthrough(request: Request, path: str) -> Response:
    body = await request.body()
    headers = _forward_headers(request)
    resp = await _client.request(
        method=request.method,
        url=f"{_upstream}/{path}",
        content=body,
        headers=headers,
        params=dict(request.query_params),
    )
    return Response(content=resp.content, status_code=resp.status_code, headers=dict(resp.headers))


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _anonymize_messages(body: dict[str, Any]) -> dict[str, str]:
    """Anonymize all message content in-place. Returns token→original mapping."""
    if _shield is None:
        return {}
    combined_mapping: dict[str, str] = {}
    for msg in body.get("messages", []):
        if isinstance(msg.get("content"), str):
            result = _shield.anonymize(msg["content"])
            msg["content"] = result.anonymized
            combined_mapping.update(result.mapping)
        elif isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if part.get("type") == "text":
                    result = _shield.anonymize(part["text"])
                    part["text"] = result.anonymized
                    combined_mapping.update(result.mapping)
    return combined_mapping


def _deanonymize_response(result: dict[str, Any], mapping: dict[str, str]) -> None:
    if not mapping:
        return
    for choice in result.get("choices", []):
        msg = choice.get("message", {})
        if isinstance(msg.get("content"), str):
            for token, original in mapping.items():
                msg["content"] = msg["content"].replace(token, original)


async def _stream_upstream(body: dict, headers: dict, mapping: dict[str, str]):
    async with _client.stream("POST", f"{_upstream}/v1/chat/completions", json=body, headers=headers) as resp:
        async for line in resp.aiter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                try:
                    chunk = json.loads(line[6:])
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {})
                        if isinstance(delta.get("content"), str):
                            for token, original in mapping.items():
                                delta["content"] = delta["content"].replace(token, original)
                    yield f"data: {json.dumps(chunk)}\n\n"
                    continue
                except json.JSONDecodeError:
                    pass
            yield f"{line}\n\n"


def _forward_headers(request: Request) -> dict[str, str]:
    skip = {"host", "content-length", "transfer-encoding"}
    return {k: v for k, v in request.headers.items() if k.lower() not in skip}
