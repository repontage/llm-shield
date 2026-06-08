"""
OpenAI-compatible proxy server with routing and dashboard.

Usage:
  llm-shield proxy --port 8080 --upstream https://api.openai.com

Dashboard: http://localhost:8080/dashboard/
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

from llm_shield.core.engine import Shield
from llm_shield.core.models import Span
from llm_shield.core.stats import StatsCollector

logger = logging.getLogger("llm_shield.proxy")

_shield: Shield | None = None
_upstream: str = "https://api.openai.com"
_client: httpx.AsyncClient | None = None
_stats = StatsCollector()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _client
    _client = httpx.AsyncClient(timeout=120)
    yield
    await _client.aclose()


app = FastAPI(title="llm-shield proxy", lifespan=lifespan)

# Mount dashboard at /dashboard — done after app creation so _stats is shared
from llm_shield.adapters.dashboard.server import create_dashboard_app
app.mount("/dashboard", create_dashboard_app(_stats))


def init(shield: Shield, upstream: str) -> None:
    global _shield, _upstream
    _shield = shield
    _upstream = upstream.rstrip("/")


# ------------------------------------------------------------------
# Chat completions
# ------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    body = await request.json()
    mapping, spans = _anonymize_messages(body)

    # Routing decision
    decision = _shield.router.decide(spans) if _shield else None
    target = _upstream
    if decision and decision.target == "ollama":
        target = _shield.router.resolve_url(decision, _upstream)
        _shield.router.maybe_override_model(body, decision)

    _stats.record(spans, decision.target if decision else "upstream",
                  decision.score if decision else 0.0)

    headers = _forward_headers(request)
    stream = body.get("stream", False)

    if stream:
        return StreamingResponse(
            _stream_upstream(body, headers, mapping, target),
            media_type="text/event-stream",
        )

    resp = await _client.post(f"{target}/v1/chat/completions", json=body, headers=headers)
    result = resp.json()
    _deanonymize_response(result, mapping)
    return Response(
        content=json.dumps(result, ensure_ascii=False),
        status_code=resp.status_code,
        media_type="application/json",
    )


# ------------------------------------------------------------------
# Pass-through for all other endpoints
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

def _anonymize_messages(body: dict[str, Any]) -> tuple[dict[str, str], list[Span]]:
    """Anonymize all message content in-place. Returns (mapping, all_spans)."""
    if _shield is None:
        return {}, []
    combined_mapping: dict[str, str] = {}
    all_spans: list[Span] = []
    for msg in body.get("messages", []):
        if isinstance(msg.get("content"), str):
            result = _shield.anonymize(msg["content"])
            msg["content"] = result.anonymized
            combined_mapping.update(result.mapping)
            all_spans.extend(result.spans)
        elif isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if part.get("type") == "text":
                    result = _shield.anonymize(part["text"])
                    part["text"] = result.anonymized
                    combined_mapping.update(result.mapping)
                    all_spans.extend(result.spans)
    return combined_mapping, all_spans


def _deanonymize_response(result: dict[str, Any], mapping: dict[str, str]) -> None:
    if not mapping:
        return
    for choice in result.get("choices", []):
        msg = choice.get("message", {})
        if isinstance(msg.get("content"), str):
            for token, original in mapping.items():
                msg["content"] = msg["content"].replace(token, original)


async def _stream_upstream(body: dict, headers: dict, mapping: dict[str, str], target: str):
    async with _client.stream(
        "POST", f"{target}/v1/chat/completions", json=body, headers=headers
    ) as resp:
        async for line in resp.aiter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                try:
                    chunk = json.loads(line[6:])
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {})
                        if isinstance(delta.get("content"), str):
                            for token, original in mapping.items():
                                delta["content"] = delta["content"].replace(token, original)
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    continue
                except json.JSONDecodeError:
                    pass
            yield f"{line}\n\n"


def _forward_headers(request: Request) -> dict[str, str]:
    skip = {"host", "content-length", "transfer-encoding"}
    return {k: v for k, v in request.headers.items() if k.lower() not in skip}
