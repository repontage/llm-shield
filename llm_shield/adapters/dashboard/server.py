from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from llm_shield.core.stats import StatsCollector

_STATIC = Path(__file__).parent / "static"


def create_dashboard_app(stats: StatsCollector) -> FastAPI:
    dashboard = FastAPI(title="llm-shield dashboard")

    @dashboard.get("/api/stats")
    async def get_stats() -> dict:
        return stats.summary()

    @dashboard.get("/", response_class=FileResponse)
    async def index():
        return FileResponse(_STATIC / "index.html")

    dashboard.mount("/static", StaticFiles(directory=_STATIC), name="static")

    return dashboard
