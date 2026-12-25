"""
A long calculation must not stop the server from answering other requests.

FastAPI runs a plain ``def`` endpoint in a worker thread, but an
``async def`` one on the event loop, where a calculation blocks every other
request until it ends.
"""

import asyncio
import inspect
import threading

import httpx
import pytest
from fastapi.routing import APIRoute

import api.main as main
from tests.test_mtf_analysis import parabola

#: Endpoints that only look something up (or wait for something async).
QUICK = {
    "/", "/api", "/api/health", "/api/system/default", "/api/presets",
    "/api/presets/{preset_id}", "/api/lens/samples",
    "/api/lens/samples/{sample_id}", "/api/script/reference", "/api/systems",
    "/api/systems/{system_id}", "/api/ai/provider", "/api/radiometry/brdf",
    "/api/cad/formats",
}


def api_routes():
    return [r for r in main.app.routes if isinstance(r, APIRoute)]


def test_endpoints_that_compute_do_not_run_on_the_event_loop():
    blocking = [r.path for r in api_routes()
                if inspect.iscoroutinefunction(r.endpoint) and r.path not in QUICK]
    assert blocking == []


@pytest.mark.parametrize("path, function", [
    ("/api/analyze/mtf", "optics.mtf_analysis.mtf_curves"),
    ("/api/analyze/mtf-vs-field", "optics.mtf_analysis.mtf_vs_field"),
])
def test_the_server_answers_during_a_calculation(monkeypatch, path, function):
    started, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        return {"released": release.wait(timeout=10)}

    monkeypatch.setattr(function, slow)
    body = {"system": parabola().model_dump(mode="json")}

    async def scenario():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://localhost") as client:
            analysis = asyncio.create_task(client.post(path, json=body))
            while not (started.is_set() or analysis.done()):
                await asyncio.sleep(0.01)
            health = await client.get("/api/health")
            release.set()
            return health, await analysis

    health, analysis = asyncio.run(scenario())
    assert health.status_code == 200
    # false if the health request was only answered after the calculation
    assert analysis.json() == {"released": True}
