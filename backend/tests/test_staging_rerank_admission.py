import asyncio
from contextlib import suppress

import httpx
from starlette.responses import JSONResponse

from deployment.staging.serve_api import protect_app


def test_shared_limit_is_checked_after_auth_and_before_rerank():
    async def run():
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        async def downstream(scope, receive, send):
            calls.append(scope["path"])
            if len(calls) == 1:
                started.set()
                await release.wait()
            await JSONResponse({"ok": True})(scope, receive, send)

        app = protect_app(downstream, b"staging-token", max_rerank_inflight=1)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://localhost") as client:
            headers = {"X-Staging-Proxy-Token": "staging-token"}
            holder = asyncio.create_task(client.post("/search/rerank", headers=headers))
            try:
                await asyncio.wait_for(started.wait(), 1)
                denied = await client.post("/search/rerank/batched")
                limited = await client.post("/search/rerank/batched", headers=headers)
                unrelated = await client.get("/health", headers=headers)
                assert denied.status_code == 403
                assert limited.status_code == 503
                assert limited.headers["Retry-After"] == "1"
                assert unrelated.status_code == 200
                assert calls == ["/search/rerank", "/health"]
            finally:
                release.set()
                await holder
            assert (await client.post("/search/rerank/batched", headers=headers)).status_code == 200

    asyncio.run(run())


def test_cancelled_rerank_releases_admission_slot():
    async def run():
        started = asyncio.Event()

        async def downstream(scope, receive, send):
            if not started.is_set():
                started.set()
                await asyncio.Event().wait()
            await JSONResponse({"ok": True})(scope, receive, send)

        app = protect_app(downstream, b"staging-token", max_rerank_inflight=1)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://localhost",
                                     headers={"X-Staging-Proxy-Token": "staging-token"}) as client:
            holder = asyncio.create_task(client.post("/search/rerank/batched"))
            await asyncio.wait_for(started.wait(), 1)
            holder.cancel()
            with suppress(asyncio.CancelledError):
                await holder
            assert (await client.post("/search/rerank", headers=client.headers)).status_code == 200

    asyncio.run(run())
