"""One-process deployment: the API under ``/api`` and the built frontend at ``/``.

The browser only ever talks to one origin, so the session cookie is first-party and no CORS
request is ever made. Development is unchanged: Vite still serves the frontend and proxies
``/api`` to ``backend.main:app`` with the prefix stripped, which is exactly what mounting
the API at ``/api`` does here.

    npm --prefix frontend run build
    uvicorn backend.serve:app

The API app is mounted, not rebuilt, so its routers, middleware and the access-control
sweep in ``tests/test_access_control.py`` all apply unchanged. Starlette does not run a
mounted app's lifespan, so this app runs it on the API's behalf: the model registry is
loaded onto ``api.state`` before the first request, where the routes look for it.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.main import app as api
from backend.settings import settings
from config import ROOT_DIR

DIST = ROOT_DIR / "frontend" / "dist"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    async with api.router.lifespan_context(api):
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    if settings.is_production:
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    return response


app.mount("/api", api)

if (DIST / "assets").is_dir():
    # Vite fingerprints everything in assets/, so these can be cached for good.
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def frontend(path: str):
    """Serve a file from the build if one exists, otherwise the single-page app shell.

    React Router owns every other path (``/signin``, ``/app/history/…``), so an unknown
    path returns ``index.html`` and the client decides what to show.
    """
    index = DIST / "index.html"
    if not index.is_file():
        return JSONResponse(
            {"detail": "Frontend not built. Run `npm --prefix frontend run build`."},
            status_code=503,
        )
    if path:
        candidate = (DIST / path).resolve()
        if candidate.is_file() and Path(DIST.resolve()) in candidate.parents:
            return FileResponse(candidate)
    # The shell must never be cached, or a new deploy would keep loading old bundles.
    return FileResponse(index, headers={"Cache-Control": "no-cache"})
