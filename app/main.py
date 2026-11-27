"""FastAPI entry point: POST /link-analysis."""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.config import get_settings
from app.schemas import ErrorResponse, LinkAnalysisRequest, LinkAnalysisResponse
from app.services.analysis_service import AnalysisService
from app.services.llm_service import LLMError
from app.services.website_extractor import FetchError
from app.utils.validators import URLValidationError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("link-analysis")

settings = get_settings()
app = FastAPI(
    title="AI Website Link Analysis API",
    version="1.0.0",
    description=(
        "Analyses a website with an LLM (Google Gemini) and returns competitor, search-query, SEO, "
        "top-services and target-audience insights as structured JSON."
    ),
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
analysis_service = AnalysisService(settings)


# --------------------------------------------------------------------------- rate limiting
RATE_WINDOW_SECONDS = 60
_hits: dict[str, deque] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


def _rate_limited(ip: str) -> bool:
    """Sliding-window per-IP limiter (in memory; use Redis when running several instances)."""
    now = time.time()
    q = _hits[ip]
    while q and now - q[0] > RATE_WINDOW_SECONDS:
        q.popleft()
    if len(q) >= settings.rate_limit_per_minute:
        return True
    q.append(now)
    if len(_hits) > 10_000:  # keep memory bounded: forget idle clients
        for key in [k for k, v in _hits.items() if now - v[-1] > RATE_WINDOW_SECONDS]:
            del _hits[key]
    return False


# --------------------------------------------------------------------------- errors
def error_response(status: int, code: str, message: str, website: str | None = None) -> JSONResponse:
    body = ErrorResponse(website=website, error={"code": code, "message": message})
    return JSONResponse(status_code=status, content=body.model_dump())


@app.exception_handler(RequestValidationError)
async def on_validation_error(_: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    return error_response(422, "INVALID_REQUEST", f"{loc or 'body'}: {first.get('msg', 'invalid request')}")


@app.exception_handler(Exception)
async def on_unhandled(_: Request, exc: Exception):
    logger.exception("Unhandled error: %s", exc)
    return error_response(500, "INTERNAL_ERROR", "An unexpected error occurred")


# --------------------------------------------------------------------------- routes
INDEX_HTML = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def root():
    """Web UI: enter a URL and browse the five analysis sections."""
    return FileResponse(INDEX_HTML)


@app.get("/health", tags=["system"])
async def health():
    return {"status": "ok", "model": settings.gemini_model, "llm_configured": bool(settings.gemini_api_key)}


@app.post(
    "/link-analysis",
    response_model=LinkAnalysisResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid or blocked URL"},
        422: {
            "model": ErrorResponse,
            "description": "Website not analysable (blocked, 404, too little content)",
        },
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        502: {"model": ErrorResponse, "description": "Website or LLM provider failure"},
        504: {"model": ErrorResponse, "description": "Website or LLM timeout"},
    },
    tags=["analysis"],
    summary="Analyse a website with AI",
)
async def link_analysis(payload: LinkAnalysisRequest, request: Request):
    if _rate_limited(_client_ip(request)):
        return error_response(429, "RATE_LIMITED", "Too many requests, please wait a minute", payload.url)
    try:
        return await analysis_service.analyze(payload.url)
    except URLValidationError as exc:
        return error_response(400, exc.code, str(exc), payload.url)
    except FetchError as exc:
        return error_response(exc.status_code, exc.code, exc.message, payload.url)
    except LLMError as exc:
        return error_response(exc.status_code, exc.code, exc.message, payload.url)
