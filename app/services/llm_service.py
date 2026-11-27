"""Gemini client wrapper: structured JSON output, validation, retry and model fallback."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.config import Settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Provider errors worth trying again on another model (404 = model not available for this key).
RETRYABLE_STATUS = {404, 408, 429, 500, 502, 503, 504}


class LLMError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 502):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass
class LLMResult:
    data: BaseModel
    model: str
    fallback_used: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float


@dataclass
class GroundedText:
    text: str
    sources: list[dict]
    input_tokens: int
    output_tokens: int


class GeminiService:
    def __init__(self, settings: Settings):
        if not settings.gemini_api_key:
            raise LLMError("LLM_NOT_CONFIGURED", "GEMINI_API_KEY is not set on the server", 500)
        self.settings = settings
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self._grounding_paused_until = 0.0

    # ------------------------------------------------------------------ helpers
    def cost(self, model: str, inp: int, out: int) -> float:
        """Estimated USD cost from the configured per-1M-token prices."""
        s = self.settings
        if model == s.gemini_fallback_model and model != s.gemini_model:
            pin, pout = s.fallback_price_input_per_m, s.fallback_price_output_per_m
        else:
            pin, pout = s.price_input_per_m, s.price_output_per_m
        return round(inp / 1e6 * pin + out / 1e6 * pout, 6)

    @staticmethod
    def _usage(resp) -> tuple[int, int]:
        u = getattr(resp, "usage_metadata", None)
        if not u:
            return 0, 0
        out = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", 0) or 0)
        return u.prompt_token_count or 0, out

    # ------------------------------------------------------------------ structured call
    async def _call_structured(
        self, model: str, system: str, prompt: str, schema: type[T]
    ) -> tuple[T, int, int]:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.settings.llm_temperature,
            max_output_tokens=self.settings.llm_max_output_tokens,
            response_mime_type="application/json",
            response_schema=schema,
        )
        resp = await asyncio.wait_for(
            self.client.aio.models.generate_content(model=model, contents=prompt, config=config),
            timeout=self.settings.llm_timeout_seconds,
        )
        inp, out = self._usage(resp)
        text = resp.text or ""
        if not text.strip():
            finish = resp.candidates[0].finish_reason if resp.candidates else "unknown"
            raise ValueError(f"Empty LLM response (finish_reason={finish})")
        return schema.model_validate_json(text), inp, out

    async def generate_structured(self, system: str, prompt: str, schema: type[T]) -> LLMResult:
        """Call the primary model, falling back to the secondary one. Raises LLMError on failure.

        * Overload / rate limit / timeout / missing model -> go straight to the fallback model.
        * Invalid or empty JSON -> retry the same model once, then the fallback model.
        """
        s = self.settings
        attempts = [(s.gemini_model, False), (s.gemini_model, False)]
        if s.gemini_fallback_model and s.gemini_fallback_model != s.gemini_model:
            attempts.append((s.gemini_fallback_model, True))

        last_exc: Exception | None = None
        i = 0
        while i < len(attempts):
            model, is_fallback = attempts[i]
            try:
                data, inp, out = await self._call_structured(model, system, prompt, schema)
                return LLMResult(
                    data=data,
                    model=model,
                    fallback_used=is_fallback,
                    input_tokens=inp,
                    output_tokens=out,
                    cost_usd=self.cost(model, inp, out),
                )
            except genai_errors.APIError as exc:
                last_exc = exc
                logger.warning("Gemini %s attempt %d failed: %s %s", model, i + 1, exc.code, exc.message)
                if exc.code in (400, 401, 403) and "API key" in str(exc):
                    raise LLMError(
                        "LLM_AUTH_FAILED", "The LLM API key is invalid or unauthorised", 500
                    ) from exc
                if exc.code not in RETRYABLE_STATUS:
                    break
                if not is_fallback:  # retrying an overloaded model rarely helps
                    i = len(attempts) - 1
                    continue
            except TimeoutError as exc:
                last_exc = exc
                logger.warning("Gemini %s attempt %d timed out", model, i + 1)
                if not is_fallback:
                    i = len(attempts) - 1
                    continue
            except (ValidationError, ValueError) as exc:
                # Bad/empty JSON is usually a one-off: retry the same model once, then fall back.
                last_exc = exc
                logger.warning("Gemini %s attempt %d failed: %s", model, i + 1, type(exc).__name__)
            i += 1
            if i < len(attempts):
                await asyncio.sleep(0.5 * i)

        if isinstance(last_exc, TimeoutError):
            raise LLMError("LLM_TIMEOUT", "The AI model did not respond in time. Please retry.", 504)
        if isinstance(last_exc, (ValidationError, ValueError)):
            raise LLMError(
                "LLM_INVALID_OUTPUT", "The AI model returned output that failed schema validation", 502
            )
        if isinstance(last_exc, genai_errors.APIError) and last_exc.code == 429:
            raise LLMError(
                "LLM_RATE_LIMITED", "The AI provider rate limit was reached. Please retry shortly.", 503
            )
        raise LLMError("LLM_UNAVAILABLE", "The AI analysis service is currently unavailable", 502)

    # ------------------------------------------------------------------ grounded search call
    async def grounded_search(self, prompt: str) -> GroundedText | None:
        """Free-text call with Google Search grounding. Best effort: returns None on failure."""
        if time.time() < self._grounding_paused_until:
            return None
        try:
            resp = await asyncio.wait_for(
                self.client.aio.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        temperature=0.2,
                    ),
                ),
                timeout=self.settings.llm_timeout_seconds,
            )
        except Exception as exc:
            if isinstance(exc, genai_errors.APIError) and exc.code == 429:
                # e.g. free tier without grounding quota: stop wasting latency for 10 minutes
                self._grounding_paused_until = time.time() + 600
            logger.warning("Grounded competitor search failed: %s", str(exc)[:200])
            return None

        sources: list[dict] = []
        try:
            gm = resp.candidates[0].grounding_metadata
            for chunk in (gm.grounding_chunks or []) if gm else []:
                if chunk.web and chunk.web.uri:
                    sources.append({"title": chunk.web.title or "", "url": chunk.web.uri})
        except (AttributeError, IndexError):
            pass
        inp, out = self._usage(resp)
        return GroundedText(text=resp.text or "", sources=sources[:10], input_tokens=inp, output_tokens=out)
