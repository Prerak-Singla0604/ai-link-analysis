"""Orchestrates extraction -> (optional) competitor research -> single structured LLM call."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict

from app.config import Settings
from app.schemas import (
    AnalysisMeta,
    AnalysisSections,
    LinkAnalysisResponse,
    LLMAnalysis,
    TokenUsage,
)
from app.services import competitor_service
from app.services.llm_service import GeminiService
from app.services.website_extractor import WebsiteContent, extract_website
from app.utils.validators import normalize_url

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior digital-marketing strategist and SEO analyst.
You analyse a company's website content and produce a factual, specific business analysis.

Rules:
- Ground every statement in the WEBSITE CONTENT provided. Use the brand's real name, real
  products/services and real wording. Never produce generic filler that could apply to any company.
- If something is not stated on the site, infer carefully and say it is inferred
  (top_services.source = "inferred"; mention in data_quality_notes).
- Competitors: use companies from the WEB RESEARCH notes when provided (source="web_research").
  Companies named on the website itself use source="mentioned_on_website". Anything else you
  suggest from general knowledge must use source="ai_suggested" with an honest confidence.
  Never invent fake company names. Provide at least 3 competitors when reliable candidates exist.
- NEVER state search volumes, rankings, traffic numbers or market-share figures.
- target_search_queries: exactly 5 queries real customers would type. Each lists every platform among
  Google, Facebook, Instagram, LinkedIn, X where that query genuinely fits. Across the 5 queries, cover
  ALL five platforms at least once, phrasing social queries the way people actually search there
  (short topical / hashtag-style for Instagram and X, professional/B2B for LinkedIn, local or
  community/group style for Facebook).
- top_services: exactly 5, ordered by importance on the site. Prefer services explicitly on the site.
- recommended_title <= 60 characters; meta_description 140-160 characters.
- Write concise, specific bullet-style strings. Use the language English."""


def build_user_prompt(site: WebsiteContent, research_text: str | None) -> str:
    parts = [f"Website URL: {site.final_url}", "", "=== WEBSITE CONTENT (extracted) ===", site.llm_document]
    if research_text:
        parts += [
            "",
            "=== WEB RESEARCH NOTES (Google Search grounded, about competitors) ===",
            research_text[:4000],
        ]
    parts += ["", "Produce the full analysis for this website according to the response schema."]
    return "\n".join(parts)


class TTLCache:
    """Tiny in-memory LRU+TTL cache (per process). Swap for Redis in multi-instance deployments."""

    def __init__(self, ttl: int, max_entries: int):
        self.ttl, self.max_entries = ttl, max_entries
        self._data: OrderedDict[str, tuple[float, LinkAnalysisResponse]] = OrderedDict()

    def get(self, key: str) -> LinkAnalysisResponse | None:
        item = self._data.get(key)
        if not item:
            return None
        ts, value = item
        if time.time() - ts > self.ttl:
            self._data.pop(key, None)
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: str, value: LinkAnalysisResponse) -> None:
        self._data[key] = (time.time(), value)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)


class AnalysisService:
    def __init__(self, settings: Settings, llm: GeminiService | None = None):
        self.settings = settings
        self._llm = llm
        self.cache = TTLCache(settings.cache_ttl_seconds, settings.cache_max_entries)
        self._inflight: dict[str, asyncio.Future] = {}

    @property
    def llm(self) -> GeminiService:
        if self._llm is None:
            self._llm = GeminiService(self.settings)
        return self._llm

    @staticmethod
    def cache_key(url: str) -> str:
        return normalize_url(url).rstrip("/")  # scheme/host already lowercased; paths are case-sensitive

    async def analyze(self, url: str) -> LinkAnalysisResponse:
        key = self.cache_key(url)
        cached = self.cache.get(key)
        if cached:
            return cached.model_copy(update={"meta": cached.meta.model_copy(update={"cached": True})})

        # De-duplicate concurrent requests for the same URL (one LLM call, many waiters).
        if key in self._inflight:
            return await asyncio.shield(self._inflight[key])
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._inflight[key] = fut
        try:
            result = await self._analyze_uncached(url)
            self.cache.set(key, result)
            fut.set_result(result)
            return result
        except BaseException as exc:
            # Propagate to any concurrent waiters (incl. client disconnects) so none hang.
            if isinstance(exc, asyncio.CancelledError):
                fut.cancel()
            else:
                fut.set_exception(exc)
                fut.exception()  # mark retrieved so asyncio doesn't warn when nobody else waits
            raise
        finally:
            self._inflight.pop(key, None)

    async def _analyze_uncached(self, url: str) -> LinkAnalysisResponse:
        t0 = time.perf_counter()
        site = await extract_website(url, self.settings)
        t_fetch = time.perf_counter()

        research = None
        if self.settings.enable_competitor_research:
            research = await competitor_service.research_competitors(self.llm, site)

        result = await self.llm.generate_structured(
            SYSTEM_PROMPT, build_user_prompt(site, research.text if research else None), LLMAnalysis
        )
        analysis: LLMAnalysis = result.data  # type: ignore[assignment]

        competitor_block = competitor_service.post_process(analysis, research)

        in_tok = result.input_tokens + (research.input_tokens if research else 0)
        out_tok = result.output_tokens + (research.output_tokens if research else 0)
        research_cost = (
            self.llm.cost(self.settings.gemini_model, research.input_tokens, research.output_tokens)
            if research
            else 0.0
        )
        t_end = time.perf_counter()

        logger.info(
            "Analysed %s model=%s tokens_in=%d tokens_out=%d total_ms=%d",
            site.final_url,
            result.model,
            in_tok,
            out_tok,
            int((t_end - t0) * 1000),
        )
        return LinkAnalysisResponse(
            website=url,
            final_url=site.final_url,
            brand=analysis.brand,
            analysis=AnalysisSections(
                competitor_analysis=competitor_block,
                target_search_queries=analysis.target_search_queries[:5],
                seo_improvements=analysis.seo_improvements,
                top_services=analysis.top_services[:5],
                target_audience=analysis.target_audience,
                data_quality_notes=analysis.data_quality_notes,
            ),
            meta=AnalysisMeta(
                model=result.model,
                fallback_used=result.fallback_used,
                pages_analyzed=[p.url for p in site.pages],
                content_chars_sent=len(site.llm_document),
                fetch_time_ms=int((t_fetch - t0) * 1000),
                llm_time_ms=int((t_end - t_fetch) * 1000),
                total_time_ms=int((t_end - t0) * 1000),
                token_usage=TokenUsage(
                    input_tokens=in_tok, output_tokens=out_tok, total_tokens=in_tok + out_tok
                ),
                estimated_cost_usd=round(result.cost_usd + research_cost, 6),
                competitor_research_sources=research.sources if research else [],
            ),
        )
