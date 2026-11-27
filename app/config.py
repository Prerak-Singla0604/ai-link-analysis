"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM ---
    gemini_api_key: str = Field(default="", description="Google AI Studio API key")
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str = "gemini-3.1-flash-lite"
    llm_temperature: float = 0.3
    llm_timeout_seconds: float = 40.0
    llm_max_output_tokens: int = 8192
    # Extra Google-Search-grounded call that finds real competitors with source URLs.
    # Adds ~3-6 s and grounding fees; set false for the cheapest/fastest mode.
    enable_competitor_research: bool = True

    # Pricing (USD per 1M tokens) used only for the per-request cost estimate in the
    # response `meta`. Keep in sync with https://ai.google.dev/gemini-api/docs/pricing
    price_input_per_m: float = 0.30
    price_output_per_m: float = 2.50
    fallback_price_input_per_m: float = 0.25
    fallback_price_output_per_m: float = 1.50

    # --- Fetching / extraction ---
    fetch_timeout_seconds: float = 12.0
    max_response_bytes: int = 3_000_000
    max_redirects: int = 5
    max_subpages: int = 2
    max_content_chars: int = 24_000  # ~6k tokens sent to the LLM
    min_content_chars: int = 200
    user_agent: str = "Mozilla/5.0 (compatible; LinkAnalysisBot/1.0)"

    # --- API protection ---
    cache_ttl_seconds: int = 6 * 60 * 60
    cache_max_entries: int = 500
    rate_limit_per_minute: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
