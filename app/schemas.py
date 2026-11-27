"""Pydantic models.

Two groups:
* ``LLM*`` models describe exactly what the LLM must return. They are passed to Gemini as
  ``response_schema`` (constrained decoding) and re-validated with Pydantic afterwards.
  They intentionally avoid default values / dicts because Gemini's schema subset does not
  support them.
* API request / response models wrap the LLM output with metadata.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Platform = Literal["Google", "Facebook", "Instagram", "LinkedIn", "X"]
Confidence = Literal["high", "medium", "low"]


# --------------------------------------------------------------------------- LLM output
class LLMBrand(BaseModel):
    name: str
    category: str
    summary: str = Field(description="2-3 sentence business overview grounded in the website")
    location: str = Field(description="HQ / served region if stated on the site, else 'Not specified'")


class LLMBrandSnapshot(BaseModel):
    main_service: str
    target_market: str
    key_strength: str
    opportunity: str


class LLMCompetitor(BaseModel):
    name: str
    website: str = Field(description="Homepage URL if known, else 'Unknown'")
    main_service: str
    target_market: str
    strengths: list[str]
    weaknesses_or_gaps: list[str]
    source: Literal["web_research", "mentioned_on_website", "ai_suggested"] = Field(
        description="web_research only if the competitor appears in the provided WEB RESEARCH notes"
    )
    confidence: Confidence


class LLMCompetitorAnalysis(BaseModel):
    brand_overview: str
    main_business_category: str
    main_products_services: list[str]
    brand_snapshot: LLMBrandSnapshot
    competitors: list[LLMCompetitor]
    brand_competitive_advantages: list[str]
    market_positioning_opportunities: list[str]


class LLMSearchQuery(BaseModel):
    query: str
    platforms: list[Platform]
    intent: str = Field(description="e.g. Service Search, Business Discovery, Inspiration, B2B Search")
    business_relevance: str
    target_audience: str


class LLMContentIdea(BaseModel):
    content_type: str = Field(
        description="Service page, Industry page, FAQ, Blog post, Location page, Article"
    )
    title: str
    target_keyword: str
    purpose: str


class LLMSEO(BaseModel):
    primary_keyword: str
    secondary_keywords: list[str]
    long_tail_keywords: list[str]
    business_keywords: list[str]
    current_title_assessment: str
    recommended_title: str = Field(description="Max ~60 characters, includes the primary keyword")
    title_structure: str = Field(description="Pattern used, e.g. 'Primary Keyword | Benefit | Brand'")
    current_meta_description_assessment: str
    meta_description: str = Field(description="140-160 characters, human friendly, includes keywords")
    supporting_content: list[LLMContentIdea]
    technical_observations: list[str]


class LLMService(BaseModel):
    name: str
    description: str
    target_industry: str
    target_customer: str
    main_benefit: str
    source: Literal["website_content", "inferred"]
    evidence: str = Field(
        description="Short quote/heading from the website supporting this, or why it was inferred"
    )


class LLMAudienceSegment(BaseModel):
    audience: str
    business_type: str
    requirement: str


class LLMTargetAudience(BaseModel):
    primary_audience: list[str]
    secondary_audience: list[str]
    industries: list[str]
    business_types: list[str]
    customer_profiles: list[str]
    geographic_focus: str
    customer_needs: list[str]
    customer_challenges: list[str]
    customer_interests: list[str]
    marketing_segments: list[LLMAudienceSegment]


class LLMAnalysis(BaseModel):
    brand: LLMBrand
    competitor_analysis: LLMCompetitorAnalysis
    target_search_queries: list[LLMSearchQuery]
    seo_improvements: LLMSEO
    top_services: list[LLMService]
    target_audience: LLMTargetAudience
    data_quality_notes: list[str] = Field(
        description="Caveats: thin content, inferred items, anything the model was unsure about"
    )


# --------------------------------------------------------------------------- API
class LinkAnalysisRequest(BaseModel):
    url: str = Field(..., examples=["https://example.com"], max_length=2048)

    @field_validator("url")
    @classmethod
    def strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("url must not be empty")
        return v


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class AnalysisMeta(BaseModel):
    model: str
    fallback_used: bool = False
    cached: bool = False
    pages_analyzed: list[str] = []
    content_chars_sent: int = 0
    fetch_time_ms: int = 0
    llm_time_ms: int = 0
    total_time_ms: int = 0
    token_usage: TokenUsage = TokenUsage()
    estimated_cost_usd: float = 0.0
    competitor_research_sources: list[dict[str, str]] = []
    disclaimer: str = (
        "Competitors marked 'ai_suggested' are AI-generated suggestions, not verified market research; "
        "'web_research' competitors come from Google Search grounding (see competitor_research_sources). "
        "No search-volume data is reported because no search-volume data source is connected."
    )


class AnalysisSections(BaseModel):
    competitor_analysis: dict[str, Any]
    target_search_queries: list[LLMSearchQuery]
    seo_improvements: LLMSEO
    top_services: list[LLMService]
    target_audience: LLMTargetAudience
    data_quality_notes: list[str] = []


class LinkAnalysisResponse(BaseModel):
    success: Literal[True] = True
    website: str
    final_url: str
    brand: LLMBrand
    analysis: AnalysisSections
    meta: AnalysisMeta


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    success: Literal[False] = False
    website: str | None = None
    error: ErrorDetail
