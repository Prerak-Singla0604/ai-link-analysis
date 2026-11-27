"""Competitor research (optional, Google Search grounded) and post-processing."""

from __future__ import annotations

import re
from typing import Any

from app.schemas import LLMAnalysis
from app.services.llm_service import GeminiService, GroundedText
from app.services.website_extractor import WebsiteContent


def brand_hint(site: WebsiteContent) -> str:
    home = site.homepage
    name = home.og.get("og:site_name") or home.title or site.final_url
    desc = home.meta_description or home.og.get("og:description") or " ".join(home.headings[:3])
    return f"{name} ({site.final_url}) - {desc}"[:600]


def research_prompt(site: WebsiteContent) -> str:
    return (
        "Use Google Search to identify 3 to 5 real, currently operating DIRECT competitors of the "
        f"following business:\n{brand_hint(site)}\n\n"
        "Competitors must offer similar products/services to a similar customer base and region. "
        "For each give: name, homepage URL, one line on what they offer and who they serve, one notable "
        "strength. Only list companies you found in search results. Answer as a short plain-text list."
    )


async def research_competitors(llm: GeminiService, site: WebsiteContent) -> GroundedText | None:
    result = await llm.grounded_search(research_prompt(site))
    if result and result.text.strip():
        return result
    return None


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def post_process(analysis: LLMAnalysis, research: GroundedText | None) -> dict[str, Any]:
    """Clean competitors, enforce honest source labels, and add a comparison table."""
    ca = analysis.competitor_analysis
    brand_key = _norm(analysis.brand.name)
    research_text = _norm(research.text) if research else ""

    cleaned, seen = [], set()
    for comp in ca.competitors:
        key = _norm(comp.name)
        if not key or key in seen or (brand_key and (key == brand_key)):
            continue
        seen.add(key)
        # Never claim web research unless the name actually appears in the grounded notes.
        if comp.source == "web_research" and key not in research_text:
            comp.source = "ai_suggested"
        cleaned.append(comp)
    ca.competitors = cleaned[:6]

    snap = ca.brand_snapshot
    table = [
        {
            "comparison": "Brand Name",
            "your_brand": analysis.brand.name,
            **{c.name: c.name for c in ca.competitors},
        },
        {
            "comparison": "Main Service",
            "your_brand": snap.main_service,
            **{c.name: c.main_service for c in ca.competitors},
        },
        {
            "comparison": "Target Market",
            "your_brand": snap.target_market,
            **{c.name: c.target_market for c in ca.competitors},
        },
        {
            "comparison": "Key Strength",
            "your_brand": snap.key_strength,
            **{c.name: (c.strengths[0] if c.strengths else "-") for c in ca.competitors},
        },
        {
            "comparison": "Gap / Opportunity",
            "your_brand": snap.opportunity,
            **{c.name: (c.weaknesses_or_gaps[0] if c.weaknesses_or_gaps else "-") for c in ca.competitors},
        },
    ]
    out = ca.model_dump()
    # Keys from the assignment's example response, kept alongside the more descriptive names.
    out = {
        "brand_overview": out.pop("brand_overview"),
        "competitors": out.pop("competitors"),
        "strengths": list(ca.brand_competitive_advantages),
        "opportunities": list(ca.market_positioning_opportunities),
        **out,
        "comparison_table": table,
    }
    return out
