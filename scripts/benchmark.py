"""Benchmark Gemini models on the real analysis task and write MEASURED results.

For each (model, url): extract once (shared), run the exact production prompt + schema,
record latency, token usage, cost, schema validity and a few quality signals.

Usage:
    python -m scripts.benchmark --models gemini-3.5-flash-lite gemini-3.8-flash \
        --urls https://www.python.org https://stripe.com https://www.notion.so

Prices (USD / 1M tokens) come from PRICES below - update them from
https://ai.google.dev/gemini-api/docs/pricing before publishing results.
"""

import argparse
import asyncio
import json
import statistics
import time
from datetime import date
from pathlib import Path

from app.config import get_settings
from app.schemas import LLMAnalysis
from app.services.analysis_service import SYSTEM_PROMPT, build_user_prompt
from app.services.llm_service import GeminiService
from app.services.website_extractor import extract_website

PRICES = {  # input, output (USD per 1M tokens) - VERIFY on the official pricing page
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
}


async def run_one(base_settings, model, site):
    s = base_settings.model_copy(
        update={
            "gemini_model": model,
            "gemini_fallback_model": model,
            "price_input_per_m": PRICES.get(model, (0, 0))[0],
            "price_output_per_m": PRICES.get(model, (0, 0))[1],
        }
    )
    llm = GeminiService(s)
    t = time.perf_counter()
    try:
        r = await llm.generate_structured(SYSTEM_PROMPT, build_user_prompt(site, None), LLMAnalysis)
        a: LLMAnalysis = r.data
        return {
            "ok": True,
            "latency_s": round(time.perf_counter() - t, 2),
            "in": r.input_tokens,
            "out": r.output_tokens,
            "cost": r.cost_usd,
            "fallback_used": r.fallback_used,
            "competitors": len(a.competitor_analysis.competitors),
            "queries": len(a.target_search_queries),
            "services": len(a.top_services),
            "inferred_services": sum(s.source == "inferred" for s in a.top_services),
            "title_len": len(a.seo_improvements.recommended_title),
            "meta_len": len(a.seo_improvements.meta_description),
            "brand": a.brand.name,
            "sample": a.model_dump(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "latency_s": round(time.perf_counter() - t, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--urls", nargs="+", required=True)
    args = p.parse_args()
    settings = get_settings().model_copy(update={"enable_competitor_research": False})

    sites = {}
    for u in args.urls:
        try:
            sites[u] = await extract_website(u, settings)
        except Exception as exc:
            print(f"skip {u}: {exc}")

    rows, raw = [], {}
    for model in args.models:
        results = []
        for u, site in sites.items():
            res = await run_one(settings, model, site)
            print(model, u, {k: v for k, v in res.items() if k != "sample"})
            results.append(res)
            raw[f"{model} | {u}"] = res
        ok = [r for r in results if r["ok"]]
        if not ok:
            rows.append(f"| {model} | 0/{len(results)} | - | - | - | - | - |")
            continue
        rows.append(
            f"| {model} | {len(ok)}/{len(results)} | {statistics.median(r['latency_s'] for r in ok):.1f} | "
            f"{statistics.mean(r['in'] for r in ok):,.0f} | {statistics.mean(r['out'] for r in ok):,.0f} | "
            f"${statistics.mean(r['cost'] for r in ok):.4f} | "
            f"{statistics.mean(r['competitors'] for r in ok):.1f} |"
        )

    out_dir = Path("benchmarks")
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "raw" / f"{date.today()}.json").write_text(json.dumps(raw, indent=2))
    table = (
        f"Measured on {date.today()} over {len(sites)} websites: {', '.join(sites)}\n\n"
        "| Model | Valid JSON | Median latency (s) | Avg input tokens | Avg output tokens "
        "| Avg cost / analysis | Avg competitors |\n"
        "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n"
    )
    (out_dir / "results.md").write_text(table)
    print("\n" + table)


if __name__ == "__main__":
    asyncio.run(main())
