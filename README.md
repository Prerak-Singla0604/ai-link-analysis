# AI-Powered Website Link Analysis API

A FastAPI service that reads a website, understands it with **Google Gemini**, and returns structured JSON with five sections:

1. **Competitor vs your brand**: brand overview, competitors (each marked with where it came from), strengths and gaps, a comparison table, and positioning opportunities
2. **Top 5 target search queries**: one set covering Google, Facebook, Instagram, LinkedIn and X, with search intent and target audience for each
3. **SEO improvements**: primary, secondary, long-tail and business keywords, an SEO title, a meta description, and supporting content ideas
4. **Top 5 services**: taken from the website content, with anything inferred marked `inferred` and an evidence string for each
5. **Target audience**: primary and secondary audiences, industries, customer profiles, geography, needs, challenges and marketing segments

> **Live demo:** https://ai-link-analysis-kbz1.onrender.com
> **API endpoint:** `POST https://ai-link-analysis-kbz1.onrender.com/link-analysis`
> **API docs (Swagger):** https://ai-link-analysis-kbz1.onrender.com/docs
>
> Hosted on Render's free tier. The first request after about 15 minutes of no traffic can take 30–50 s while the instance wakes up.

**Web UI:** open the live demo link, enter any website URL and browse the five sections in tabs: comparison tables, keyword chips, a search-snippet preview, service cards with evidence quotes, and audience segments. There is also a Raw JSON tab with copy and download.

| Competitors | Search queries | SEO |
|---|---|---|
| ![Competitors](docs/screenshots/ui-2-competitors.png) | ![Search queries](docs/screenshots/ui-3-queries.png) | ![SEO](docs/screenshots/ui-4-seo.png) |
| **Top services** | **Target audience** | **Error handling (SSRF blocked)** |
| ![Services](docs/screenshots/ui-5-services.png) | ![Audience](docs/screenshots/ui-6-audience.png) | ![Error](docs/screenshots/ui-7-error.png) |

```bash
curl -X POST https://ai-link-analysis-kbz1.onrender.com/link-analysis \
  -H "Content-Type: application/json" -d '{"url": "https://www.python.org"}'
```

---

## Contents
- [Architecture](#architecture)
- [Setup & run](#setup--run)
- [API usage](#api-usage)
- [Error handling](#error-handling)
- [Security (SSRF & credentials)](#security)
- [LLM research & recommendation](#llm-platform--model-research)
- [Cost optimisation](#cost-optimisation)
- [Testing](#testing)
- [Deployment](#deployment)
- [Limitations & next steps](#limitations--next-steps)

---

## Architecture

```
POST /link-analysis {url}
        │
        ▼
 validators.py ──► normalise URL ─► scheme/port/host checks ─► DNS resolve ─► reject non-public IPs
        │
        ▼
 website_extractor.py
   • fetch homepage (IP-pinned connection, manual redirects re-validated each hop, 3 MB cap)
   • parse with BeautifulSoup + lxml: title, meta, OG tags, JSON-LD, h1–h3, nav labels,
     de-duplicated body text, footer (address/contact)
   • pick up to 2 high-value sub-pages (services / about / products …) and fetch them concurrently
   • assemble one ~24k-char document (≈6k tokens): homepage 55% of the budget, sub-pages share the rest
        │
        ▼
 competitor_service.py (optional, on by default)
   • one Gemini call with Google Search grounding → real competitors + source URLs
        │
        ▼
 llm_service.py
   • one Gemini call that returns the whole analysis, with response_schema = Pydantic model
     (the model can only produce JSON that fits the schema)
   • the result is validated again with Pydantic → retry once → fall back to a second model
        │
        ▼
 analysis_service.py
   • post-processing: competitor sources checked against the research notes, own brand removed
     from the competitor list, lists trimmed to 5, comparison table built
   • in-memory TTL cache + merging of simultaneous requests for the same URL
        │
        ▼
 JSON response {success, website, brand, analysis{5 sections}, meta{model, tokens, cost, timings}}
```

**Design decisions**
- **One structured LLM call instead of five.** The model reads the site once and writes all five sections with the same understanding. This makes it about 5× cheaper on input tokens and keeps latency low.
- **Schema-constrained output** (`response_schema`) followed by **Pydantic validation**. Malformed JSON is close to impossible, and anything that slips through is caught and retried.
- **Honest competitor labels.** `web_research` means the competitor was found through Google Search grounding, `mentioned_on_website` means the site itself names it, and `ai_suggested` means it came from the model's general knowledge. A model's claim of `web_research` is accepted only if that competitor's name actually appears in the grounded research notes.
- **No invented metrics.** The prompt forbids search volumes, rankings and traffic numbers, and the response `meta.disclaimer` says so.

```
app/
├── main.py                  # FastAPI app, routes, error handlers, rate limiting
├── static/index.html        # web UI served at / (vanilla HTML/JS, no build step)
├── config.py                # env-driven settings (pydantic-settings)
├── schemas.py               # LLM output schema + API request/response models
├── services/
│   ├── website_extractor.py # safe fetching + HTML → LLM document
│   ├── llm_service.py       # Gemini structured output, retry, fallback, grounding
│   ├── analysis_service.py  # orchestration, prompt, cache
│   └── competitor_service.py# grounded competitor research + post-processing
└── utils/validators.py      # URL validation & SSRF protection
scripts/benchmark.py         # measures latency / tokens / cost / validity per model
scripts/list_models.py       # lists Gemini models available to your key
tests/test_link_analysis.py  # 44 offline tests (HTTP + LLM mocked)
```

---

## Setup & run

Requires Python 3.11 or newer and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/<you>/ai-link-analysis.git && cd ai-link-analysis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then set GEMINI_API_KEY
python -m scripts.list_models # optional: confirm the model names available to your key

uvicorn app.main:app --host 0.0.0.0 --port 4000
```

Web UI: <http://localhost:4000/> · Swagger UI: <http://localhost:4000/docs> · Health check: <http://localhost:4000/health>

Or with Docker:
```bash
docker build -t link-analysis . && docker run -p 4000:4000 --env-file .env link-analysis
```

### Configuration (`.env`)
| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | – | Required |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary model |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.1-flash-lite` | Used when the primary model is overloaded, rate-limited, times out or returns invalid output |
| `ENABLE_COMPETITOR_RESEARCH` | `true` | Google-Search-grounded competitor discovery |
| `PRICE_*_PER_M` | see `.env.example` | Used only for the cost estimate in `meta.estimated_cost_usd` |
| `RATE_LIMIT_PER_MINUTE` | `10` | Per-IP rate limit |
| `CACHE_TTL_SECONDS` | `21600` | How long analysed URLs stay cached (6 hours) |

---

## API usage

```bash
curl -X POST http://localhost:4000/link-analysis \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.python.org"}'
```

**Real responses** saved from the running API: [`stripe.com`](docs/samples/response_stripe_com.json) · [`freshworks.com`](docs/samples/response_freshworks_com.json) · [`notion.so`](docs/samples/response_notion_so.json) · [SSRF blocked](docs/samples/error_ssrf_blocked.json) · [invalid URL](docs/samples/error_invalid_url.json) · [server log](docs/samples/server_log.txt)

Excerpt from the real stripe.com response:
```
brand: Stripe — Financial Services and Payment Processing Platform
competitors: PayPal, Adyen, Razorpay (ai_suggested)
services: Payments · Stripe Billing · Stripe Connect · Stripe Radar · Stripe Professional Services
meta: gemini-3.5-flash-lite · 10.6 s · 4,640 in / 3,180 out tokens · $0.0093
```

<details>
<summary><b>Response structure</b></summary>

```json
{
  "success": true,
  "website": "https://www.python.org",
  "final_url": "https://www.python.org/",
  "brand": {
    "name": "Python Software Foundation (Python.org)",
    "category": "Open-source programming language",
    "summary": "...",
    "location": "Not specified"
  },
  "analysis": {
    "competitor_analysis": {
      "brand_overview": "...",
      "main_business_category": "...",
      "main_products_services": ["..."],
      "brand_snapshot": {"main_service": "...", "target_market": "...", "key_strength": "...", "opportunity": "..."},
      "competitors": [
        {"name": "...", "website": "...", "main_service": "...", "target_market": "...",
         "strengths": ["..."], "weaknesses_or_gaps": ["..."], "source": "web_research", "confidence": "high"}
      ],
      "strengths": ["..."],
      "opportunities": ["..."],
      "brand_competitive_advantages": ["..."],
      "market_positioning_opportunities": ["..."],
      "comparison_table": [
        {"comparison": "Brand Name", "your_brand": "...", "<Competitor A>": "..."},
        {"comparison": "Main Service", "your_brand": "...", "<Competitor A>": "..."}
      ]
    },
    "target_search_queries": [
      {"query": "...", "platforms": ["Google", "LinkedIn"], "intent": "Service Search",
       "business_relevance": "...", "target_audience": "..."}
    ],
    "seo_improvements": {
      "primary_keyword": "...", "secondary_keywords": [], "long_tail_keywords": [], "business_keywords": [],
      "current_title_assessment": "...", "recommended_title": "...", "title_structure": "...",
      "current_meta_description_assessment": "...", "meta_description": "...",
      "supporting_content": [{"content_type": "FAQ", "title": "...", "target_keyword": "...", "purpose": "..."}],
      "technical_observations": []
    },
    "top_services": [
      {"name": "...", "description": "...", "target_industry": "...", "target_customer": "...",
       "main_benefit": "...", "source": "website_content", "evidence": "..."}
    ],
    "target_audience": {
      "primary_audience": [], "secondary_audience": [], "industries": [], "business_types": [],
      "customer_profiles": [], "geographic_focus": "...", "customer_needs": [], "customer_challenges": [],
      "customer_interests": [], "marketing_segments": [{"audience": "...", "business_type": "...", "requirement": "..."}]
    },
    "data_quality_notes": []
  },
  "meta": {
    "model": "gemini-3.5-flash-lite",
    "fallback_used": false,
    "cached": false,
    "pages_analyzed": ["https://www.python.org/", "https://www.python.org/about/"],
    "content_chars_sent": 5986,
    "fetch_time_ms": 500,
    "llm_time_ms": 0,
    "total_time_ms": 0,
    "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    "estimated_cost_usd": 0.0,
    "competitor_research_sources": [{"title": "...", "url": "..."}],
    "disclaimer": "Competitors marked 'ai_suggested' are AI-generated suggestions ..."
  }
}
```
</details>

Screenshots are in [`docs/screenshots/`](docs/screenshots/). The server log is in [`docs/samples/server_log.txt`](docs/samples/server_log.txt).

---

## Error handling

Every error uses the same structure:

```json
{"success": false, "website": "http://127.0.0.1", "error": {"code": "BLOCKED_URL", "message": "URL resolves to a private, loopback or otherwise non-public address"}}
```

| HTTP | Code | When |
|---|---|---|
| 400 | `INVALID_URL` | Bad scheme, embedded credentials, malformed URL or hostname |
| 400 | `BLOCKED_URL` | Private, loopback, link-local or metadata IP, internal hostname, or a non-web port |
| 400 | `DNS_RESOLUTION_FAILED` | The domain does not resolve |
| 422 | `INVALID_REQUEST` | Request body is missing `url` or is malformed |
| 422 | `SITE_ACCESS_RESTRICTED` | Site returned 401/403/429/503 (bot protection) |
| 422 | `PAGE_NOT_FOUND` / `UNSUPPORTED_CONTENT` / `TOO_MANY_REDIRECTS` | – |
| 422 | `INSUFFICIENT_CONTENT` | Too little readable text (JS-only site, image-only site) |
| 429 | `RATE_LIMITED` | Per-IP limit exceeded |
| 502 | `SITE_UNREACHABLE` / `SITE_UNAVAILABLE` / `LLM_UNAVAILABLE` / `LLM_INVALID_OUTPUT` | Upstream failure |
| 503 | `LLM_RATE_LIMITED` | Gemini quota exceeded |
| 504 | `SITE_TIMEOUT` / `LLM_TIMEOUT` | Timeouts |

When the site is too thin to analyse, the API returns `INSUFFICIENT_CONTENT` rather than asking the LLM to guess. That avoids generic, made-up output.

---

## Security

**SSRF protection** (`app/utils/validators.py`, `website_extractor.safe_fetch`)
- Only `http`/`https` on ports 80, 443, 8080 or 8443. URLs with embedded credentials are rejected.
- Hostnames such as `localhost`, `*.local`, `*.internal` and `metadata.google.internal` are blocked, as are single-label hostnames.
- **Every** resolved address must be public according to `ipaddress.is_global`. This blocks RFC1918 ranges, loopback, link-local `169.254.0.0/16` (cloud metadata), CGNAT `100.64/10`, multicast and reserved ranges, IPv6 ULA and loopback, and IPv4-mapped, 6to4 and Teredo IPv6 forms.
- **Redirects are followed by hand**, and each hop goes through the full check again. A public site cannot bounce the fetcher to `169.254.169.254`.
- **DNS-rebinding defence:** the connection is *pinned* to the IP that was checked. The request goes to the IP directly, with `Host` and TLS SNI set to the original hostname, so certificate checks still pass.
- Responses are capped in size (3 MB), every request has a timeout, and only HTML is processed.

**Credentials:** the API key is read from the environment or `.env` only. `.env` is in `.gitignore` and `.dockerignore`, and only `.env.example` is committed. Per-IP rate limiting protects the LLM budget on the public deployment.

---

## LLM platform & model research

> **All prices were checked against the providers' official pricing and model pages on 27 Nov 2026** (standard paid tier, no batch discount, USD per 1M tokens): [Gemini](https://aistudio.google.com/docs/pricing) · [OpenAI pricing](https://developers.openai.com/api/docs/pricing) and [models](https://developers.openai.com/api/docs/models) · [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing) and [models](https://platform.claude.com/docs/en/about-claude/models/overview). Gemini context windows were also confirmed through the Gemini models API using our key.

### A. Comparison

| Provider | Model | Input / Output (USD per 1M tokens) | Response speed | Accuracy for this task | Context | JSON support | Fit |
|---|---|---|---|---|---|---|---|
| Google | **Gemini 3.5 Flash-Lite** | $0.30 / $2.50 | **Measured: 8.3 s median**, 4/4 succeeded | **Measured**: 4/4 valid, site-specific output | 1,048,576 (confirmed via the models API) | Native `response_schema` (constrained decoding) | ✅ **Primary**: most reliable in testing, low cost, built-in Google Search grounding |
| Google | Gemini 3.1 Flash-Lite | $0.25 / $1.50 | **Measured: 13.9 s median**, 3/4 succeeded (one 503 overload) | **Measured**: 3/3 valid | 1,048,576 (confirmed) | Native `response_schema` | ✅ **Fallback**: about 45% cheaper, but overloaded more often in testing |
| Google | Gemini 3.8 Flash | $0.75 / $3.75 (promotional until 31 Dec 2026, then $1.50 / $7.50) | **Measured: 0/4**. Every call returned 503 "high demand" on 27 Nov 2026 | Could not be measured | 1,048,576 (confirmed) | Native `response_schema` | ⚠️ Stronger tier on paper, but unavailable when tested. Not used |
| OpenAI | GPT-6 Luna (`gpt-6-luna`) | $0.10 / $0.50 (cached input $0.01) | Not measured (no key) | Not measured | 1.05M (922K max input), 128K max output | Structured Outputs (JSON schema) | Strong alternative: lowest listed price alongside Haiku 5.5. No built-in web search in the same call |
| OpenAI | GPT-5.4 mini | $0.75 / $4.50 (cached input $0.075) | Not measured (no key) | Not measured | 400K (272K max input), 128K max output | Structured Outputs (JSON schema) | Works, but costs more than Gemini 3.5 Flash-Lite with no clear advantage for this task |
| Anthropic | Claude Haiku 5.5 | $0.10 / $0.50 for prompts ≤100K tokens ($0.50 / $2.50 above). Our prompts are under 8K | Not measured (no key) | Not measured | 1M, 128K max output | JSON-schema tool use | Strong alternative: lowest listed price. Worth benchmarking |
| Anthropic | Claude Sonnet 5.5 | $2 / $10 | Not measured | Not measured | 1M | JSON-schema tool use | Higher-quality tier, but about 7× the cost of Flash-Lite. Too expensive for this workload |
| Google | Gemini 2.5 Flash-Lite | $0.10 / $0.40 | Not benchmarked | – | 1,048,576 (confirmed) | Native `response_schema` | ❌ Previous generation; not benchmarked |

### B. Measured results (this project)

Measured with [`scripts/benchmark.py`](scripts/benchmark.py), which runs the **exact production prompt and schema** on real websites and records latency, tokens, cost, whether the JSON validated, and output counts.

Measured on **27 Nov 2026** over 4 real websites (python.org, stripe.com, notion.so, freshworks.com). canva.com was skipped because its bot protection returned 403. Competitor research was off, so all models got identical input. Free-tier API key.

| Model | Valid JSON / successful calls | Median latency (s) | Avg input tokens | Avg output tokens | Avg cost / analysis | Avg competitors | 5 queries & 5 services |
|---|---|---|---|---|---|---|---|
| **gemini-3.5-flash-lite** | **4/4** | **8.3** | 3,458 | 3,001 | **$0.0085** | 3.0 | 4/4 |
| gemini-3.1-flash-lite | 3/4 (1× 503 overload) | 13.9 | 3,681 | 2,564 | $0.0048 | 3.0 | 3/3 |
| gemini-3.8-flash | 0/4 (all 503 "high demand") | – | – | – | – | – | – |

Reproduce with `python -m scripts.benchmark --models gemini-3.5-flash-lite gemini-3.1-flash-lite gemini-3.8-flash --urls https://www.python.org https://stripe.com https://www.notion.so https://www.freshworks.com`.

What was checked: whether the schema validated, latency, tokens and cost, and whether the output contained the required counts (5 queries, 5 services, at least 3 competitors). A spot check confirmed the output uses the real brand, products and wording (see `docs/samples/`), but this is **not** a formal accuracy benchmark. Every successful call returned schema-valid JSON on the first attempt.

Only Gemini models were benchmarked, because only a Gemini key was available. The OpenAI and Anthropic rows are based on published pricing and documentation, **not measurements**. No accuracy claim is made for any model beyond what the benchmark shows.

### C. Token & cost estimate per analysis

| Item | Estimate | How it was derived |
|---|---|---|
| Input tokens | **Measured: 2,800–4,600 (avg 3,458)**. Ceiling about 7k | Content is capped at 24k characters. Real sites used 6–18k characters after cleaning |
| Output tokens | **Measured: 2,860–3,150 (avg 3,001)** | Five sections of concise strings |
| Competitor research call (grounding) | ~0.5–1k in / ~0.4k out, **plus Google Search fees: 5,000 free searches per month (shared across Gemini 3+), then $14 per 1,000** (≈ $0.014 per analysis), with a cap of 1,500 per day. **Not available on the free tier** | Optional. Set `ENABLE_COMPETITOR_RESEARCH=false` to skip it. Beyond the free 5,000, grounding costs more than the analysis itself, so caching matters |
| **Cost on Gemini 3.5 Flash-Lite** | **Measured: $0.008–0.009 per analysis** (≈ $0.85 per 100 sites) | Actual token counts × list price. About 75% of the cost is output tokens |
| Cost on Gemini 3.1 Flash-Lite (fallback) | Measured: ≈ $0.0048 | |
| Response time | **Measured end to end through the API: 9–12 s** (fetching 0.5–3 s, LLM 7–9 s). Cached repeats are instant | `meta.fetch_time_ms`, `meta.llm_time_ms` and `meta.total_time_ms` come back on every request |

Every response also includes the **actual** tokens and estimated cost in `meta`, so the cost of real traffic can be checked directly.

### D. Final recommendation

- **Provider:** Google Gemini
- **Primary model:** `gemini-3.5-flash-lite`
- **Fallback:** `gemini-3.1-flash-lite`. On a 503, 429 or timeout the app switches to it immediately. Invalid JSON gets one retry on the same model first. It runs on a separate model with separate capacity and is cheaper. `gemini-3.8-flash` was the original fallback choice, but it was dropped because every test call failed with 503s. That is the kind of failure a fallback exists to cover.
- **Why:**
  1. **Native constrained JSON output** from a Pydantic schema, with Pydantic validation and a retry as a safety net. The valid-JSON rate is reported in table B.
  2. **Built-in Google Search grounding.** Competitor analysis is the hardest part of this task to do honestly. Grounding returns real competitors with source URLs, so the app does not have to rely on the model's memory.
  3. **Measured best in testing**: 4/4 valid, the fastest median (8.3 s), and about $0.0085 per analysis, with a 1M-token context window. Content size is never a limit, and the app trims content for cost anyway.
  4. One SDK serves both the cheap and the stronger model, so the fallback needs no extra code.
- **Cost trade-off, stated plainly:** on official list prices, **GPT-6 Luna** and **Claude Haiku 5.5** (both $0.10 / $0.50) would cost about **$0.0019 per analysis** with our measured token counts, about 4.5× less than Gemini 3.5 Flash-Lite ($0.0085). Gemini is still the recommendation for this submission because:
  - it is the only option that was **measured** end to end here (no OpenAI or Anthropic key was available), and the brief asks not to claim untested accuracy;
  - it offers **Google Search grounding in the same API**, which is the most direct way to turn AI-suggested competitors into researched ones;
  - at under $0.01 per analysis, the absolute difference is small ($0.85 vs about $0.19 per 100 sites) next to the value of reliable, grounded output.
- **Next step for production:** run `scripts/benchmark.py`, extended with an OpenAI and an Anthropic client, on GPT-6 Luna and Haiku 5.5. If either matches Gemini on validity and the quality spot checks, move the structured analysis call to it and keep Gemini only for grounded competitor research. Expected saving: about 75% of LLM cost.
- **Note on grounding:** Google Search grounding needs a billing-enabled key. On the free tier it returns 429, and the app then pauses grounding for 10 minutes and labels competitors `ai_suggested`. The analysis is never blocked.
- **Balancing accuracy, speed and cost:** use the small model by default and escalate to the stronger model only on failure. Spend tokens on *clean content*, not raw HTML. Use one call instead of five. Cache aggressively. Make the optional research step the main switch for trading cost against credibility.

---

## Cost optimisation

What this app already does:
1. **Cleaning before the LLM:** scripts, styles, SVGs, forms, nav and footer noise are removed, and repeated lines are de-duplicated. Raw HTML is typically 100–500 KB. What gets sent is at most 24k characters (≈6k tokens), usually a **95%+ reduction**.
2. **High-signal fields first:** title, meta and OG tags, JSON-LD, headings and nav labels carry most of the business meaning in very few tokens.
3. **Content budget:** a hard character limit, with the homepage given priority.
4. **One structured call** instead of five, so the content is sent once.
5. **Schema instead of instructions:** `response_schema` removes the need for long "return JSON like this…" examples in the prompt, which keeps the prompt short.
6. **Cache:** a 6-hour TTL keyed on the normalised URL. Simultaneous requests for the same URL share one LLM call.
7. **Escalate only when needed:** the cheap model by default, the stronger model only on failure.
8. **Optional extra call:** grounded research can be switched off.
9. **Cost is visible:** tokens and cost are returned on every response.

Further options for production:
- **Batch API** for bulk or offline analysis, at about 50% of the standard price.
- **Context caching** for the fixed system prompt and schema when request volume is high.
- **Redis cache** shared between instances, plus a content-hash cache key so a site with unchanged content is never analysed twice.
- **Two-stage pipeline:** Flash-Lite extracts facts, and only the strategic sections (competitors, positioning) go to a stronger model.

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q          # 44 tests, all offline
ruff check . && ruff format --check .   # lint + formatting
```

The tests cover URL normalisation, SSRF (private, metadata, IPv6 and mapped addresses, ports, internal hostnames), **redirects to private IPs**, IP pinning, mapping of blocked sites to errors, HTML extraction quality (script removal, de-duplication, JSON-LD, sub-page selection), the content budget, competitor source checks, and API behaviour (success, cache hit, invalid URL, missing body, LLM failure, rate limit), and the LLM retry policy (an overloaded model goes straight to the fallback, invalid JSON is retried on the same model).

---

## Deployment

Any Docker host works. Render example:
1. Push the repository to GitHub, then create a new **Web Service** on Render from it. It detects the `Dockerfile`.
2. Add the `GEMINI_API_KEY` environment variable. `PORT` is injected automatically.
3. The service is then available at `https://<name>.onrender.com/docs`.

Railway and Fly.io work the same way. The container listens on `$PORT`, defaulting to 4000.

---

## Limitations & next steps
- **JavaScript-rendered sites** (React SPAs without SSR) can return thin HTML. The API reports `INSUFFICIENT_CONTENT` in that case. A next step would be a headless-browser fallback (Playwright) running in a sandbox.
- **Bot-protected sites** (Cloudflare challenges and similar) return `SITE_ACCESS_RESTRICTED` or time out. The app deliberately does not try to evade them.
  Some sites also block cloud-datacenter IPs. For example, freshworks.com works from a home connection but returns 403 to the Render deployment.
- **No search-volume data.** Integrating Google Ads Keyword Planner or a third-party SEO API would add real volumes.
- The cache and rate limiter are in-memory, one per process. Use Redis when running more than one instance.
