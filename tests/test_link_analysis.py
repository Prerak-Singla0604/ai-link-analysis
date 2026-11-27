"""Offline tests: no network or API key needed (LLM and HTTP are mocked)."""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.schemas import LLMAnalysis
from app.services import analysis_service as analysis_module
from app.services.analysis_service import AnalysisService
from app.services.competitor_service import post_process
from app.services.llm_service import GroundedText, LLMError, LLMResult
from app.services.website_extractor import (
    FetchError,
    WebsiteContent,
    build_llm_document,
    parse_page,
    pick_subpages,
    safe_fetch,
)
from app.utils.validators import URLValidationError, is_public_ip, normalize_url, resolve_and_validate

SAMPLE_HTML = b"""<!doctype html><html lang="en"><head>
<title>Acme Web Studio | Web Development for Startups</title>
<meta name="description" content="Acme builds fast websites and e-commerce stores for startups in Pune.">
<meta property="og:site_name" content="Acme Web Studio">
<script type="application/ld+json">{"@context":"https://schema.org","@type":"Organization",
"name":"Acme Web Studio",
"address":{"addressLocality":"Pune"}}</script>
<script>var tracking = 1;</script><style>body{color:red}</style></head>
<body><header><nav><a href="/">Home</a><a href="/services">Our Services</a><a href="/about-us">About Us</a>
<a href="/blog/post-1">Blog</a><a href="https://twitter.com/acme">Twitter</a></nav></header>
<main><h1>Websites that grow your startup</h1><h2>Custom Web Development</h2>
<p>We design and build custom websites using React and Next.js for early-stage startups.</p>
<h2>E-commerce Stores</h2><p>Shopify and WooCommerce stores that convert visitors into customers.</p>
<p>We design and build custom websites using React and Next.js for early-stage startups.</p>
<p>Read more</p></main>
<footer>Acme Web Studio, Baner Road, Pune, India. hello@acme.test</footer></body></html>"""


def sample_analysis(**overrides) -> LLMAnalysis:
    data = {
        "brand": {
            "name": "Acme Web Studio",
            "category": "Web Development",
            "summary": "Builds websites.",
            "location": "Pune, India",
        },
        "competitor_analysis": {
            "brand_overview": "Startup-focused web studio",
            "main_business_category": "Web Development",
            "main_products_services": ["Custom websites", "E-commerce"],
            "brand_snapshot": {
                "main_service": "Web Development",
                "target_market": "Startups",
                "key_strength": "Modern stack",
                "opportunity": "Case studies",
            },
            "competitors": [
                {
                    "name": "Pixel Co",
                    "website": "https://pixel.test",
                    "main_service": "Web design",
                    "target_market": "SMBs",
                    "strengths": ["Brand"],
                    "weaknesses_or_gaps": ["Pricey"],
                    "source": "web_research",
                    "confidence": "high",
                },
                {
                    "name": "Made Up Labs",
                    "website": "Unknown",
                    "main_service": "Apps",
                    "target_market": "Enterprise",
                    "strengths": ["Scale"],
                    "weaknesses_or_gaps": ["Slow"],
                    "source": "web_research",
                    "confidence": "low",
                },
                {
                    "name": "Acme Web Studio",
                    "website": "Unknown",
                    "main_service": "x",
                    "target_market": "x",
                    "strengths": [],
                    "weaknesses_or_gaps": [],
                    "source": "ai_suggested",
                    "confidence": "low",
                },
            ],
            "brand_competitive_advantages": ["Startup focus"],
            "market_positioning_opportunities": ["Publish case studies"],
        },
        "target_search_queries": [
            {
                "query": f"web development for startups pune {i}",
                "platforms": ["Google", "LinkedIn"],
                "intent": "Service Search",
                "business_relevance": "Core",
                "target_audience": "Founders",
            }
            for i in range(6)
        ],
        "seo_improvements": {
            "primary_keyword": "web development for startups",
            "secondary_keywords": ["next.js agency"],
            "long_tail_keywords": ["affordable web development for startups in pune"],
            "business_keywords": ["shopify store"],
            "current_title_assessment": "Good",
            "recommended_title": "Web Development for Startups | Acme",
            "title_structure": "KW | Brand",
            "current_meta_description_assessment": "OK",
            "meta_description": "x" * 150,
            "supporting_content": [
                {
                    "content_type": "FAQ",
                    "title": "Startup website FAQ",
                    "target_keyword": "startup website cost",
                    "purpose": "Capture questions",
                }
            ],
            "technical_observations": [],
        },
        "top_services": [
            {
                "name": f"Service {i}",
                "description": "d",
                "target_industry": "Tech",
                "target_customer": "Startups",
                "main_benefit": "b",
                "source": "website_content",
                "evidence": "h2",
            }
            for i in range(5)
        ],
        "target_audience": {
            "primary_audience": ["Startup founders"],
            "secondary_audience": ["SMBs"],
            "industries": ["SaaS"],
            "business_types": ["Startups"],
            "customer_profiles": ["Seed-stage founder"],
            "geographic_focus": "Pune, India",
            "customer_needs": ["Fast launch"],
            "customer_challenges": ["Budget"],
            "customer_interests": ["Growth"],
            "marketing_segments": [
                {"audience": "Founders", "business_type": "Startup", "requirement": "MVP site"}
            ],
        },
        "data_quality_notes": [],
    }
    data.update(overrides)
    return LLMAnalysis.model_validate(data)


# --------------------------------------------------------------------------- validators / SSRF
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("example.com", "https://example.com/"),
        ("HTTP://Example.COM/path?q=1#frag", "http://example.com/path?q=1"),
        ("https://example.com:443/", "https://example.com/"),
    ],
)
def test_normalize_url(raw, expected):
    assert normalize_url(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "ftp://example.com",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://user:pass@example.com",
        "",
        "http://exa mple.com",
    ],
)
def test_normalize_rejects(raw):
    with pytest.raises(URLValidationError):
        normalize_url(raw)


@pytest.mark.parametrize(
    "ip,public",
    [
        ("8.8.8.8", True),
        ("127.0.0.1", False),
        ("10.1.2.3", False),
        ("192.168.1.1", False),
        ("172.16.0.1", False),
        ("169.254.169.254", False),
        ("100.64.0.1", False),
        ("0.0.0.0", False),
        ("::1", False),
        ("fd00::1", False),
        ("::ffff:127.0.0.1", False),
        ("2001:4860:4860::8888", True),
    ],
)
def test_is_public_ip(ip, public):
    assert is_public_ip(ip) is public


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://localhost/",
        "http://10.0.0.5/",
        "http://printer.local/",
        "http://8.8.8.8:22/",
        "http://intranet/",
    ],
)
async def test_resolve_blocks_internal(url):
    with pytest.raises(URLValidationError):
        await resolve_and_validate(url)


async def test_redirect_to_private_ip_is_blocked():
    def handler(request: httpx.Request):
        return httpx.Response(302, headers={"location": "http://127.0.0.1/admin"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(URLValidationError) as exc:
            await safe_fetch(client, "http://93.184.215.14/", Settings(gemini_api_key="x"))
    assert exc.value.code == "BLOCKED_URL"


async def test_fetch_pins_ip_and_sends_host_header():
    seen = {}

    def handler(request: httpx.Request):
        seen["host"], seen["url_host"] = request.headers["host"], request.url.host
        return httpx.Response(200, headers={"content-type": "text/html"}, content=SAMPLE_HTML)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        _, body = await safe_fetch(client, "http://93.184.215.14/", Settings(gemini_api_key="x"))
    assert body == SAMPLE_HTML and seen["url_host"] == "93.184.215.14"


async def test_blocked_site_maps_to_friendly_error():
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(403))) as client:
        with pytest.raises(FetchError) as exc:
            await safe_fetch(client, "http://93.184.215.14/", Settings(gemini_api_key="x"))
    assert exc.value.code == "SITE_ACCESS_RESTRICTED"


# --------------------------------------------------------------------------- extraction
def test_parse_page_extracts_business_signal():
    page = parse_page("https://acme.test/", SAMPLE_HTML)
    assert page.title.startswith("Acme Web Studio")
    assert "startups in Pune" in page.meta_description
    assert page.structured_data[0]["name"] == "Acme Web Studio"
    assert "Custom Web Development" in page.headings
    assert "Our Services" in page.nav_items
    assert "Pune" in page.footer_text
    body = " ".join(page.body_text)
    assert "tracking" not in body and "color:red" not in body  # scripts/styles removed
    assert body.count("React and Next.js") == 1  # de-duplicated
    assert "Read more" not in page.body_text  # UI noise dropped


def test_pick_subpages_prefers_services_and_about():
    page = parse_page("https://acme.test/", SAMPLE_HTML)
    subs = pick_subpages(page, 2)
    assert set(subs) == {"https://acme.test/services", "https://acme.test/about-us"}


def test_llm_document_respects_budget():
    page = parse_page("https://acme.test/", SAMPLE_HTML)
    doc = build_llm_document([page, page], 1500)
    assert len(doc) <= 1600 and "PAGE: https://acme.test/" in doc


# --------------------------------------------------------------------------- competitor post-processing
def test_post_process_enforces_honest_sources():
    research = GroundedText(
        text="1. Pixel Co - https://pixel.test", sources=[], input_tokens=0, output_tokens=0
    )
    out = post_process(sample_analysis(), research)
    names = {c["name"]: c["source"] for c in out["competitors"]}
    assert "Acme Web Studio" not in names  # own brand removed
    assert names["Pixel Co"] == "web_research"  # confirmed by research
    assert names["Made Up Labs"] == "ai_suggested"  # not in research -> downgraded
    assert out["comparison_table"][0]["comparison"] == "Brand Name"


# --------------------------------------------------------------------------- API
class FakeLLM:
    def __init__(self, result=None, error=None):
        self.result, self.error, self.calls = result, error, 0

    async def generate_structured(self, system, prompt, schema):
        self.calls += 1
        if self.error:
            raise self.error
        assert "Acme" in prompt  # real website content reaches the LLM
        return LLMResult(
            data=self.result,
            model="fake-model",
            fallback_used=False,
            input_tokens=5000,
            output_tokens=2000,
            cost_usd=0.0065,
        )

    async def grounded_search(self, prompt):
        return None

    def cost(self, *a):
        return 0.0


@pytest.fixture
def client(monkeypatch):
    from app import main

    async def fake_extract(url, settings):
        page = parse_page("https://acme.test/", SAMPLE_HTML)
        return WebsiteContent("https://acme.test/", [page], build_llm_document([page], 5000))

    monkeypatch.setattr(analysis_module, "extract_website", fake_extract)
    fake = FakeLLM(result=sample_analysis())
    svc = AnalysisService(Settings(gemini_api_key="x", enable_competitor_research=False), llm=fake)
    monkeypatch.setattr(main, "analysis_service", svc)
    main._hits.clear()
    return TestClient(main.app), fake, svc


def test_link_analysis_success(client):
    c, fake, _ = client
    r = c.post("/link-analysis", json={"url": "https://acme.test"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["success"] is True and body["brand"]["name"] == "Acme Web Studio"
    a = body["analysis"]
    assert set(a) >= {
        "competitor_analysis",
        "target_search_queries",
        "seo_improvements",
        "top_services",
        "target_audience",
    }
    assert len(a["target_search_queries"]) == 5 and len(a["top_services"]) == 5
    # keys from the assignment's example response
    assert {"brand_overview", "competitors", "strengths", "opportunities"} <= set(a["competitor_analysis"])
    assert {"primary_audience", "secondary_audience", "industries", "customer_needs"} <= set(
        a["target_audience"]
    )
    assert {
        "primary_keyword",
        "secondary_keywords",
        "recommended_title",
        "meta_description",
        "supporting_content",
    } <= set(a["seo_improvements"])
    assert body["meta"]["token_usage"]["input_tokens"] == 5000

    r2 = c.post("/link-analysis", json={"url": "https://acme.test/"})
    assert r2.json()["meta"]["cached"] is True and fake.calls == 1


def test_invalid_url_returns_structured_error(client):
    c, _, _ = client
    r = c.post("/link-analysis", json={"url": "ftp://acme.test"})
    assert r.status_code == 400
    assert r.json() == {
        "success": False,
        "website": "ftp://acme.test",
        "error": {"code": "INVALID_URL", "message": r.json()["error"]["message"]},
    }


def test_missing_body_field(client):
    c, _, _ = client
    r = c.post("/link-analysis", json={})
    assert r.status_code == 422 and r.json()["error"]["code"] == "INVALID_REQUEST"


def test_llm_failure_is_graceful(client):
    c, _, svc = client
    svc._llm = FakeLLM(error=LLMError("LLM_TIMEOUT", "The AI model did not respond in time.", 504))
    r = c.post("/link-analysis", json={"url": "https://other.test"})
    assert r.status_code == 504 and r.json()["error"]["code"] == "LLM_TIMEOUT"


def test_rate_limit(client, monkeypatch):
    from app import main

    c, _, _ = client
    monkeypatch.setattr(main.settings, "rate_limit_per_minute", 2)
    codes = [c.post("/link-analysis", json={"url": "https://acme.test"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


# --------------------------------------------------------------------------- LLM retry / fallback policy
def _gemini_with(monkeypatch, outcomes):
    """GeminiService whose model calls pop results/exceptions from `outcomes`, recording models used."""
    from app.services.llm_service import GeminiService

    svc = GeminiService(Settings(gemini_api_key="x", gemini_model="primary", gemini_fallback_model="backup"))
    calls = []

    async def fake_call(model, system, prompt, schema):
        calls.append(model)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome, 100, 50

    monkeypatch.setattr(svc, "_call_structured", fake_call)

    async def no_sleep(*_):
        return None

    monkeypatch.setattr("app.services.llm_service.asyncio.sleep", no_sleep)
    return svc, calls


async def test_overloaded_model_goes_straight_to_fallback(monkeypatch):
    from google.genai import errors as genai_errors

    overloaded = genai_errors.APIError(503, {"error": {"message": "high demand"}})
    svc, calls = _gemini_with(monkeypatch, [overloaded, sample_analysis()])
    result = await svc.generate_structured("sys", "prompt", LLMAnalysis)
    assert calls == ["primary", "backup"] and result.fallback_used and result.model == "backup"


async def test_invalid_json_retries_same_model_first(monkeypatch):
    svc, calls = _gemini_with(monkeypatch, [ValueError("bad json"), sample_analysis()])
    result = await svc.generate_structured("sys", "prompt", LLMAnalysis)
    assert calls == ["primary", "primary"] and not result.fallback_used


async def test_all_attempts_fail_raises_llm_error(monkeypatch):
    svc, calls = _gemini_with(monkeypatch, [TimeoutError(), TimeoutError()])
    with pytest.raises(LLMError) as exc:
        await svc.generate_structured("sys", "prompt", LLMAnalysis)
    assert calls == ["primary", "backup"] and exc.value.code == "LLM_TIMEOUT"


def test_root_serves_web_ui(client):
    c, _, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/link-analysis" in r.text
