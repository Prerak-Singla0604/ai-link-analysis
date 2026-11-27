"""Fetch a website safely and turn it into compact, LLM-ready text.

Pipeline
--------
1. ``safe_fetch`` - SSRF-checked fetch. Redirects are followed manually so every hop is
   re-validated, and each connection is pinned to the validated IP (Host header + TLS SNI
   keep virtual hosting and certificate checks working). Responses are size-capped.
2. ``parse_page`` - BeautifulSoup extraction of the signal that matters for business
   analysis: title, meta/OG tags, JSON-LD (Organization / LocalBusiness / Product),
   headings, navigation labels, de-duplicated body text and footer (address/contact).
3. ``extract_website`` - fetches the homepage plus up to N high-value sub-pages
   (about / services / products ...) concurrently and assembles a size-budgeted document.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup

from app.config import Settings
from app.utils.validators import ValidatedURL, resolve_and_validate

NOISE_TAGS = [
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "template",
    "canvas",
    "form",
    "button",
    "select",
]
SUBPAGE_KEYWORDS = {
    "service": 5,
    "services": 5,
    "solutions": 5,
    "products": 5,
    "product": 4,
    "what-we-do": 5,
    "offerings": 4,
    "about": 4,
    "about-us": 4,
    "company": 2,
    "industries": 3,
    "pricing": 2,
    "features": 3,
    "capabilities": 3,
    "who-we-are": 4,
}
SKIP_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".zip", ".mp4", ".webp", ".doc", ".docx")


class FetchError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass
class PageContent:
    url: str
    title: str = ""
    meta_description: str = ""
    meta_keywords: str = ""
    og: dict[str, str] = field(default_factory=dict)
    lang: str = ""
    structured_data: list[dict] = field(default_factory=list)
    headings: list[str] = field(default_factory=list)
    nav_items: list[str] = field(default_factory=list)
    body_text: list[str] = field(default_factory=list)
    footer_text: str = ""
    internal_links: list[tuple[str, str]] = field(default_factory=list)  # (url, anchor text)


@dataclass
class WebsiteContent:
    final_url: str
    pages: list[PageContent]
    llm_document: str

    @property
    def homepage(self) -> PageContent:
        return self.pages[0]


# --------------------------------------------------------------------------- fetching
def _pinned_request_url(v: ValidatedURL) -> str:
    """Rewrite the URL so the TCP connection goes to the already-validated IP."""
    parts = urlsplit(v.url)
    ip_host = f"[{v.ip}]" if ":" in v.ip else v.ip
    default_port = 443 if v.scheme == "https" else 80
    netloc = ip_host if v.port == default_port else f"{ip_host}:{v.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, ""))


async def safe_fetch(client: httpx.AsyncClient, url: str, settings: Settings) -> tuple[str, bytes]:
    """Fetch ``url`` with SSRF protection. Returns (final_url, html_bytes)."""
    current = url
    for _ in range(settings.max_redirects + 1):
        validated = await resolve_and_validate(current)
        host_header = validated.host if validated.port in (80, 443) else f"{validated.host}:{validated.port}"
        try:
            async with client.stream(
                "GET",
                _pinned_request_url(validated),
                headers={"Host": host_header},
                extensions={"sni_hostname": validated.host},
            ) as resp:
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        raise FetchError("FETCH_FAILED", "Redirect without a Location header", 502)
                    current = urljoin(validated.url, location)
                    continue

                if resp.status_code in (401, 403, 429, 503):
                    raise FetchError(
                        "SITE_ACCESS_RESTRICTED",
                        f"The website refused automated access (HTTP {resp.status_code}). "
                        "It may be protected by a bot-protection service.",
                        422,
                    )
                if resp.status_code == 404:
                    raise FetchError("PAGE_NOT_FOUND", "The page returned HTTP 404 Not Found", 422)
                if resp.status_code >= 400:
                    raise FetchError("SITE_UNAVAILABLE", f"The website returned HTTP {resp.status_code}", 502)

                ctype = resp.headers.get("content-type", "").lower()
                if ctype and "html" not in ctype and "xml" not in ctype:
                    raise FetchError(
                        "UNSUPPORTED_CONTENT", f"URL does not point to an HTML page ({ctype})", 422
                    )

                chunks, size = [], 0
                async for chunk in resp.aiter_bytes():
                    size += len(chunk)
                    if size > settings.max_response_bytes:
                        break  # keep what we have; the start of the page holds the useful bits
                    chunks.append(chunk)
                return validated.url, b"".join(chunks)
        except httpx.TimeoutException as exc:
            raise FetchError("SITE_TIMEOUT", "The website took too long to respond", 504) from exc
        except httpx.ConnectError as exc:
            raise FetchError("SITE_UNREACHABLE", "Could not connect to the website", 502) from exc
        except httpx.HTTPError as exc:
            raise FetchError(
                "FETCH_FAILED", f"Failed to fetch the website: {type(exc).__name__}", 502
            ) from exc

    raise FetchError("TOO_MANY_REDIRECTS", "The website redirected too many times", 422)


# --------------------------------------------------------------------------- parsing
def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _dedupe(items, limit: int | None = None, min_len: int = 2) -> list[str]:
    seen, out = set(), []
    for item in items:
        item = _clean(item)
        key = item.lower()
        if len(item) < min_len or key in seen:
            continue
        seen.add(key)
        out.append(item)
        if limit and len(out) >= limit:
            break
    return out


def _extract_json_ld(soup: BeautifulSoup) -> list[dict]:
    wanted = (
        "name",
        "description",
        "address",
        "areaServed",
        "sameAs",
        "slogan",
        "knowsAbout",
        "makesOffer",
        "hasOfferCatalog",
        "priceRange",
        "foundingDate",
        "brand",
        "category",
    )
    results: list[dict] = []
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or tag.get_text() or "")
        except (json.JSONDecodeError, TypeError):
            continue
        nodes = (
            data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        )
        for node in nodes:
            if not isinstance(node, dict):
                continue
            typ = node.get("@type")
            typ = ", ".join(typ) if isinstance(typ, list) else str(typ or "")
            if not typ or typ in ("BreadcrumbList", "WebPage", "ImageObject", "SearchAction", "ReadAction"):
                continue
            slim = {"@type": typ, **{k: node[k] for k in wanted if k in node}}
            if len(slim) > 1:
                results.append(slim)
    return results[:8]


def parse_page(url: str, html: bytes | str) -> PageContent:
    soup = BeautifulSoup(html, "lxml")
    page = PageContent(url=url)

    page.title = _clean(soup.title.get_text()) if soup.title else ""
    html_tag = soup.find("html")
    page.lang = (html_tag.get("lang") or "") if html_tag else ""

    for meta in soup.find_all("meta"):
        name = (meta.get("name") or meta.get("property") or "").lower()
        content = _clean(meta.get("content", ""))
        if not content:
            continue
        if name == "description":
            page.meta_description = content
        elif name == "keywords":
            page.meta_keywords = content
        elif name in ("og:title", "og:description", "og:site_name", "og:type", "twitter:description"):
            page.og[name] = content

    page.structured_data = _extract_json_ld(soup)  # must run before scripts are removed

    for tag in soup(NOISE_TAGS):
        tag.decompose()

    page.headings = _dedupe((h.get_text(" ") for h in soup.find_all(["h1", "h2", "h3"])), limit=40)
    nav_scope = soup.find_all(["nav", "header"]) or [soup]
    page.nav_items = _dedupe((a.get_text(" ") for scope in nav_scope for a in scope.find_all("a")), limit=40)
    page.nav_items = [n for n in page.nav_items if len(n) <= 40]

    # Internal links (for sub-page discovery)
    base_host = urlsplit(url).hostname or ""
    links: list[tuple[str, str]] = []
    for a in soup.find_all("a", href=True):
        href = urljoin(url, a["href"]).split("#")[0]
        parts = urlsplit(href)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            continue
        if parts.hostname.removeprefix("www.") != base_host.removeprefix("www."):
            continue
        if parts.path.lower().endswith(SKIP_EXTENSIONS):
            continue
        links.append((href, _clean(a.get_text(" "))))
    page.internal_links = links

    footer = soup.find("footer")
    if footer:
        page.footer_text = _clean(footer.get_text(" "))[:600]
        footer.decompose()
    for tag in soup.find_all(["nav", "header", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body or soup
    lines = (line for line in main.get_text("\n").split("\n"))
    # Keep lines with some substance; drop UI fragments like "Read more", "Menu".
    page.body_text = [ln for ln in _dedupe(lines, min_len=3) if len(ln.split()) >= 3 or len(ln) > 25]
    return page


def pick_subpages(home: PageContent, limit: int) -> list[str]:
    home_path = urlsplit(home.url).path.rstrip("/")
    scored: dict[str, int] = {}
    for href, text in home.internal_links:
        parts = urlsplit(href)
        path = parts.path.rstrip("/")
        if not path or path == home_path or parts.query or path.count("/") > 2:
            continue  # only top-level-ish pages (/services, /en/about), not blog posts or case studies
        haystack = f"{path.lower()} {text.lower().replace(' ', '-')}"
        score = sum(w for kw, w in SUBPAGE_KEYWORDS.items() if kw in haystack)
        score -= path.count("/")  # prefer top-level pages
        if score > 0:
            clean = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
            scored[clean] = max(score, scored.get(clean, 0))
    ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)

    chosen, seen_kinds = [], set()
    for href, _ in ranked:
        kind = next((kw for kw in ("about", "service", "product", "solution") if kw in href.lower()), href)
        if kind in seen_kinds:
            continue
        seen_kinds.add(kind)
        chosen.append(href)
        if len(chosen) >= limit:
            break
    return chosen


# --------------------------------------------------------------------------- assembly
def _render_page(page: PageContent, budget: int, is_home: bool) -> str:
    out = [f"### PAGE: {page.url}"]
    if page.title:
        out.append(f"Title tag: {page.title}")
    if page.meta_description:
        out.append(f"Meta description: {page.meta_description}")
    if is_home:
        if page.meta_keywords:
            out.append(f"Meta keywords: {page.meta_keywords}")
        for k, v in page.og.items():
            out.append(f"{k}: {v}")
        if page.lang:
            out.append(f"Language: {page.lang}")
        if page.structured_data:
            out.append(
                "Structured data (JSON-LD): " + json.dumps(page.structured_data, ensure_ascii=False)[:2500]
            )
        if page.nav_items:
            out.append("Navigation: " + " | ".join(page.nav_items))
    if page.headings:
        out.append("Headings: " + " | ".join(page.headings))
    header = "\n".join(out)

    remaining = budget - len(header) - (len(page.footer_text) + 20 if is_home else 0)
    body, used = [], 0
    for line in page.body_text:
        if used + len(line) + 1 > remaining:
            break
        body.append(line)
        used += len(line) + 1
    text = header + "\nContent:\n" + "\n".join(body)
    if is_home and page.footer_text:
        text += f"\nFooter: {page.footer_text}"
    return text[:budget]


def build_llm_document(pages: list[PageContent], max_chars: int) -> str:
    """Homepage gets ~55% of the budget, the remaining pages share the rest."""
    if len(pages) == 1:
        return _render_page(pages[0], max_chars, True)
    home_budget = int(max_chars * 0.55)
    sub_budget = (max_chars - home_budget) // (len(pages) - 1)
    parts = [_render_page(pages[0], home_budget, True)]
    parts += [_render_page(p, sub_budget, False) for p in pages[1:]]
    return "\n\n".join(parts)


async def extract_website(url: str, settings: Settings) -> WebsiteContent:
    timeout = httpx.Timeout(settings.fetch_timeout_seconds, connect=6.0)
    headers = {
        "User-Agent": settings.user_agent,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
        "Accept-Language": "en-US,en;q=0.8",
    }
    async with httpx.AsyncClient(
        timeout=timeout, headers=headers, follow_redirects=False, trust_env=False
    ) as client:
        final_url, html = await safe_fetch(client, url, settings)
        home = parse_page(final_url, html)

        pages = [home]
        sub_urls = pick_subpages(home, settings.max_subpages)
        if sub_urls:
            results = await asyncio.gather(
                *(safe_fetch(client, u, settings) for u in sub_urls), return_exceptions=True
            )
            for res in results:
                if isinstance(res, BaseException):
                    continue  # sub-pages are best effort; the homepage alone is enough
                sub_url, sub_html = res
                pages.append(parse_page(sub_url, sub_html))

    document = build_llm_document(pages, settings.max_content_chars)
    signal_chars = sum(len(" ".join(p.body_text + p.headings)) for p in pages) + len(home.meta_description)
    if signal_chars < settings.min_content_chars:
        raise FetchError(
            "INSUFFICIENT_CONTENT",
            "Not enough readable text was found on the website to analyse it. The site may render "
            "its content with JavaScript or be mostly images.",
            422,
        )
    return WebsiteContent(final_url=final_url, pages=pages, llm_document=document)
