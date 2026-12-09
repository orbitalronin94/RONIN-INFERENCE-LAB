"""SearXNG JSON adapter for the CP-02 provider-neutral search contract."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen


class SearchProviderError(RuntimeError):
    """A bounded, user-safe search-provider failure."""


def _domain(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        return None
    return host


def web_search(query: str, *, limit: int = 5, recency_days: int | None = None,
               domains: list[str] | None = None, base_url: str | None = None,
               timeout: float = 15.0) -> dict:
    """Search a configured SearXNG instance and return normalized results.

    This function only searches. It does not open result URLs; callers must
    pass selected results to the separately secured document-fetch service.
    """
    query = query.strip()
    if not query or len(query) > 1000:
        raise ValueError("query must contain 1..1000 characters")
    if not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10")
    if recency_days is not None and not 0 <= recency_days <= 3650:
        raise ValueError("recency_days must be between 0 and 3650")
    endpoint = (base_url or os.environ.get("RONIN_SEARXNG_URL", "")).rstrip("/")
    if not endpoint:
        raise SearchProviderError("No SearXNG endpoint configured (RONIN_SEARXNG_URL)")
    parsed_endpoint = urlparse(endpoint)
    if parsed_endpoint.scheme != "https" or not parsed_endpoint.hostname or parsed_endpoint.username or parsed_endpoint.password:
        raise ValueError("SearXNG endpoint must be an HTTPS URL without embedded credentials")

    params = {"q": query, "format": "json", "safesearch": 1}
    if recency_days is not None:
        params["time_range"] = "day" if recency_days <= 1 else "week" if recency_days <= 7 else "month" if recency_days <= 30 else "year"
    request = Request(endpoint + "/search?" + urlencode(params), headers={"Accept": "application/json", "User-Agent": "RoninInferenceLab/0.1"})
    try:
        with urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise SearchProviderError(f"SearXNG returned HTTP {response.status}")
            raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise SearchProviderError("SearXNG response exceeded 2 MB")
        payload = json.loads(raw.decode("utf-8"))
    except SearchProviderError:
        raise
    except Exception as exc:
        raise SearchProviderError(f"SearXNG request failed: {type(exc).__name__}") from exc

    allowed = {d.lower().lstrip(".") for d in (domains or [])}
    results = []
    for item in payload.get("results", []):
        url = item.get("url", "")
        domain = _domain(url)
        if not domain or (allowed and not any(domain == d or domain.endswith("." + d) for d in allowed)):
            continue
        published = item.get("publishedDate")
        if published and len(str(published)) == 10:
            published = str(published) + "T00:00:00Z"
        results.append({"url": url, "title": str(item.get("title") or "")[:500],
                        "snippet": str(item.get("content") or "")[:3000],
                        "domain": domain, "published_at": published})
        if len(results) >= limit:
            break
    return {"kind": "search_response", "provider": "searxng", "fetched_at_utc": datetime.now(timezone.utc).isoformat(), "results": results}
