"""Turn request logs into one row of features per client IP and time window.

The same file runs at training time, in batch scoring and inside the exported Lambda, so a model always sees
features computed the same way. Standard library only.

Sources:
  waf       AWS WAF logs, one JSON object per line
  alb       Application Load Balancer access logs, one text line per request
  requests  JSON lines already in the normalised shape below

A normalised request is a dict: ts (seconds since 1970), ip, method, path, query (bool), status (int or None),
ua, country.

A spec describes the aggregation and is saved next to the model as featurizer.json:
  {"source": "waf", "window_seconds": 60, "min_requests": 5, "features": [...], "sensitive_paths": [...]}
"""
from __future__ import annotations

import gzip
import json
import math
import re
from datetime import datetime

VERSION = 1
SOURCES = ("waf", "alb", "requests")
KEY_COLUMNS = ("ip", "window_start")

NUMERIC = ("requests", "distinct_paths", "path_diversity", "share_write", "share_query", "share_static", "share_sensitive",
           "mean_interarrival_s", "interarrival_cv", "distinct_user_agents", "share_4xx", "share_5xx")
CATEGORICAL = ("ua_kind", "country")
NEEDS_STATUS = ("share_4xx", "share_5xx")

STATIC_EXT = (".js", ".css", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".woff", ".woff2", ".ttf", ".map", ".webp", ".avif")
DEFAULT_SENSITIVE = ["login", "signin", "sign-in", "auth", "token", "password", "wp-login", "xmlrpc", "admin"]

_TOOL_UA = re.compile(r"curl|wget|python|go-http-client|java/|okhttp|libwww|httpclient|scrapy|aiohttp|axios|node-fetch|postman|ruby|php|perl|headless", re.I)
_BOT_UA = re.compile(r"bot|crawl|spider|slurp", re.I)
_ALB_LINE = re.compile(r'^(\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) "(\S+) (\S+) ([^"]*)" "([^"]*)"')


def default_features(source: str) -> list[str]:
    """WAF logs carry no response status, so the status shares are left out for them."""
    numeric = [f for f in NUMERIC if source != "waf" or f not in NEEDS_STATUS]
    return numeric + ["ua_kind"]


def normalise(spec: dict | None) -> dict:
    """Fill in defaults and reject anything this version cannot compute."""
    spec = dict(spec or {})
    source = spec.get("source", "waf")
    if source not in SOURCES:
        raise ValueError(f"log source must be one of {list(SOURCES)}, got {source!r}")
    window = int(spec.get("window_seconds", 60))
    if not 10 <= window <= 3600:
        raise ValueError("window_seconds must be between 10 and 3600")
    min_requests = int(spec.get("min_requests", 5))
    if min_requests < 2:
        raise ValueError("min_requests must be at least 2")
    features = list(spec.get("features") or default_features(source))
    unknown = [f for f in features if f not in NUMERIC and f not in CATEGORICAL]
    if unknown:
        raise ValueError(f"unknown features {unknown}; choose from {list(NUMERIC + CATEGORICAL)}")
    if source == "waf" and any(f in NEEDS_STATUS for f in features):
        raise ValueError("AWS WAF logs do not record the response status; remove share_4xx and share_5xx or use ALB logs")
    sensitive = [str(s) for s in (spec.get("sensitive_paths") or DEFAULT_SENSITIVE)]
    return {"version": VERSION, "source": source, "window_seconds": window, "min_requests": min_requests,
            "features": features, "sensitive_paths": sensitive}


def columns(spec: dict) -> tuple[list[str], list[str]]:
    """(numeric, categorical) feature names of a normalised spec, in order."""
    return [f for f in spec["features"] if f in NUMERIC], [f for f in spec["features"] if f in CATEGORICAL]


# --- reading ---------------------------------------------------------------------------------------

def iter_lines(data: bytes):
    """Text lines of a log file's bytes; gzip is detected by its magic number."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    for line in data.decode("utf-8", errors="replace").splitlines():
        if line.strip():
            yield line


def _iso_seconds(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def _split_uri(uri: str) -> tuple[str, bool]:
    path, _, query = uri.partition("?")
    return path or "/", bool(query)


def _parse_waf(line: str) -> dict | None:
    d = json.loads(line)
    req = d.get("httpRequest") or {}
    ip = req.get("clientIp")
    if not ip or "timestamp" not in d:
        return None
    ua = ""
    for h in req.get("headers") or []:
        if str(h.get("name", "")).lower() == "user-agent":
            ua = str(h.get("value", ""))
            break
    return {"ts": float(d["timestamp"]) / 1000.0, "ip": str(ip), "method": str(req.get("httpMethod", "GET")).upper(),
            "path": str(req.get("uri") or "/"), "query": bool(req.get("args")), "status": None, "ua": ua,
            "country": str(req.get("country") or "")}


def _parse_alb(line: str) -> dict | None:
    m = _ALB_LINE.match(line)
    if not m:
        return None
    client = m.group(4)
    ip = client.rsplit(":", 1)[0].strip("[]") if ":" in client else client
    url = m.group(14)
    rest = url.split("://", 1)[1] if "://" in url else url
    uri = "/" + rest.split("/", 1)[1] if "/" in rest else "/"
    path, query = _split_uri(uri)
    status = m.group(9)
    return {"ts": _iso_seconds(m.group(2)), "ip": ip, "method": m.group(13).upper(), "path": path, "query": query,
            "status": int(status) if status.isdigit() else None, "ua": "" if m.group(16) == "-" else m.group(16), "country": ""}


def _parse_requests(line: str) -> dict | None:
    d = json.loads(line)
    if "ip" not in d or "ts" not in d:
        return None
    ts = d["ts"]
    path, query = _split_uri(str(d.get("path") or "/"))
    status = d.get("status")
    return {"ts": _iso_seconds(ts) if isinstance(ts, str) else float(ts), "ip": str(d["ip"]), "method": str(d.get("method", "GET")).upper(),
            "path": path, "query": bool(d.get("query")) or query, "status": int(status) if status not in (None, "") else None,
            "ua": str(d.get("ua") or ""), "country": str(d.get("country") or "")}


_PARSERS = {"waf": _parse_waf, "alb": _parse_alb, "requests": _parse_requests}


def parse(lines, source: str, stats: dict | None = None):
    """Yield normalised requests. Lines that cannot be read are counted in stats["skipped"], never raised."""
    fn = _PARSERS[source]
    for line in lines:
        if stats is not None:
            stats["lines"] = stats.get("lines", 0) + 1
        try:
            r = fn(line)
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            r = None
        if r is None:
            if stats is not None:
                stats["skipped"] = stats.get("skipped", 0) + 1
            continue
        yield r


# --- aggregation -----------------------------------------------------------------------------------

def ua_kind(ua: str) -> str:
    if not ua or ua == "-":
        return "empty"
    if _BOT_UA.search(ua):
        return "declared_bot"
    if _TOOL_UA.search(ua):
        return "tool"
    if ua.startswith("Mozilla/"):
        return "browser"
    return "other"


class _Window:
    __slots__ = ("ts", "paths", "uas", "kinds", "countries", "write", "query", "static", "sensitive", "s4", "s5")

    def __init__(self) -> None:
        self.ts: list[float] = []
        self.paths: set[str] = set()
        self.uas: set[str] = set()
        self.kinds: dict[str, int] = {}
        self.countries: dict[str, int] = {}
        self.write = self.query = self.static = self.sensitive = self.s4 = self.s5 = 0


def _most_common(counts: dict[str, int]) -> str:
    return max(sorted(counts), key=lambda k: counts[k]) if counts else ""


def aggregate(requests, spec: dict, origin: float = 0.0) -> list[dict]:
    """One row per (ip, window) with at least spec["min_requests"] requests, ordered by window then IP.

    Windows are window_seconds long and counted from `origin`, so a caller scoring "the last five minutes" can
    line them up with its own clock. Each row has ip, window_start and the features named in the spec.
    """
    spec = normalise(spec)
    width = spec["window_seconds"]
    sensitive = re.compile("|".join(re.escape(s) for s in spec["sensitive_paths"]), re.I)
    windows: dict[tuple[str, int], _Window] = {}
    for r in requests:
        key = (r["ip"], int((r["ts"] - origin) // width))
        w = windows.get(key)
        if w is None:
            w = windows[key] = _Window()
        path = r["path"]
        w.ts.append(r["ts"])
        w.paths.add(path)
        ua = r.get("ua") or ""
        w.uas.add(ua)
        kind = ua_kind(ua)
        w.kinds[kind] = w.kinds.get(kind, 0) + 1
        country = r.get("country") or ""
        if country:
            w.countries[country] = w.countries.get(country, 0) + 1
        if r["method"] not in ("GET", "HEAD", "OPTIONS"):
            w.write += 1
        if r.get("query"):
            w.query += 1
        if path.lower().endswith(STATIC_EXT):
            w.static += 1
        if sensitive.search(path):
            w.sensitive += 1
        status = r.get("status")
        if status is not None:
            if 400 <= status < 500:
                w.s4 += 1
            elif status >= 500:
                w.s5 += 1

    rows = []
    for (ip, index), w in windows.items():
        n = len(w.ts)
        if n < spec["min_requests"]:
            continue
        w.ts.sort()
        gaps = [b - a for a, b in zip(w.ts, w.ts[1:])]
        mean_gap = sum(gaps) / len(gaps)
        spread = math.sqrt(sum((g - mean_gap) ** 2 for g in gaps) / len(gaps))
        values = {
            "requests": n, "distinct_paths": len(w.paths), "path_diversity": len(w.paths) / n,
            "share_write": w.write / n, "share_query": w.query / n, "share_static": w.static / n, "share_sensitive": w.sensitive / n,
            "mean_interarrival_s": mean_gap, "interarrival_cv": spread / mean_gap if mean_gap > 0 else 0.0,
            "distinct_user_agents": len(w.uas), "share_4xx": w.s4 / n, "share_5xx": w.s5 / n,
            "ua_kind": _most_common(w.kinds), "country": _most_common(w.countries),
        }
        row: dict = {"ip": ip, "window_start": int(origin + index * width)}
        for f in spec["features"]:
            v = values[f]
            row[f] = round(v, 6) if isinstance(v, float) else v
        rows.append(row)
    rows.sort(key=lambda r: (r["window_start"], r["ip"]))
    return rows
