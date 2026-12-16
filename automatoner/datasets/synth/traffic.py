"""Traffic simulator: request logs from a mix of shoppers and bots, for training a per-IP bot classifier.

Each actor is one client IP with its own behaviour over time. The requests are written as real log lines (AWS WAF
JSON or ALB text), then read back by the same featurizer a deployed model uses, so the whole path from log line
to feature row is exercised without touching production logs.

Spec example:
{
  "kind": "traffic", "format": "waf", "duration_minutes": 120, "seed": 7,        (format: waf, alb or requests)
  "actors": {"shopper": 1500, "busy_shopper": 40, "app_user": 200, "scraper": 15, "stealth_scraper": 10, "credential_stuffer": 8, "flood": 4},
  "window_seconds": 60, "min_requests": 5, "label_names": ["legit", "bot"]
}
"""
from __future__ import annotations

import csv
import gzip
import io
import ipaddress
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from ...runtime import featurizer

LEGIT = ("shopper", "busy_shopper", "app_user")
BOTS = ("scraper", "stealth_scraper", "credential_stuffer", "flood")
ACTORS = LEGIT + BOTS
DEFAULT_ACTORS = {"shopper": 1500, "busy_shopper": 40, "app_user": 200, "scraper": 15, "stealth_scraper": 10, "credential_stuffer": 8, "flood": 4}
FORMATS = ("waf", "alb", "requests")
# rough requests per actor, used only to refuse specs that would take minutes to simulate
_COST = {"shopper": 50, "busy_shopper": 500, "app_user": 60, "scraper": 2500, "stealth_scraper": 700, "credential_stuffer": 2500, "flood": 12000}
MAX_REQUESTS = 3_000_000
EPOCH = 1_767_261_600  # 2026-01-01 10:00 UTC; simulated time starts here so runs are reproducible

BROWSERS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0",
]
APPS = ["ShopApp/5.2.1 (iPhone; iOS 18.1; Scale/3.00)", "ShopApp/5.2.0 (Android 14; Pixel 8)", "okhttp/4.12.0"]
TOOLS = ["python-requests/2.32.3", "Scrapy/2.11.2 (+https://scrapy.org)", "Go-http-client/1.1", "curl/8.7.1", "okhttp/4.12.0", ""]
COUNTRIES = (["US", "DE", "GB", "FR", "RO", "NL", "ES", "IT", "PL", "CA"], [0.3, 0.14, 0.12, 0.09, 0.08, 0.07, 0.06, 0.06, 0.04, 0.04])
ASSETS = ["/static/app.3f9c.js", "/static/vendor.a81b.js", "/static/site.5d2e.css", "/static/logo.svg", "/static/fonts/inter.woff2", "/favicon.ico"]
PRODUCTS = 4000

Request = tuple[float, str, str, str, int, str, str]  # ts, ip, method, uri, status, user agent, country


def validate_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """The spec with defaults filled in. Raises ValueError on anything that cannot be simulated."""
    fmt = spec.get("format", "waf")
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {list(FORMATS)}")
    actors = dict(spec["actors"]) if spec.get("actors") else dict(DEFAULT_ACTORS)
    unknown = [a for a in actors if a not in ACTORS]
    if unknown:
        raise ValueError(f"unknown actors {unknown}; choose from {list(ACTORS)}")
    actors = {a: int(n) for a, n in actors.items() if int(n) > 0}
    if not any(a in LEGIT for a in actors) or not any(a in BOTS for a in actors):
        raise ValueError("the mix needs at least one legitimate actor (shopper, busy_shopper) and one bot")
    minutes = int(spec.get("duration_minutes", 120))
    if not 10 <= minutes <= 1440:
        raise ValueError("duration_minutes must be between 10 and 1440")
    scale = minutes / 120
    estimate = sum(_COST[a] * n * (scale if a in LEGIT else 1) for a, n in actors.items())
    if estimate > MAX_REQUESTS:
        raise ValueError(f"this mix is about {int(estimate):,} requests; keep it under {MAX_REQUESTS:,}")
    names = spec.get("label_names") or ["legit", "bot"]
    if len(names) != 2 or names[0] == names[1]:
        raise ValueError("label_names must be two different names: [legitimate, bot]")
    given = spec.get("featurizer") or {}  # present when a spec that was already validated comes round again
    fz = featurizer.normalise({"source": fmt, **{k: spec.get(k, given.get(k)) for k in ("window_seconds", "min_requests", "features", "sensitive_paths")
                                                  if spec.get(k, given.get(k)) is not None}})
    return {"kind": "traffic", "format": fmt, "duration_minutes": minutes, "seed": int(spec.get("seed", 7)), "actors": actors,
            "label_names": [str(n) for n in names], "featurizer": fz}


def estimate_rows(spec: dict[str, Any]) -> int:
    """About how many feature rows a spec yields, for limits."""
    s = validate_spec(spec)
    per = {"shopper": 3, "busy_shopper": 30, "app_user": 4, "scraper": 25, "stealth_scraper": 45, "credential_stuffer": 12, "flood": 3}
    return int(sum(per[a] * n for a, n in s["actors"].items()))


# --- actors ----------------------------------------------------------------------------------------

def _ip(rng: np.random.Generator, used: set[str], v6: bool = False) -> str:
    while True:
        if v6:
            ip = str(ipaddress.IPv6Address((0x2A00 << 112) | int(rng.integers(0, 2**62)) << 48 | int(rng.integers(0, 2**48))))
        else:
            ip = str(ipaddress.IPv4Address(int(rng.integers(0x0B000000, 0xDF000000))))
        if ip not in used and ipaddress.ip_address(ip).is_global:
            used.add(ip)
            return ip


def _product(rng: np.random.Generator) -> str:
    return f"/products/{min(PRODUCTS, int(rng.zipf(1.3)))}"


def _status(rng: np.random.Generator, ok: int = 200, miss: float = 0.01) -> int:
    return 404 if rng.random() < miss else ok


def _session(rng: np.random.Generator, ip: str, ua: str, country: str, start: float, end: float) -> Iterator[Request]:
    """One person browsing: a page, the files it pulls in, a pause to read, the next page."""
    t = start
    cached = False
    pages = 3 + int(rng.geometric(0.16))
    if rng.random() < 0.3:
        yield (t, ip, "POST", "/login", 302, ua, country)
        t += float(rng.uniform(0.3, 1.2))
    for _ in range(pages):
        if t >= end:
            return
        roll = rng.random()
        if roll < 0.55:
            page, method, status = _product(rng), "GET", _status(rng)
        elif roll < 0.72:
            page, method, status = f"/category/{int(rng.integers(1, 40))}", "GET", 200
        elif roll < 0.82:
            page, method, status = f"/search?q={'shoes bag lamp desk chair mug'.split()[int(rng.integers(0, 6))]}", "GET", 200
        elif roll < 0.9:
            page, method, status = "/", "GET", 200
        elif roll < 0.96:
            page, method, status = "/cart", "POST" if rng.random() < 0.5 else "GET", 200
        else:
            page, method, status = "/checkout", "POST", 302
        yield (t, ip, method, page, status, ua, country)
        files = list(ASSETS) + [f"/img/p/{int(rng.integers(1, PRODUCTS))}.jpg" for _ in range(int(rng.integers(1, 5)))]
        n = len(files) if not cached else int(rng.integers(0, 4))
        cached = True
        at = t
        for f in list(rng.permutation(files))[:n]:
            at += float(rng.uniform(0.02, 0.25))
            yield (at, ip, "GET", str(f), 200 if rng.random() < 0.8 else 304, ua, country)
        t = at + float(rng.lognormal(2.0, 0.8))


def _shopper(rng: np.random.Generator, ip: str, T: float, people: int = 1) -> Iterator[Request]:
    country = str(rng.choice(COUNTRIES[0], p=COUNTRIES[1]))
    for _ in range(people):
        ua = str(rng.choice(BROWSERS))
        for _ in range(1 + int(rng.poisson(0.6 * T / 7200))):
            yield from _session(rng, ip, ua, country, float(rng.uniform(0, T)), T)


def _busy_shopper(rng: np.random.Generator, ip: str, T: float) -> Iterator[Request]:
    """An office or campus behind one address: many people, many browsers, a lot of requests, all legitimate."""
    yield from _shopper(rng, ip, T, people=int(rng.integers(6, 20)))


def _app_user(rng: np.random.Generator, ip: str, T: float) -> Iterator[Request]:
    """The shop's mobile app: API calls only, no page files, a non-browser user agent. Legitimate, and built to look
    a little like a bot so the model cannot lean on one signal."""
    ua, country = str(rng.choice(APPS)), str(rng.choice(COUNTRIES[0], p=COUNTRIES[1]))
    for _ in range(1 + int(rng.poisson(0.8 * T / 7200))):
        t = float(rng.uniform(0, T))
        if rng.random() < 0.25:
            yield (t, ip, "POST", "/api/auth/token", 200, ua, country)
            t += float(rng.uniform(0.2, 0.8))
        for _ in range(3 + int(rng.geometric(0.2))):
            for _ in range(int(rng.integers(2, 6))):
                roll = rng.random()
                uri = f"/api/products/{min(PRODUCTS, int(rng.zipf(1.3)))}" if roll < 0.6 else "/api/cart" if roll < 0.75 else f"/api/search?q={int(rng.integers(0, 50))}"
                yield (t, ip, "POST" if uri == "/api/cart" and rng.random() < 0.5 else "GET", uri, _status(rng), ua, country)
                t += float(rng.uniform(0.05, 0.4))
            t += float(rng.lognormal(1.8, 0.8))


def _active(rng: np.random.Generator, T: float, low: float, high: float) -> tuple[float, float]:
    length = min(T, float(rng.uniform(low, high)) * 60)
    start = float(rng.uniform(0, T - length))
    return start, start + length


def _scraper(rng: np.random.Generator, ip: str, T: float) -> Iterator[Request]:
    """Walks the catalogue in order at a steady pace and never loads a page's files."""
    t, end = _active(rng, T, 10, 40)
    gap, jitter = 1 / float(rng.uniform(0.5, 3.0)), float(rng.uniform(0.04, 0.15))
    ua = str(rng.choice(TOOLS)) if rng.random() < 0.6 else str(rng.choice(BROWSERS))
    country, item = str(rng.choice(COUNTRIES[0])), int(rng.integers(1, PRODUCTS))
    while t < end:
        if rng.random() < 0.1:
            uri = f"/category/{int(rng.integers(1, 40))}?page={int(rng.integers(1, 30))}"
        else:
            item += 1
            uri = f"/products/{item}"
        yield (t, ip, "GET", uri, _status(rng, miss=0.06), ua, country)
        t += max(0.02, gap * (1 + float(rng.normal(0, jitter))))


def _stealth_scraper(rng: np.random.Generator, ip: str, T: float) -> Iterator[Request]:
    """A slow scraper with a browser's user agent: its volume looks like one shopper's, its shape does not."""
    t, end = _active(rng, T, 30, 90)
    gap = 1 / float(rng.uniform(0.1, 0.3))
    ua, country = str(rng.choice(BROWSERS)), str(rng.choice(COUNTRIES[0]))
    while t < end:
        yield (t, ip, "GET", f"/products/{int(rng.integers(1, PRODUCTS))}", _status(rng, miss=0.04), ua, country)
        t += float(rng.gamma(3.0, gap / 3.0))


def _credential_stuffer(rng: np.random.Generator, ip: str, T: float) -> Iterator[Request]:
    """Tries leaked passwords against the login endpoint, often rotating its user agent."""
    t, end = _active(rng, T, 5, 20)
    gap = 1 / float(rng.uniform(1.0, 8.0))
    rotate, fixed = rng.random() < 0.5, str(rng.choice(TOOLS + BROWSERS))
    country = str(rng.choice(COUNTRIES[0]))
    target = "/login" if rng.random() < 0.7 else "/api/auth/token"
    while t < end:
        ua = str(rng.choice(BROWSERS)) if rotate else fixed
        if rng.random() < 0.9:
            yield (t, ip, "POST", target, 200 if rng.random() < 0.02 else 401, ua, country)
        else:
            yield (t, ip, "GET", "/login", 200, ua, country)
        t += float(rng.exponential(gap))


def _flood(rng: np.random.Generator, ip: str, T: float) -> Iterator[Request]:
    """A short burst at a rate no person reaches, against one or two expensive pages."""
    t, end = _active(rng, T, 1, 4)
    gap = 1 / float(rng.uniform(30, 120))
    ua, country = str(rng.choice(TOOLS)), str(rng.choice(COUNTRIES[0]))
    while t < end:
        uri = "/" if rng.random() < 0.5 else f"/search?q={int(rng.integers(0, 10**9)):x}"
        yield (t, ip, "GET", uri, 200 if rng.random() < 0.9 else 503, ua, country)
        t += float(rng.exponential(gap))


_BEHAVIOUR = {"shopper": _shopper, "busy_shopper": _busy_shopper, "app_user": _app_user, "scraper": _scraper, "stealth_scraper": _stealth_scraper,
              "credential_stuffer": _credential_stuffer, "flood": _flood}


def simulate_requests(spec: dict[str, Any]) -> tuple[list[Request], dict[str, str]]:
    """(requests ordered by time, {ip: actor}). Timestamps are seconds since 1970."""
    s = validate_spec(spec)
    rng = np.random.default_rng(s["seed"])
    T = s["duration_minutes"] * 60.0
    used: set[str] = set()
    actor_of: dict[str, str] = {}
    out: list[Request] = []
    for actor, count in s["actors"].items():
        for _ in range(count):
            ip = _ip(rng, used, v6=actor == "shopper" and rng.random() < 0.05)
            actor_of[ip] = actor
            for r in _BEHAVIOUR[actor](rng, ip, T):
                if r[0] < T:
                    out.append((EPOCH + round(r[0], 3),) + r[1:])
    out.sort(key=lambda r: r[0])
    return out, actor_of


# --- log lines -------------------------------------------------------------------------------------

def waf_line(r: Request) -> str:
    ts, ip, method, uri, _status_unused, ua, country = r
    path, _, args = uri.partition("?")
    headers = [{"name": "Host", "value": "shop.example.com"}] + ([{"name": "User-Agent", "value": ua}] if ua else [])
    return json.dumps({"timestamp": int(round(ts * 1000)), "formatVersion": 1, "webaclId": "arn:aws:wafv2:eu-west-1:111122223333:regional/webacl/shop/00000000-0000-0000-0000-000000000000",
                       "terminatingRuleId": "Default_Action", "terminatingRuleType": "REGULAR", "action": "ALLOW", "httpSourceName": "ALB",
                       "httpSourceId": "111122223333-app/shop/0000000000000000", "ruleGroupList": [], "rateBasedRuleList": [], "nonTerminatingMatchingRules": [],
                       "httpRequest": {"clientIp": ip, "country": country, "headers": headers, "uri": path, "args": args, "httpVersion": "HTTP/1.1",
                                       "httpMethod": method, "requestId": f"{int(ts * 1000):x}"}}, separators=(",", ":"))


def alb_line(r: Request) -> str:
    ts, ip, method, uri, status, ua, _country = r
    when = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"
    client = f"[{ip}]:44321" if ":" in ip else f"{ip}:44321"
    return (f'https {when} app/shop/0000000000000000 {client} 10.0.1.17:8080 0.000 0.012 0.000 {status} {status} 412 2048 '
            f'"{method} https://shop.example.com:443{uri} HTTP/1.1" "{ua or "-"}" ECDHE-RSA-AES128-GCM-SHA256 TLSv1.2 '
            f'arn:aws:elasticloadbalancing:eu-west-1:111122223333:targetgroup/shop/0000000000000000 "Root=1-00000000-000000000000000000000000" '
            f'"shop.example.com" "-" 0 {when} "forward" "-" "-" "10.0.1.17:8080" "{status}" "-" "-"')


def requests_line(r: Request) -> str:
    ts, ip, method, uri, status, ua, country = r
    return json.dumps({"ts": ts, "ip": ip, "method": method, "path": uri, "status": status, "ua": ua, "country": country}, separators=(",", ":"))


def log_lines(requests: list[Request], fmt: str) -> Iterator[str]:
    render = {"waf": waf_line, "alb": alb_line, "requests": requests_line}[fmt]
    return (render(r) for r in requests)


def sample_lines(fmt: str, minutes: int = 12, seed: int = 5) -> list[str]:
    """A few minutes of mixed traffic as log lines, for the examples inside exports."""
    requests, _ = simulate_requests({"format": fmt, "duration_minutes": minutes, "seed": seed,
                                     "actors": {"shopper": 60, "busy_shopper": 2, "app_user": 8, "scraper": 2, "credential_stuffer": 1, "flood": 1}})
    return list(log_lines(requests, fmt))


# --- dataset ---------------------------------------------------------------------------------------

def simulate(spec: dict[str, Any], workdir: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Feature rows with a label column, and the settings a dataset built from them needs.

    When `workdir` is given, a ten-minute slice of the raw log (sample_logs.jsonl.gz or .log.gz) and the ground truth
    (labels.csv) are written there, so the logs can be replayed through a trained model.
    """
    s = validate_spec(spec)
    requests, actor_of = simulate_requests(s)
    fz = s["featurizer"]
    stats: dict[str, int] = {}
    rows = featurizer.aggregate(featurizer.parse(log_lines(requests, s["format"]), s["format"], stats), fz)
    if stats.get("skipped"):
        raise RuntimeError(f"the featurizer could not read {stats['skipped']} simulated log lines")
    legit, bot = s["label_names"]
    df = pd.DataFrame(rows)
    df["label"] = [legit if actor_of[ip] in LEGIT else bot for ip in df["ip"]]
    if workdir is not None:
        start = EPOCH + 30 * 60 if s["duration_minutes"] >= 45 else EPOCH
        piece = [r for r in requests if start <= r[0] < start + 600]
        name = "sample_logs.log.gz" if s["format"] == "alb" else "sample_logs.jsonl.gz"
        with gzip.open(workdir / name, "wt", encoding="utf-8") as f:
            for line in log_lines(piece, s["format"]):
                f.write(line + "\n")
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["ip", "label", "actor"])
        for ip, actor in sorted(actor_of.items()):
            w.writerow([ip, legit if actor in LEGIT else bot, actor])
        (workdir / "labels.csv").write_text(buf.getvalue(), encoding="utf-8")
    info = {"spec": s, "featurizer": fz, "positive_label": bot, "requests": len(requests), "clients": len(actor_of)}
    return df, info
