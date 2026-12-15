"""Lambda that blocks clients in AWS WAF from what a model sees in the request logs.

Every run: read the newest logs from S3, build one row per client IP and time window, score the rows, and keep a
WAF IP set equal to the clients that are currently blocked. A DynamoDB table remembers who is blocked and until
when, so a block ends by itself.

How it is triggered:
  schedule (recommended)  no payload: reads every log object written during the last windows, so windows are complete
  S3 event                reads the objects named in the event; windows are counted from the first request in them
  {"lines": [...]}        raw log lines, for trying it by hand

Settings are environment variables (defaults in brackets):
  LOG_BUCKET, LOG_PREFIX        where the logs are; the prefix ends just before the year/month/day/hour folders
  LOOKBACK_WINDOWS [5]          windows examined per scheduled run
  DELIVERY_DELAY_SECONDS [420]  how far behind real time the logs arrive in S3 (AWS WAF writes a file every 5 minutes)
  MIN_FLAGGED_WINDOWS [2]       windows a client must be flagged in before it is blocked
  BLOCK_MINUTES [60]            how long a block lasts; a client still misbehaving is blocked again
  MAX_BLOCKED [1000]            most clients blocked at once
  MAX_NEW_BLOCKS_PER_RUN [50]   most clients added in one run (highest scores first)
  ALLOWLIST []                  comma-separated addresses or CIDR ranges that are never blocked
  DRY_RUN [false]               true: decide and log, change nothing
  STATE_TABLE, WAF_SCOPE [REGIONAL], IPSET_V4_NAME, IPSET_V4_ID, IPSET_V6_NAME, IPSET_V6_ID
"""
from __future__ import annotations

import ipaddress
import json
import os
import time
from datetime import datetime, timedelta, timezone

try:  # inside Automatoner
    from . import featurizer
    from .scoring import Scorer
except ImportError:  # inside the Lambda package, where the files sit side by side
    import featurizer
    from scoring import Scorer

HERE = os.path.dirname(os.path.abspath(__file__))
CLIENTS: dict = {}   # boto3 clients, created on first use; tests put fakes here
_STATE: dict = {}    # the loaded model, kept between invocations of a warm container


def _client(name: str):
    if name not in CLIENTS:
        import boto3
        CLIENTS[name] = boto3.client(name)
    return CLIENTS[name]


def _model(folder: str | None = None):
    folder = folder or HERE
    if _STATE.get("folder") != folder:
        with open(os.path.join(folder, "featurizer.json"), encoding="utf-8") as f:
            spec = featurizer.normalise(json.load(f))
        _STATE.update(folder=folder, scorer=Scorer(folder), spec=spec)
    return _STATE["scorer"], _STATE["spec"]


def settings(env=None) -> dict:
    env = os.environ if env is None else env
    allow = []
    for item in str(env.get("ALLOWLIST", "")).split(","):
        if item.strip():
            allow.append(ipaddress.ip_network(item.strip(), strict=False))
    return {
        "bucket": env.get("LOG_BUCKET", ""), "prefix": env.get("LOG_PREFIX", ""),
        "lookback": max(1, int(env.get("LOOKBACK_WINDOWS", "5"))), "delay": int(env.get("DELIVERY_DELAY_SECONDS", "420")),
        "min_windows": max(1, int(env.get("MIN_FLAGGED_WINDOWS", "2"))), "block_seconds": int(float(env.get("BLOCK_MINUTES", "60")) * 60),
        "max_blocked": int(env.get("MAX_BLOCKED", "1000")), "max_new": int(env.get("MAX_NEW_BLOCKS_PER_RUN", "50")),
        "allow": allow, "dry_run": str(env.get("DRY_RUN", "false")).lower() in ("1", "true", "yes"),
        "table": env.get("STATE_TABLE", ""), "scope": env.get("WAF_SCOPE", "REGIONAL"),
        "sets": {4: (env.get("IPSET_V4_NAME", ""), env.get("IPSET_V4_ID", "")), 6: (env.get("IPSET_V6_NAME", ""), env.get("IPSET_V6_ID", ""))},
    }


# --- reading logs ----------------------------------------------------------------------------------

def _object_lines(bucket: str, key: str):
    body = _client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
    return featurizer.iter_lines(body)


def _recent_keys(cfg: dict, start: float, end: float) -> list[str]:
    """Log objects that can hold requests from [start, end): those in the hour folders the range touches, written after it began."""
    s3 = _client("s3")
    began = datetime.fromtimestamp(start, tz=timezone.utc)
    hour = began.replace(minute=0, second=0, microsecond=0)
    last = datetime.fromtimestamp(end + cfg["delay"], tz=timezone.utc)
    keys = []
    while hour <= last:
        token = None
        while True:
            kw = {"Bucket": cfg["bucket"], "Prefix": cfg["prefix"] + hour.strftime("%Y/%m/%d/%H/")}
            if token:
                kw["ContinuationToken"] = token
            page = s3.list_objects_v2(**kw)
            keys += [o["Key"] for o in page.get("Contents", []) if o["LastModified"] >= began]
            token = page.get("NextContinuationToken")
            if not token:
                break
        hour += timedelta(hours=1)
    return keys


def _collect(event, cfg: dict, source: str, now: float, width: int):
    """(mode, requests, origin of the windows, parse stats)."""
    stats: dict = {}
    if isinstance(event, dict) and "lines" in event:
        requests = list(featurizer.parse(event["lines"], source, stats))
        return "direct", requests, _floor(min((r["ts"] for r in requests), default=now), width), stats
    records = event.get("Records") if isinstance(event, dict) else None
    if records and all("s3" in r for r in records):
        requests = []
        for r in records:
            key = r["s3"]["object"]["key"].replace("+", " ")
            requests += featurizer.parse(_object_lines(r["s3"]["bucket"]["name"], _unquote(key)), source, stats)
        return "s3_event", requests, min((r["ts"] for r in requests), default=now), stats
    if not cfg["bucket"]:
        raise ValueError("set LOG_BUCKET, or invoke the function with an S3 event or {\"lines\": [...]}")
    end = _floor(now - cfg["delay"], width)
    start = end - cfg["lookback"] * width
    requests = []
    for key in _recent_keys(cfg, start, end):
        requests += [r for r in featurizer.parse(_object_lines(cfg["bucket"], key), source, stats) if start <= r["ts"] < end]
    return "scheduled", requests, start, stats


def _floor(ts: float, width: int) -> float:
    return float(int(ts // width) * width)


def _unquote(key: str) -> str:
    from urllib.parse import unquote
    return unquote(key)


# --- deciding --------------------------------------------------------------------------------------

def _blockable(ip: str, cfg: dict):
    """The parsed address, or None when it must never be blocked (allowlisted, private, or not an address)."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return None
    if not addr.is_global or any(addr in net for net in cfg["allow"] if net.version == addr.version):
        return None
    return addr


def decide(rows: list[dict], results: list[dict], cfg: dict) -> tuple[list[dict], int]:
    """Clients flagged in enough windows, strongest first, and how many were spared by the allowlist."""
    seen: dict[str, dict] = {}
    for row, res in zip(rows, results):
        if not res.get("flagged"):
            continue
        c = seen.setdefault(row["ip"], {"ip": row["ip"], "windows": 0, "score": 0.0, "reason": ""})
        c["windows"] += 1
        if float(res.get("score", 0.0)) >= c["score"]:
            c["score"], c["reason"] = float(res.get("score", 0.0)), res.get("reason", "")
    out, spared = [], 0
    for c in seen.values():
        if c["windows"] < cfg["min_windows"]:
            continue
        if _blockable(c["ip"], cfg) is None:
            spared += 1
            continue
        out.append(c)
    out.sort(key=lambda c: (-c["score"], -c["windows"], c["ip"]))
    return out, spared


# --- state and the IP sets -------------------------------------------------------------------------

def _active_blocks(cfg: dict, now: float) -> dict[str, float]:
    """{ip: expiry} for blocks that have not run out."""
    ddb, out, start = _client("dynamodb"), {}, None
    while True:
        kw = {"TableName": cfg["table"], "ConsistentRead": True}
        if start:
            kw["ExclusiveStartKey"] = start
        page = ddb.scan(**kw)
        for item in page.get("Items", []):
            expires = float(item["expires_at"]["N"])
            if expires > now:
                out[item["ip"]["S"]] = expires
        start = page.get("LastEvaluatedKey")
        if not start:
            return out


def _remember(cfg: dict, c: dict, now: float, first: bool) -> None:
    item = {"ip": {"S": c["ip"]}, "expires_at": {"N": str(int(now + cfg["block_seconds"]))}, "updated_at": {"N": str(int(now))},
            "score": {"N": str(round(c["score"], 4))}, "windows": {"N": str(c["windows"])}, "reason": {"S": c["reason"][:500] or "-"}}
    if first:
        item["blocked_at"] = {"N": str(int(now))}
    _client("dynamodb").put_item(TableName=cfg["table"], Item=item)


def _sync_ip_sets(cfg: dict, ips) -> dict:
    """Make each IP set hold exactly the blocked addresses of its family. Returns what changed."""
    waf, changed = _client("wafv2"), {}
    wanted = {4: set(), 6: set()}
    for ip in ips:
        addr = ipaddress.ip_address(ip)
        wanted[addr.version].add(f"{addr}/{32 if addr.version == 4 else 128}")
    for version, (name, set_id) in cfg["sets"].items():
        if not name or not set_id:
            if wanted[version]:
                raise RuntimeError(f"IPv{version} clients need blocking but IPSET_V{version}_NAME and IPSET_V{version}_ID are not set")
            continue
        for attempt in range(4):
            got = waf.get_ip_set(Name=name, Scope=cfg["scope"], Id=set_id)
            current = set(got["IPSet"]["Addresses"])
            if current == wanted[version]:
                break
            try:
                waf.update_ip_set(Name=name, Scope=cfg["scope"], Id=set_id, Addresses=sorted(wanted[version]), LockToken=got["LockToken"])
                changed[f"v{version}"] = {"added": len(wanted[version] - current), "removed": len(current - wanted[version])}
                break
            except Exception as e:  # noqa: BLE001 - someone else changed the set between our read and write: read again
                if "OptimisticLock" not in type(e).__name__ and "OptimisticLock" not in str(e) or attempt == 3:
                    raise
                time.sleep(0.2 * (attempt + 1))
    return changed


# --- entry point -----------------------------------------------------------------------------------

def run(event=None, env=None, now: float | None = None, folder: str | None = None) -> dict:
    cfg = settings(env)
    scorer, spec = _model(folder)
    now = time.time() if now is None else now
    mode, requests, origin, stats = _collect(event or {}, cfg, spec["source"], now, spec["window_seconds"])
    rows = featurizer.aggregate(requests, spec, origin)
    results = scorer.score(rows)
    wanted, spared = decide(rows, results, cfg)
    summary = {"mode": mode, "dry_run": cfg["dry_run"], "requests": len(requests), "skipped_lines": stats.get("skipped", 0),
               "windows": len(rows), "flagged_windows": sum(1 for r in results if r.get("flagged")), "candidates": len(wanted),
               "spared_by_allowlist": spared, "new_blocks": [], "extended": 0, "held_back": 0}
    if cfg["dry_run"] or not cfg["table"]:
        summary["dry_run"] = True
        summary["new_blocks"] = [{"ip": c["ip"], "score": round(c["score"], 4), "windows": c["windows"], "reason": c["reason"]} for c in wanted[: cfg["max_new"]]]
        summary["held_back"] = max(0, len(wanted) - cfg["max_new"])
        print(json.dumps({"waf_blocker": summary}))
        return summary
    active = _active_blocks(cfg, now)
    room = max(0, min(cfg["max_new"], cfg["max_blocked"] - len(active)))
    fresh = [c for c in wanted if c["ip"] not in active]
    for c in wanted:
        if c["ip"] in active:
            _remember(cfg, c, now, first=False)
            summary["extended"] += 1
    for c in fresh[:room]:
        _remember(cfg, c, now, first=True)
        active[c["ip"]] = now + cfg["block_seconds"]
        summary["new_blocks"].append({"ip": c["ip"], "score": round(c["score"], 4), "windows": c["windows"], "reason": c["reason"]})
    summary["held_back"] = len(fresh) - len(summary["new_blocks"])
    summary["ip_sets"] = _sync_ip_sets(cfg, active)
    summary["blocked_now"] = len(active)
    print(json.dumps({"waf_blocker": summary}))
    return summary


def handler(event, context=None):
    return run(event)
