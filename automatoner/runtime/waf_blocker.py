"""Lambda that acts on clients in AWS WAF from what a model sees in the request logs: an automaton.

Every run: read its orders, read the newest logs from S3, build one row per client IP and time window, score the
rows, and keep three pairs of WAF IP sets equal to the clients it is currently acting on. A DynamoDB table remembers
who, at which level and until when, so an action ends by itself.

Levels, weakest first. The rule group that comes with the function has one rule per level over that level's IP sets:
  count      WAF only counts the client's requests
  challenge  WAF shows a CAPTCHA or runs a silent challenge (only when CHALLENGE is on; it breaks API and app clients)
  block      WAF blocks
A client the model is sure about (its stricter threshold) is wanted at `block`; one it merely flags at `challenge`,
or `count` when CHALLENGE is off. What is wanted is then capped by the automaton's ceiling.

The ceiling is the most this automaton may do: paused, count, challenge or block.
  alone       it is the MODE setting
  in a swarm  it is the lowest of three Parameter Store entries, read every run: /automaton/SWARM/mode (the swarm),
              /automaton/SWARM/NAME/mode (this automaton) and /automaton/SWARM/max-mode (what the swarm is permitted
              at most, meant to be writable only by a more senior role). Without max-mode a swarm may challenge but
              not block. /automaton/SWARM/allowlist and /automaton/SWARM/overrides are read too. If they cannot be
              read, the last values seen are used for ten minutes, then the ceiling falls to count.
Changing the ceiling moves clients between the IP sets at the next run; `paused` empties them. See swarm-protocol.md.

How it is triggered:
  schedule (recommended)  no payload: reads every log object written during the last windows, so windows are complete
  S3 event                reads the objects named in the event; windows are counted from the first request in them
  {"lines": [...]}        raw log lines, for trying it by hand

Settings are environment variables (defaults in brackets):
  LOG_BUCKET, LOG_PREFIX        where the logs are; the prefix ends just before the year/month/day/hour folders
  LOOKBACK_WINDOWS [5]          windows examined per scheduled run
  DELIVERY_DELAY_SECONDS [420]  how far behind real time the logs arrive in S3 (AWS WAF writes a file every 5 minutes)
  MIN_FLAGGED_WINDOWS [2]       windows a client must be flagged in before it is acted on
  BLOCK_MINUTES [60]            how long an action lasts; a client still misbehaving is acted on again
  MAX_BLOCKED [1000]            most clients acted on at once
  MAX_NEW_BLOCKS_PER_RUN [50]   most clients added in one run (highest scores first)
  ALLOWLIST []                  comma-separated addresses or CIDR ranges that are never acted on
  MODE [count]                  the ceiling when the automaton is not in a swarm
  CHALLENGE [false]             true: this automaton may challenge
  SWARM []                      the swarm's name; empty means the automaton works alone
  AUTOMATON_NAME [function name]
  EVENT_BUS []                  EventBridge bus for the heartbeat and decision events; empty sends none
  DRY_RUN [false]               true: decide and log, change nothing
  AUTOMATONER_METRICS [on]      off: do not log the CloudWatch metrics line (volume, flags, actions, input drift)
  STATE_TABLE, WAF_SCOPE [REGIONAL]
  IP_SETS                       JSON: {"count": {"v4": [name, id], "v6": [name, id]}, "challenge": {...}, "block": {...}}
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

PROTOCOL = 1
MODES = ("paused", "count", "challenge", "block")
RANK = {m: i for i, m in enumerate(MODES)}
LEVELS = MODES[1:]
ORDERS_TTL = 600      # seconds the last orders stay usable when Parameter Store cannot be read
UPDATE_PAUSE = 1.1    # seconds between IP set updates: AWS WAF allows about one update call a second
META_KEY = "#automaton"

HERE = os.path.dirname(os.path.abspath(__file__))
CLIENTS: dict = {}   # boto3 clients, created on first use; tests put fakes here
_STATE: dict = {}    # the loaded model and the last orders, kept between invocations of a warm container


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
        identity = {}
        if os.path.exists(os.path.join(folder, "identity.json")):
            with open(os.path.join(folder, "identity.json"), encoding="utf-8") as f:
                identity = json.load(f)
        _STATE.update(folder=folder, scorer=Scorer(folder), spec=spec, identity=identity)
    return _STATE["scorer"], _STATE["spec"]


def _networks(text: str) -> tuple[list, list[str]]:
    """Addresses and CIDR ranges from a comma- or whitespace-separated string, and the entries that are neither."""
    nets, bad = [], []
    for item in str(text or "").replace(",", " ").split():
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            bad.append(item)
    return nets, bad


def settings(env=None) -> dict:
    env = os.environ if env is None else env
    allow, _ = _networks(env.get("ALLOWLIST", ""))
    mode = str(env.get("MODE", "count")).strip().lower()
    sets: dict = {}
    for level, pair in (json.loads(env["IP_SETS"]) if env.get("IP_SETS") else {}).items():
        sets[level] = {int(v.lstrip("v")): tuple(ref) for v, ref in pair.items() if ref and all(ref)}
    return {
        "bucket": env.get("LOG_BUCKET", ""), "prefix": env.get("LOG_PREFIX", ""),
        "lookback": max(1, int(env.get("LOOKBACK_WINDOWS", "5"))), "delay": int(env.get("DELIVERY_DELAY_SECONDS", "420")),
        "min_windows": max(1, int(env.get("MIN_FLAGGED_WINDOWS", "2"))), "block_seconds": int(float(env.get("BLOCK_MINUTES", "60")) * 60),
        "max_blocked": int(env.get("MAX_BLOCKED", "1000")), "max_new": int(env.get("MAX_NEW_BLOCKS_PER_RUN", "50")),
        "allow": allow, "dry_run": str(env.get("DRY_RUN", "false")).lower() in ("1", "true", "yes"),
        "mode": mode if mode in RANK else "count", "challenge": str(env.get("CHALLENGE", "false")).lower() in ("1", "true", "yes"),
        "swarm": env.get("SWARM", "").strip(), "name": env.get("AUTOMATON_NAME", "").strip() or env.get("AWS_LAMBDA_FUNCTION_NAME", "") or "automaton",
        "bus": env.get("EVENT_BUS", "").strip(),
        "table": env.get("STATE_TABLE", ""), "scope": env.get("WAF_SCOPE", "REGIONAL"), "sets": sets,
    }


# --- orders ----------------------------------------------------------------------------------------

def _until(value) -> float:
    if value in (None, ""):
        return float("inf")
    if isinstance(value, (int, float)):
        return float(value)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()


def orders(cfg: dict, now: float) -> dict:
    """What this automaton is allowed to do right now: its ceiling, who is never touched, and what was decided by hand.

    Alone, that is its own settings. In a swarm it comes from Parameter Store, and never gets more permissive because
    the parameters could not be read or made no sense.
    """
    out = {"ceiling": cfg["mode"], "limited_by": "its MODE setting", "allow": list(cfg["allow"]), "force": [], "source": "settings", "problems": []}
    if not cfg["swarm"]:
        return out
    base = f"/automaton/{cfg['swarm']}"
    names = {f"{base}/mode": "swarm_mode", f"{base}/{cfg['name']}/mode": "own_mode", f"{base}/max-mode": "max_mode",
             f"{base}/allowlist": "allowlist", f"{base}/overrides": "overrides"}
    try:
        got = _client("ssm").get_parameters(Names=list(names))
        values = {names[p["Name"]]: p["Value"] for p in got.get("Parameters", []) if p["Name"] in names}
        _STATE["orders"] = (now, cfg["swarm"], cfg["name"], values)
        out["source"] = "parameter-store"
    except Exception as e:  # noqa: BLE001 - whatever went wrong, the answer is the same: do not act on fresh air
        seen = _STATE.get("orders")
        if not seen or seen[1:3] != (cfg["swarm"], cfg["name"]) or now - seen[0] > ORDERS_TTL:
            out.update(ceiling="count", limited_by="orders that could not be read", source="fallback",
                       problems=[f"orders could not be read ({type(e).__name__}); counting only"])
            return out
        values = seen[3]
        out.update(source="cached", problems=[f"orders could not be read ({type(e).__name__}); using the ones from {int(now - seen[0])} s ago"])

    # The lowest of three wins. Listed strictest-owner first, so on a tie the report names the more senior limit.
    ceiling, limited_by = "block", "nothing"
    for key, path in (("max_mode", f"{base}/max-mode"), ("swarm_mode", f"{base}/mode"), ("own_mode", f"{base}/{cfg['name']}/mode")):
        if key in values:
            mode = values[key].strip().lower()
            if mode not in RANK:
                out["problems"].append(f"{path} is {values[key]!r}, not one of {list(MODES)}; counting only")
                mode = "count"
        elif key == "max_mode":   # blocking has to be permitted by whoever may write max-mode; nobody has
            mode, path = "challenge", f"{path} (absent: blocking is not permitted)"
        elif key == "swarm_mode":  # a swarm nobody has created yet has given no permission to act
            mode = "count"
            out["problems"].append(f"{path} does not exist; counting only")
        else:
            continue               # no entry of its own: no cap of its own
        if RANK[mode] < RANK[ceiling]:
            ceiling, limited_by = mode, path
    out["ceiling"], out["limited_by"] = ceiling, limited_by
    nets, bad = _networks(values.get("allowlist", ""))
    out["allow"] += nets
    if bad:
        out["problems"].append(f"allowlist entries that are not addresses: {bad[:5]}")
    try:
        for o in json.loads(values.get("overrides") or "[]"):
            if _until(o.get("until")) <= now:
                continue
            net = ipaddress.ip_network(str(o["client"]), strict=False)
            if o.get("action") == "allow":
                out["allow"].append(net)
            elif o.get("action") == "block":
                out["force"].append(net)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        out["problems"].append(f"overrides could not be read ({e}); ignoring them")
    return out


def effective(level: str, ceiling: str, challenge: bool) -> str | None:
    """The level actually applied: what is wanted, capped by the ceiling. None when nothing may be done."""
    rank = min(RANK[level], RANK[ceiling])
    if rank == 0:
        return None
    return "count" if MODES[rank] == "challenge" and not challenge else MODES[rank]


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
    """(trigger, requests, origin of the windows, parse stats)."""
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

def _blockable(ip: str, allow: list):
    """The parsed address, or None when it must never be acted on (allowlisted, private, or not an address)."""
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return None
    if not addr.is_global or any(addr in net for net in allow if net.version == addr.version):
        return None
    return addr


def decide(rows: list[dict], results: list[dict], cfg: dict, allow: list | None = None) -> tuple[list[dict], list[str]]:
    """Clients flagged in enough windows, strongest first, each with the level the model wants; and the clients spared."""
    allow = cfg["allow"] if allow is None else allow
    seen: dict[str, dict] = {}
    for row, res in zip(rows, results):
        if not res.get("flagged"):
            continue
        c = seen.setdefault(row["ip"], {"ip": row["ip"], "windows": 0, "sure": 0, "score": 0.0, "reason": ""})
        c["windows"] += 1
        c["sure"] += 1 if res.get("confident", True) else 0
        if float(res.get("score", 0.0)) >= c["score"]:
            c["score"], c["reason"] = float(res.get("score", 0.0)), res.get("reason", "")
    out, spared = [], []
    for c in seen.values():
        if c["windows"] < cfg["min_windows"]:
            continue
        if _blockable(c["ip"], allow) is None:
            spared.append(c["ip"])
            continue
        c["level"] = "block" if c.pop("sure") >= cfg["min_windows"] else "challenge"
        out.append(c)
    out.sort(key=lambda c: (-RANK[c["level"]], -c["score"], -c["windows"], c["ip"]))
    return out, spared


def _public(c: dict, applied: str | None) -> dict:
    return {"ip": c["ip"], "level": applied, "wanted": c["level"], "score": round(c["score"], 4), "windows": c["windows"], "reason": c["reason"]}


# --- state and the IP sets -------------------------------------------------------------------------

def _load_state(cfg: dict, now: float) -> tuple[dict[str, dict], list[dict], dict]:
    """({ip: {"expires", "level"}} still running, the ones that have run out, the automaton's own note)."""
    ddb, active, expired, meta, start = _client("dynamodb"), {}, [], {}, None
    while True:
        kw = {"TableName": cfg["table"], "ConsistentRead": True}
        if start:
            kw["ExclusiveStartKey"] = start
        page = ddb.scan(**kw)
        for item in page.get("Items", []):
            ip = item["ip"]["S"]
            if ip == META_KEY:
                meta = {"ceiling": item.get("ceiling", {}).get("S")}
                continue
            entry = {"ip": ip, "expires": float(item["expires_at"]["N"]), "level": item.get("level", {}).get("S", "block")}
            if entry["expires"] > now:
                active[ip] = entry
            else:
                expired.append(entry)
        start = page.get("LastEvaluatedKey")
        if not start:
            return active, expired, meta


def _remember(cfg: dict, c: dict, level: str, now: float, first: bool) -> None:
    item = {"ip": {"S": c["ip"]}, "expires_at": {"N": str(int(now + cfg["block_seconds"]))}, "updated_at": {"N": str(int(now))},
            "level": {"S": level}, "score": {"N": str(round(c["score"], 4))}, "windows": {"N": str(c["windows"])}, "reason": {"S": c["reason"][:500] or "-"}}
    if first:
        item["blocked_at"] = {"N": str(int(now))}
    _client("dynamodb").put_item(TableName=cfg["table"], Item=item)


def _forget(cfg: dict, ip: str) -> None:
    _client("dynamodb").delete_item(TableName=cfg["table"], Key={"ip": {"S": ip}})


def _sync_ip_sets(cfg: dict, wanted: dict[str, set]) -> dict:
    """Make each level's IP sets hold exactly the addresses wanted at that level. Returns what changed."""
    waf, changed, wrote = _client("wafv2"), {}, False
    for level in LEVELS:
        by_version = {4: set(), 6: set()}
        for cidr in wanted.get(level, ()):
            by_version[ipaddress.ip_network(cidr, strict=False).version].add(cidr)
        for version in (4, 6):
            ref = cfg["sets"].get(level, {}).get(version)
            if not ref:
                if by_version[version]:
                    raise RuntimeError(f"IPv{version} clients are wanted at level {level} but IP_SETS has no {level} v{version} set")
                continue
            name, set_id = ref
            for attempt in range(4):
                got = waf.get_ip_set(Name=name, Scope=cfg["scope"], Id=set_id)
                current = set(got["IPSet"]["Addresses"])
                if current == by_version[version]:
                    break
                if wrote:
                    time.sleep(UPDATE_PAUSE)
                try:
                    waf.update_ip_set(Name=name, Scope=cfg["scope"], Id=set_id, Addresses=sorted(by_version[version]), LockToken=got["LockToken"])
                    wrote = True
                    changed[f"{level}-v{version}"] = {"added": len(by_version[version] - current), "removed": len(current - by_version[version])}
                    break
                except Exception as e:  # noqa: BLE001 - changed under us, or too many calls: read again and retry
                    text = type(e).__name__ + str(e)
                    if not any(word in text for word in ("OptimisticLock", "Throttl", "LimitsExceeded")) or attempt == 3:
                        raise
                    time.sleep(max(UPDATE_PAUSE, 0.2) * (attempt + 1))
    return changed


def _cidr(ip: str) -> str:
    addr = ipaddress.ip_address(ip)
    return f"{addr}/{32 if addr.version == 4 else 128}"


# --- events ----------------------------------------------------------------------------------------

def _emit(cfg: dict, events: list[tuple[str, dict]], now: float) -> int:
    """Send events to the bus. Returns how many could not be sent; a problem here never stops the automaton acting."""
    if not cfg["bus"] or not events:
        return 0
    identity = _STATE.get("identity") or {}
    common = {"protocol": PROTOCOL, "swarm": cfg["swarm"] or None, "automaton": cfg["name"], "time": int(now),
              "model": {k: identity.get(k) for k in ("job_id", "model_id", "sha256", "threshold", "block_threshold", "exported_at")}}
    entries = [{"Source": "automaton.swarm", "DetailType": kind, "EventBusName": cfg["bus"], "Detail": json.dumps({**common, **detail})} for kind, detail in events]
    failed = 0
    for i in range(0, len(entries), 10):
        try:
            failed += _client("events").put_events(Entries=entries[i:i + 10]).get("FailedEntryCount", 0)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"waf_blocker_warning": f"events could not be sent: {type(e).__name__}: {e}"}))
            failed += len(entries[i:i + 10])
    return failed


# --- entry point -----------------------------------------------------------------------------------

def run(event=None, env=None, now: float | None = None, folder: str | None = None) -> dict:
    began = time.time()
    cfg = settings(env)
    scorer, spec = _model(folder)
    now = time.time() if now is None else now
    order = orders(cfg, now)
    ceiling, challenge = order["ceiling"], cfg["challenge"]
    level_of = lambda wanted: effective(wanted, ceiling, challenge)  # noqa: E731

    if ceiling == "paused" and not (isinstance(event, dict) and "lines" in event):
        trigger, requests, rows, results, stats, wanted, spared = "paused", [], [], [], {}, [], []
        scorer.score([])
    else:
        trigger, requests, origin, stats = _collect(event or {}, cfg, spec["source"], now, spec["window_seconds"])
        rows = featurizer.aggregate(requests, spec, origin)
        results = scorer.score(rows)
        wanted, spared = decide(rows, results, cfg, order["allow"])

    summary = {"automaton": cfg["name"], "swarm": cfg["swarm"] or None, "trigger": trigger, "ceiling": ceiling, "limited_by": order["limited_by"],
               "orders": order["source"],
               "problems": order["problems"], "challenge": challenge, "dry_run": cfg["dry_run"] or not cfg["table"],
               "requests": len(requests), "skipped_lines": stats.get("skipped", 0), "windows": len(rows),
               "flagged_windows": sum(1 for r in results if r.get("flagged")), "candidates": len(wanted), "spared": len(spared),
               "new_actions": [], "extended": 0, "raised": 0, "expired": 0, "released": 0, "held_back": 0}
    events: list[tuple[str, dict]] = []

    if summary["dry_run"]:
        summary["new_actions"] = [_public(c, level_of(c["level"])) for c in wanted[: cfg["max_new"]]]
        summary["held_back"] = max(0, len(wanted) - cfg["max_new"])
        return _finish(cfg, scorer, env, summary, events, now, began)

    active, expired, meta = _load_state(cfg, now)
    for old in expired:
        _forget(cfg, old["ip"])
        events.append(("ActionExpired", {"client": old["ip"], "level": old["level"]}))
    summary["expired"] = len(expired)
    for ip in [ip for ip in active if _blockable(ip, order["allow"]) is None]:  # allowlisted or overridden since it was acted on
        entry = active.pop(ip)
        _forget(cfg, ip)
        summary["released"] += 1
        events.append(("ActionSpared", {"client": ip, "level": entry["level"], "cause": "allowlist or override", "was_active": True}))

    room = max(0, min(cfg["max_new"], cfg["max_blocked"] - len(active)))
    fresh = [c for c in wanted if c["ip"] not in active]
    for c in wanted:
        if c["ip"] in active:
            had = active[c["ip"]]["level"]
            level = c["level"] if RANK[c["level"]] > RANK[had] else had   # an action is never weakened before it runs out
            _remember(cfg, c, level, now, first=False)
            active[c["ip"]] = {"ip": c["ip"], "expires": now + cfg["block_seconds"], "level": level}
            summary["extended"] += 1
            if level != had:
                summary["raised"] += 1
                events.append(("ActionRaised", {**_public(c, level_of(level)), "client": c["ip"], "from": had}))
    for c in fresh[:room]:
        _remember(cfg, c, c["level"], now, first=True)
        active[c["ip"]] = {"ip": c["ip"], "expires": now + cfg["block_seconds"], "level": c["level"]}
        summary["new_actions"].append(_public(c, level_of(c["level"])))
        events.append(("ActionAdded", {**_public(c, level_of(c["level"])), "client": c["ip"], "until": int(now + cfg["block_seconds"])}))
    held = fresh[room:]
    summary["held_back"] = len(held)
    if held:
        events.append(("ActionHeldBack", {"count": len(held), "cause": "limit", "clients": [c["ip"] for c in held[:10]]}))
    if spared:
        events.append(("ActionSpared", {"count": len(spared), "cause": "allowlist or override", "clients": spared[:10], "was_active": False}))

    sets: dict[str, set] = {level: set() for level in LEVELS}
    for ip, entry in active.items():
        applied = level_of(entry["level"])
        if applied:
            sets[applied].add(_cidr(ip))
    forced = level_of("block")
    for net in order["force"]:   # blocked by hand: a person decided, so only the ceiling applies
        if forced and not any(net.overlaps(a) for a in order["allow"] if a.version == net.version):
            sets[forced].add(str(net))
    summary["ip_sets"] = _sync_ip_sets(cfg, sets)
    summary["acting_on"] = {level: len(sets[level]) for level in LEVELS}

    if meta.get("ceiling") != ceiling:
        _client("dynamodb").put_item(TableName=cfg["table"], Item={"ip": {"S": META_KEY}, "ceiling": {"S": ceiling}, "expires_at": {"N": str(int(now + 10 * 365 * 86400))},
                                                                   "updated_at": {"N": str(int(now))}})
        events.append(("ModeApplied", {"from": meta.get("ceiling"), "to": ceiling, "orders": order["source"]}))
    return _finish(cfg, scorer, env, summary, events, now, began)


def _finish(cfg: dict, scorer, env, summary: dict, events: list, now: float, began: float) -> dict:
    summary["duration_ms"] = int((time.time() - began) * 1000)
    heartbeat = {k: v for k, v in summary.items() if k not in ("new_actions", "automaton", "swarm")}
    heartbeat.update(new_actions=len(summary["new_actions"]), inputs={k: scorer.last.get(k, 0) for k in ("missing_values", "unknown_categories", "feature_shift")})
    summary["events_failed"] = _emit(cfg, [("Heartbeat", heartbeat)] + events, now)
    print(json.dumps({"waf_blocker": summary}))
    env = os.environ if env is None else env
    name = env.get("AWS_LAMBDA_FUNCTION_NAME", "")
    if name and str(env.get("AUTOMATONER_METRICS", "on")).lower() != "off":
        acting = summary.get("acting_on") or {}
        print(scorer.metrics_line(name, {"Requests": summary["requests"], "NewActions": len(summary["new_actions"]), "HeldBack": summary["held_back"],
                                         "Counted": acting.get("count", 0), "Challenged": acting.get("challenge", 0), "Blocked": acting.get("block", 0),
                                         "SkippedLines": summary["skipped_lines"]}))
    return summary


def handler(event, context=None):
    return run(event)
