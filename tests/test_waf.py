"""From request logs to WAF blocks: featurizer, traffic simulator, splits, thresholds, scoring and the blocker export."""
import gzip
import io
import json
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from automatoner import __main__ as cli
from automatoner import config, predict, recipes, runtime
from automatoner.app import create_app
from automatoner.datasets import service as ds
from automatoner.datasets import validators
from automatoner.datasets.synth import traffic
from automatoner.export import service as exports
from automatoner.runtime import featurizer, waf_blocker
from automatoner.training import runner
from automatoner.training import tabular_common as tc
from conftest import wait_job, wait_task

SMALL = {"kind": "traffic", "format": "waf", "duration_minutes": 60, "seed": 11,
         "actors": {"shopper": 500, "busy_shopper": 10, "app_user": 60, "scraper": 6, "stealth_scraper": 4, "credential_stuffer": 4, "flood": 2}}


@pytest.fixture(scope="module")
def traffic_dataset():
    task, ds_id = ds.start_synthetic("shop traffic", "tabular_classification", SMALL)
    wait_task(task)
    assert task.status == "done", task.error
    return ds_id


@pytest.fixture(scope="module")
def bot_job(traffic_dataset):
    job = runner.create("lightgbm", traffic_dataset, None, None, {"n_estimators": 80, "max_false_positive_rate": 0.005})
    j = wait_job(job["id"])
    assert j["status"] == "done", j["error"]
    return j["id"]


# --- featurizer --------------------------------------------------------------------------------------

def waf(ts, ip, uri="/", method="GET", ua="Mozilla/5.0 (X11)", args=""):
    return json.dumps({"timestamp": int(ts * 1000), "action": "ALLOW", "httpRequest": {
        "clientIp": ip, "country": "RO", "uri": uri, "args": args, "httpMethod": method, "headers": [{"name": "user-agent", "value": ua}]}})


def test_waf_lines_become_one_row_per_client_and_window():
    lines = [waf(1000 + i * 2, "198.51.100.7", f"/products/{i}", ua="python-requests/2.32") for i in range(10)]
    lines += [waf(1001, "203.0.113.9", "/login", method="POST")] * 3          # too few requests to become a row
    lines += [waf(1070 + i, "198.51.100.7", "/static/app.js") for i in range(6)]  # the next minute
    lines += ["not json", "{}"]
    stats = {}
    rows = featurizer.aggregate(featurizer.parse(lines, "waf", stats), {"source": "waf"})
    assert stats == {"lines": 21, "skipped": 2}
    assert [(r["ip"], r["window_start"]) for r in rows] == [("198.51.100.7", 960), ("198.51.100.7", 1020)]
    first, second = rows
    assert first["requests"] == 10 and first["distinct_paths"] == 10 and first["path_diversity"] == 1.0
    assert first["mean_interarrival_s"] == 2.0 and first["interarrival_cv"] == 0.0 and first["ua_kind"] == "tool"
    assert second["requests"] == 6 and second["share_static"] == 1.0 and second["ua_kind"] == "browser"
    assert "share_4xx" not in first, "WAF logs carry no response status"
    # the caller chooses where windows start, so a scheduled job can line them up with its own clock
    assert featurizer.aggregate(featurizer.parse(lines, "waf"), {"source": "waf"}, origin=1000)[0]["window_start"] == 1000


def test_alb_lines_carry_status_and_ipv6_clients():
    line = ('https 2026-01-01T10:00:0{s}.000000Z app/shop/1 {client} 10.0.1.17:8080 0.0 0.01 0.0 {status} {status} 412 2048 '
            '"POST https://shop.example.com:443/login?next=%2F HTTP/1.1" "-" ECDHE TLSv1.2 arn:tg "Root=1-0" "shop.example.com" "-" 0')
    lines = [line.format(s=i, client="[2a00:1450::5]:4431", status=401) for i in range(5)] + [line.format(s=6, client="192.0.2.1:99", status=200)]
    rows = featurizer.aggregate(featurizer.parse(lines, "alb"), {"source": "alb"})
    assert len(rows) == 1 and rows[0]["ip"] == "2a00:1450::5"
    assert rows[0]["share_4xx"] == 1.0 and rows[0]["share_write"] == 1.0 and rows[0]["share_sensitive"] == 1.0 and rows[0]["share_query"] == 1.0
    assert rows[0]["ua_kind"] == "empty"


def test_gzip_is_detected_and_bad_specs_are_refused():
    assert list(featurizer.iter_lines(gzip.compress(b"a\n\nb\n"))) == ["a", "b"] == list(featurizer.iter_lines(b"a\nb"))
    with pytest.raises(ValueError, match="do not record the response status"):
        featurizer.normalise({"source": "waf", "features": ["requests", "share_4xx"]})
    with pytest.raises(ValueError, match="unknown features"):
        featurizer.normalise({"source": "alb", "features": ["nope"]})
    with pytest.raises(ValueError, match="log source"):
        featurizer.normalise({"source": "nginx"})


# --- splits ------------------------------------------------------------------------------------------

def test_time_split_tests_on_the_newest_rows():
    order = [5, 1, 4, 2, 3, 9, 7, 8, 6, 0]
    tr, va, te = validators.split_by_time(order, 0.2, 0.2)
    assert [order[i] for i in te] == [8, 9] and [order[i] for i in va] == [6, 7] and max(order[i] for i in tr) == 5


def test_group_split_keeps_a_client_in_one_split_and_every_class_in_each():
    groups = [f"ip{i // 5}" for i in range(500)]
    strata = ["bot" if int(g[2:]) % 10 == 0 else "legit" for g in groups]
    parts = validators.split_by_group(groups, strata, 0.2, 0.2, seed=1)
    seen = [{groups[i] for i in part} for part in parts]
    assert not (seen[0] & seen[1]) and not (seen[0] & seen[2]) and not (seen[1] & seen[2])
    assert sorted(i for part in parts for i in part) == list(range(500))
    assert all({strata[i] for i in part} == {"bot", "legit"} for part in parts)


def test_split_columns_are_kept_but_are_not_features():
    df = pd.DataFrame({"when": pd.date_range("2026-01-01", periods=200, freq="min").astype(str), "client": [f"c{i % 20}" for i in range(200)],
                       "requests": np.arange(200), "label": [i % 2 for i in range(200)]})
    blob = df.to_csv(index=False).encode()
    by_time = ds.import_upload("t", "tabular_anomaly", [("d.csv", blob)], {"split_by": "time", "time_column": "when"})
    assert by_time["status"] == "ready" and by_time["numeric_columns"] == ["requests"] and by_time["ignored_columns"] == ["when"]
    test = pd.read_csv(ds.dataset_dir(by_time["id"]) / "test.csv")
    train = pd.read_csv(ds.dataset_dir(by_time["id"]) / "train.csv")
    assert test["requests"].min() > train["requests"].max()
    by_group = ds.import_upload("g", "tabular_anomaly", [("d.csv", blob)], {"split_by": "group", "group_column": "client"})
    d = ds.dataset_dir(by_group["id"])
    assert not set(pd.read_csv(d / "train.csv")["client"]) & set(pd.read_csv(d / "test.csv")["client"])
    assert "client" not in by_group["categorical_columns"] and by_group["ignored_columns"] == ["client"]
    bad = ds.import_upload("b", "tabular_anomaly", [("d.csv", blob)], {"split_by": "time"})
    assert bad["status"] == "invalid" and "needs time_column" in bad["report"]["errors"][0]


# --- traffic simulator and log import ----------------------------------------------------------------

def test_simulated_traffic_is_reproducible_and_reads_back_in_both_log_formats():
    a, actors = traffic.simulate_requests(SMALL)
    b, _ = traffic.simulate_requests(SMALL)
    assert a == b and len(a) > 20000 and set(actors.values()) == set(SMALL["actors"])
    assert any(":" in ip for ip in actors), "some clients are IPv6"
    for fmt in ("waf", "alb", "requests"):
        stats = {}
        parsed = list(featurizer.parse(traffic.log_lines(a[:500], fmt), fmt, stats))
        assert len(parsed) == 500 and not stats.get("skipped")
        assert parsed[0]["ip"] == a[0][1] and abs(parsed[0]["ts"] - a[0][0]) < 0.002
    with pytest.raises(ValueError, match="at least one legitimate actor"):
        traffic.validate_spec({"actors": {"scraper": 3}})
    with pytest.raises(ValueError, match="unknown actors"):
        traffic.validate_spec({"actors": {"shopper": 3, "alien": 1}})


def test_traffic_dataset_is_split_by_client_and_remembers_how_rows_are_built(traffic_dataset):
    meta = ds.get(traffic_dataset)
    assert meta["status"] == "ready", meta["report"]
    assert meta["featurizer"]["source"] == "waf" and meta["positive_label"] == "bot"
    assert meta["split"]["by"] == "group" and meta["ignored_columns"] == ["window_start", "ip"]
    assert "ip" not in meta["categorical_columns"] and "window_start" not in meta["numeric_columns"]
    d = ds.dataset_dir(traffic_dataset)
    train, test = pd.read_csv(d / "train.csv"), pd.read_csv(d / "test.csv")
    assert not set(train["ip"]) & set(test["ip"]) and set(test["label"]) == {"legit", "bot"}
    assert (d / "sample_logs.jsonl.gz").exists() and (d / "labels.csv").exists()


def test_real_logs_with_a_labels_file_become_a_dataset(traffic_dataset, tmp_path, capsys):
    d = ds.dataset_dir(traffic_dataset)
    labels = pd.read_csv(d / "labels.csv")
    bots = labels[labels["label"] == "bot"][["ip", "label"]]
    (tmp_path / "bots.csv").write_text(bots.to_csv(index=False))
    code = cli.main(["datasets", "add", str(d / "sample_logs.jsonl.gz"), "--category", "tabular_classification", "--name", "from logs",
                     "--from-logs", "waf", "--labels", str(tmp_path / "bots.csv"), "--default-label", "legit", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["status"] == "ready", out
    meta = ds.get(out["id"])
    assert meta["source"] == "logs" and meta["positive_label"] == "bot" and meta["featurizer"]["window_seconds"] == 60
    assert meta["log_stats"]["skipped"] == 0 and meta["split"]["by"] == "group"
    all_rows = pd.read_csv(ds.dataset_dir(out["id"]) / "all.csv")
    assert set(all_rows[all_rows["label"] == "bot"]["ip"]) <= set(bots["ip"])
    # a classifier cannot be trained on logs nobody labelled
    with pytest.raises(ValueError, match="needs labels"):
        ds.import_upload("x", "tabular_classification", [("l.jsonl.gz", (d / "sample_logs.jsonl.gz").read_bytes())], {"featurizer": {"source": "waf"}})
    with pytest.raises(ValueError, match="no rows came out"):
        ds.import_upload("x", "tabular_anomaly", [("l.jsonl", b"garbage\nmore garbage\n")], {"featurizer": {"source": "waf"}})


# --- thresholds --------------------------------------------------------------------------------------

def test_threshold_respects_the_false_positive_budget():
    rng = np.random.default_rng(0)
    neg, pos = rng.normal(0, 1, 5000), rng.normal(3, 1, 500)
    score, positive = np.r_[neg, pos], np.r_[np.zeros(5000, bool), np.ones(500, bool)]
    loose, _ = tc.pick_threshold(score, positive, max_fpr=0.05)
    strict, note = tc.pick_threshold(score, positive, max_fpr=0.001)
    assert strict > loose and "0.1% false positives" in note
    for thr, budget in ((loose, 0.05), (strict, 0.001)):
        assert (neg >= thr).mean() <= budget
    assert (pos >= loose).mean() > (pos >= strict).mean()
    precise, _ = tc.pick_threshold(score, positive, min_precision=0.99)
    flagged = score >= precise
    assert positive[flagged].mean() >= 0.99
    assert tc.pick_threshold(score, positive) == (None, "") and tc.pick_threshold(neg, np.zeros(5000, bool), max_fpr=0.01)[0] is None


def test_threshold_prefers_fewer_false_alarms_when_nothing_more_is_caught():
    # perfectly separable: every threshold between 0.2 and 0.9 catches all positives; the budget must not pull it down into the negatives
    score = np.r_[np.linspace(0.0, 0.2, 1000), np.full(50, 0.9)]
    positive = np.r_[np.zeros(1000, bool), np.ones(50, bool)]
    thr, _ = tc.pick_threshold(score, positive, max_fpr=0.05)
    assert 0.2 < thr < 0.9
    tiny, note = tc.pick_threshold(score[-60:], positive[-60:], max_fpr=0.001)
    assert tiny is not None and "too few to measure" in note
    _, note = tc.pick_threshold(np.r_[0.5, 0.5, 0.5, 0.5], np.array([True, False, False, False]), min_precision=0.9)
    assert "not reachable" in note


def test_training_records_the_threshold_and_the_trade_off(bot_job):
    m = runner.manifest(bot_job)
    infer, test = m["inference"], m["metrics"]["test"]
    assert infer["positive_class"] == "bot" and 0 < infer["threshold"] < 1 and "0.5% false positives" in m["threshold_source"]
    assert infer["typical"]["ua_kind"] == "browser" and infer["typical"]["share_static"] > 0.3
    assert test["flag_recall"] > 0.9 and test["false_positive_rate"] < 0.02 and test["flag_precision"] > 0.9
    points = m["operating_points"]
    assert sum(p["chosen"] for p in points) == 1 and {"target", "precision", "recall", "false_positive_rate", "flagged_share"} <= set(points[0])
    assert [p["threshold"] for p in points] == sorted((p["threshold"] for p in points), reverse=True)
    assert m["artifacts"]["featurizer"] == "featurizer.json" and m["featurizer"]["source"] == "waf"


def test_a_threshold_on_many_classes_needs_to_know_which_one_to_flag():
    df = pd.DataFrame({"x": np.concatenate([np.random.default_rng(i).normal(i, 0.3, 80) for i in range(3)]), "label": np.repeat(["a", "b", "c"], 80)})
    d = ds.import_upload("three", "tabular_classification", [("d.csv", df.to_csv(index=False).encode())])
    j = wait_job(runner.create("logistic_regression", d["id"], None, None, {"max_false_positive_rate": 0.01})["id"])
    assert j["status"] == "error" and "positive_class" in j["error"]
    j = wait_job(runner.create("logistic_regression", d["id"], None, None, {"max_false_positive_rate": 0.01, "positive_class": "c"})["id"])
    assert j["status"] == "done", j["error"]
    assert runner.manifest(j["id"])["inference"]["positive_class"] == "c"


# --- scoring -----------------------------------------------------------------------------------------

BOT = {"requests": 240, "distinct_paths": 1, "path_diversity": 0.004, "share_write": 0.9, "share_query": 0, "share_static": 0, "share_sensitive": 1,
       "mean_interarrival_s": 0.25, "interarrival_cv": 1.0, "distinct_user_agents": 6, "ua_kind": "browser"}


def test_scoring_flags_a_bot_and_says_why(bot_job):
    shopper = predict.sample_record(bot_job)
    quiet, loud = predict.score_records(bot_job, [shopper, BOT])
    assert quiet["label"] == "legit" and quiet["flagged"] is False and quiet["reasons"] == []
    assert loud["label"] == "bot" and loud["flagged"] is True and loud["score"] > 0.9
    assert loud["reasons"] and {r["feature"] for r in loud["reasons"]} <= set(BOT)
    top = loud["reasons"][0]
    assert top["value"] == BOT[top["feature"]] and top["feature"] in loud["reason"] and "typical" in loud["reason"]
    with pytest.raises(ValueError, match="requests must be a number"):
        predict.score_records(bot_job, [{**BOT, "requests": "many"}])
    with pytest.raises(ValueError, match="unknown job"):
        predict.score_records("job-nope", [BOT])
    assert predict.score_records(bot_job, []) == []


def test_the_exported_handler_uses_the_trained_threshold(bot_job):
    """The Lambda package, run as Lambda would, must decide exactly as in-process scoring does."""
    task, export_id = exports.start(bot_job, "lambda_zip", {"function_name": "bots"})
    wait_task(task)
    assert task.status == "done", task.error
    pkg = config.exports_dir() / export_id / "package"
    records = [predict.sample_record(bot_job), BOT]
    code = f"import json,handler;print(json.dumps(handler.handler({{'records': {records!r}}})))"
    out = json.loads(subprocess.run([sys.executable, "-c", code], cwd=pkg, capture_output=True, text=True, check=True).stdout)["results"]
    assert out == predict.score_records(bot_job, records)
    # the joblib bundle applies the same threshold
    task, export_id = exports.start(bot_job, "joblib", {})
    wait_task(task)
    got = subprocess.run([sys.executable, "predict.py"], cwd=config.exports_dir() / export_id / "package", input=json.dumps({"records": records}),
                         capture_output=True, text=True, check=True).stdout
    assert [r["label"] for r in json.loads(got)] == ["legit", "bot"]


def test_replaying_logs_names_the_bots_and_spares_the_shoppers(bot_job, traffic_dataset, tmp_path, capsys):
    d = ds.dataset_dir(traffic_dataset)
    actor = pd.read_csv(d / "labels.csv").set_index("ip")["actor"]
    table, summary = predict.score_logs(bot_job, [d / "sample_logs.jsonl.gz"])
    assert summary["rows"] == len(table) and summary["skipped_lines"] == 0 and {"ip", "window_start", "score", "flagged", "reason"} <= set(table.columns)
    blocked = [c["ip"] for c in summary["top"] if c["would_block"]]
    assert blocked and summary["would_block"] == len(blocked)
    wrong = [ip for ip in blocked if actor[ip] in traffic.LEGIT]
    assert len(wrong) <= 1, f"shoppers that would be blocked: {wrong}"
    out = tmp_path / "scored.csv"
    code = cli.main(["predict", "--job", bot_job, "--logs", str(d / "sample_logs.jsonl.gz"), "--out", str(out)])
    text = capsys.readouterr().out
    assert code == 0 and "would be blocked" in text and blocked[0] in text and len(pd.read_csv(out)) == len(table)
    code = cli.main(["predict", "--job", bot_job, "--record", json.dumps(BOT)])
    assert code == 0 and json.loads(capsys.readouterr().out)["flagged"] is True
    # a table of the model's columns works too
    code = cli.main(["predict", "--job", bot_job, str(d / "test.csv"), "--json"])
    assert code == 0 and json.loads(capsys.readouterr().out)["rows"] == len(pd.read_csv(d / "test.csv"))


def test_scoring_over_http(bot_job, anomaly_dataset):
    client = TestClient(create_app(), base_url="http://127.0.0.1:8765")
    rec = client.get(f"/api/jobs/{bot_job}/predict").json()["record"]
    assert set(rec) == set(BOT)
    r = client.post(f"/api/jobs/{bot_job}/predict", json={"records": [rec, BOT]})
    assert r.status_code == 200 and [x["flagged"] for x in r.json()["results"]] == [False, True]
    assert client.post(f"/api/jobs/{bot_job}/predict", json={"records": [{"requests": "x"}]}).status_code == 400
    assert client.post(f"/api/jobs/{bot_job}/predict", json={"records": [BOT] * 1001}).status_code == 400
    assert client.get("/api/jobs/job-nope/predict").status_code == 400
    # anomaly models answer through the same route
    j = wait_job(runner.create("isolation_forest", anomaly_dataset, None, None, {"max_false_positive_rate": 0.01})["id"])
    m = runner.manifest(j["id"])
    assert "1% false positives" in m["threshold_source"] and m["metrics"]["test"]["false_positive_rate"] < 0.05 and m["operating_points"]
    res = client.post(f"/api/jobs/{j['id']}/predict", json={"records": [{"hour": 12, "requests": 900, "error_rate": 0.4, "kind": "b"}]}).json()["results"][0]
    assert res["is_anomaly"] is True and res["flagged"] is True and res["reason"]


# --- the WAF blocker ---------------------------------------------------------------------------------

class FakeS3:
    def __init__(self):
        self.objects = {}
        self.read = []

    def put(self, key, lines, modified):
        self.objects[key] = (gzip.compress("\n".join(lines).encode()), datetime.fromtimestamp(modified, tz=timezone.utc))

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        return {"Contents": [{"Key": k, "LastModified": m} for k, (_, m) in sorted(self.objects.items()) if k.startswith(Prefix)]}

    def get_object(self, Bucket, Key):
        self.read.append(Key)
        return {"Body": io.BytesIO(self.objects[Key][0])}


class FakeDynamo:
    def __init__(self):
        self.items = {}

    def scan(self, **kw):
        return {"Items": list(self.items.values())}

    def put_item(self, TableName, Item):
        self.items[Item["ip"]["S"]] = {**self.items.get(Item["ip"]["S"], {}), **Item}


class OptimisticLock(Exception):
    pass


class FakeWaf:
    def __init__(self, conflicts=0):
        self.sets = {"id4": set(), "id6": set()}
        self.updates, self.conflicts = 0, conflicts

    def get_ip_set(self, Name, Scope, Id):
        return {"IPSet": {"Addresses": sorted(self.sets[Id])}, "LockToken": f"t{self.updates}"}

    def update_ip_set(self, Name, Scope, Id, Addresses, LockToken):
        if self.conflicts:
            self.conflicts -= 1
            raise OptimisticLock("WAFOptimisticLockException")
        self.sets[Id] = set(Addresses)
        self.updates += 1


ENV = {"LOG_BUCKET": "aws-waf-logs-test", "LOG_PREFIX": "AWSLogs/1/WAFLogs/eu-west-1/shop/", "DELIVERY_DELAY_SECONDS": "420", "STATE_TABLE": "state",
       "IPSET_V4_NAME": "b-v4", "IPSET_V4_ID": "id4", "IPSET_V6_NAME": "b-v6", "IPSET_V6_ID": "id6"}


@pytest.fixture
def aws(bot_job, monkeypatch):
    """Twenty minutes of simulated traffic in S3 the way AWS WAF writes it: several files per five minutes, in hour folders."""
    requests, actors = traffic.simulate_requests({**SMALL, "duration_minutes": 20, "seed": 4})
    s3, start = FakeS3(), traffic.EPOCH
    for five in range(4):
        chunk = [r for r in requests if start + five * 300 <= r[0] < start + (five + 1) * 300]
        for part in range(3):  # each file holds an arbitrary share of the period, as the AWS documentation warns
            when = datetime.fromtimestamp(start + five * 300, tz=timezone.utc)
            key = f"{ENV['LOG_PREFIX']}{when:%Y/%m/%d/%H/%M}/1_waflogs_eu-west-1_shop_{when:%Y%m%dT%H%MZ}_{part}.log.gz"
            s3.put(key, list(traffic.log_lines(chunk[part::3], "waf")), start + (five + 1) * 300 + 20)
    s3.put(f"{ENV['LOG_PREFIX']}2025/12/31/23/55/old.log.gz", ["{}"], start - 3600)
    fakes = {"s3": s3, "dynamodb": FakeDynamo(), "wafv2": FakeWaf()}
    monkeypatch.setattr(waf_blocker, "CLIENTS", fakes)
    return {**fakes, "actors": actors, "folder": str(runner.job_dir(bot_job) / "model"), "now": start + 15 * 60 + 420}


def test_blocker_reads_recent_logs_blocks_bots_and_lets_blocks_expire(aws):
    run = lambda **kw: waf_blocker.run({}, env={**ENV, **kw.pop("env", {})}, folder=aws["folder"], **kw)  # noqa: E731
    s = run(now=aws["now"])
    assert s["mode"] == "scheduled" and s["dry_run"] is False and s["requests"] > 1000 and s["windows"] > 20
    assert not any("2025/12/31" in k for k in aws["s3"].read), "only the hour folders of the examined range are listed"
    blocked = {b["ip"] for b in s["new_blocks"]}
    assert blocked and all(aws["actors"][ip] not in traffic.LEGIT for ip in blocked), {ip: aws["actors"][ip] for ip in blocked}
    assert all(b["reason"] and b["windows"] >= 2 for b in s["new_blocks"])
    assert aws["wafv2"].sets["id4"] == {f"{ip}/32" for ip in blocked if ":" not in ip} and s["blocked_now"] == len(blocked)
    item = aws["dynamodb"].items[next(iter(blocked))]
    assert int(item["expires_at"]["N"]) == int(aws["now"]) + 3600 and item["reason"]["S"] and "blocked_at" in item

    # the next minute: the same clients are still misbehaving, so nothing new, and their blocks are pushed out
    updates = aws["wafv2"].updates
    again = run(now=aws["now"] + 60)
    assert again["new_blocks"] == [] and again["extended"] >= 1 and aws["wafv2"].updates == updates

    # two hours later the traffic is gone: every block has run out and the IP set is emptied
    later = run(now=aws["now"] + 7200)
    assert later["requests"] == 0 and later["blocked_now"] == 0 and aws["wafv2"].sets["id4"] == set()


def test_blocker_safeties_allowlist_limits_dry_run_and_lock_retries(aws):
    run = lambda env, **kw: waf_blocker.run({}, env={**ENV, **env}, now=aws["now"], folder=aws["folder"], **kw)  # noqa: E731
    dry = run({"DRY_RUN": "true"})
    wanted = [b["ip"] for b in dry["new_blocks"]]
    assert dry["dry_run"] is True and len(wanted) >= 2 and aws["dynamodb"].items == {} and aws["wafv2"].updates == 0

    spared = run({"DRY_RUN": "true", "ALLOWLIST": f"{wanted[0]}, 10.0.0.0/8"})
    assert wanted[0] not in {b["ip"] for b in spared["new_blocks"]} and spared["spared_by_allowlist"] == 1

    assert run({"DRY_RUN": "true", "MIN_FLAGGED_WINDOWS": "99"})["candidates"] == 0

    capped = run({"MAX_NEW_BLOCKS_PER_RUN": "1"})
    assert [b["ip"] for b in capped["new_blocks"]] == wanted[:1] and capped["held_back"] == len(wanted) - 1 and capped["blocked_now"] == 1
    full = run({"MAX_BLOCKED": "1"})
    assert full["new_blocks"] == [] and full["blocked_now"] == 1

    aws["wafv2"].conflicts = 2  # someone else changed the set twice between our read and our write
    assert len(run({})["new_blocks"]) == len(wanted) - 1 and len(aws["wafv2"].sets["id4"] | aws["wafv2"].sets["id6"]) == len(wanted)


def test_blocker_never_blocks_private_or_malformed_addresses():
    cfg = waf_blocker.settings({"ALLOWLIST": "198.51.100.0/24"})
    rows = [{"ip": ip} for ip in ("10.1.2.3", "not-an-ip", "198.51.100.9", "8.8.8.8", "8.8.8.8", "2a00:1450::5", "2a00:1450::5", "9.9.9.9")]
    results = [{"flagged": True, "score": 0.9, "reason": "r"}] * 7 + [{"flagged": False, "score": 0.1}]
    wanted, spared = waf_blocker.decide(rows * 2, results * 2, cfg)
    assert {c["ip"] for c in wanted} == {"8.8.8.8", "2a00:1450::5"} and spared == 3


def test_waf_blocker_export_runs_locally_and_ships_what_the_function_needs(bot_job):
    opts = {o["id"]: o for o in exports.options_for(bot_job)}
    assert opts["waf_blocker"]["available"]
    task, export_id = exports.start(bot_job, "waf_blocker", {"function_name": "Shop Blocker", "block_minutes": 30})
    wait_task(task)
    assert task.status == "done", task.error
    pkg = config.exports_dir() / export_id / "package"
    files = {p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file()}
    assert {"README.md", "template.yaml", "main.tf", "build.sh", "test_local.py", "sample_logs.jsonl.gz", "src/waf_blocker.py", "src/featurizer.py",
            "src/scoring.py", "src/model.onnx", "src/features.json", "src/inference.json", "src/featurizer.json", "src/requirements.txt"} == files
    for name in ("waf_blocker", "featurizer", "scoring"):  # the deployed code is the code that built the training data
        assert (pkg / "src" / f"{name}.py").read_text() == runtime.source(name)
    import yaml

    class Cfn(yaml.SafeLoader):
        pass
    Cfn.add_multi_constructor("!", lambda loader, suffix, node: {suffix: getattr(loader, f"construct_{node.id}")(node)})
    sam = yaml.load((pkg / "template.yaml").read_text(), Loader=Cfn)
    assert sam["Parameters"]["RuleAction"]["Default"] == "Count" and sam["Parameters"]["BlockMinutes"]["Default"] == 30
    fn = sam["Resources"]["Blocker"]["Properties"]
    assert fn["FunctionName"] == "shop-blocker" and fn["Handler"] == "waf_blocker.handler" and fn["ReservedConcurrentExecutions"] == 1
    assert set(sam["Resources"]) == {"BlockedV4", "BlockedV6", "RuleGroup", "State", "Blocker"}
    text = (pkg / "main.tf").read_text() + (pkg / "README.md").read_text()
    assert "__" not in text.replace("__init__", ""), "a template placeholder was left unfilled"
    out = subprocess.run([sys.executable, "test_local.py"], cwd=pkg, capture_output=True, text=True, check=True)
    summary = json.loads(out.stdout)["waf_blocker"]
    assert summary["dry_run"] is True and summary["candidates"] >= 1 and "would be blocked" in out.stderr


def test_blocker_export_needs_a_model_trained_on_logs(classification_dataset):
    j = wait_job(runner.create("logistic_regression", classification_dataset, None, None, {})["id"])
    opt = next(o for o in exports.options_for(j["id"]) if o["id"] == "waf_blocker")
    assert not opt["available"] and "request logs" in opt["reason"]
    with pytest.raises(ValueError, match="not trained on a dataset built from request logs"):
        predict.score_logs(j["id"], [])


def test_the_waf_recipe_describes_a_valid_pipeline():
    r = recipes.get("waf-bot-blocker")
    spec = traffic.validate_spec(r["dataset"]["spec"])
    assert spec["featurizer"]["source"] == "waf" and r["export"]["exporter"] == "waf_blocker" and r["train"]["max_false_positive_rate"] > 0
