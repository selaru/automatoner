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


def test_a_second_stricter_threshold_separates_sure_from_merely_flagged():
    """Overlapping classes, so the two bars cannot land in the same place."""
    rng = np.random.default_rng(5)
    n = 4000
    bot = rng.random(n) < 0.2
    df = pd.DataFrame({"signal": np.where(bot, rng.normal(2.0, 1.0, n), rng.normal(0.0, 1.0, n)).round(4), "label": np.where(bot, "bot", "legit")})
    d = ds.import_upload("noisy", "tabular_classification", [("d.csv", df.to_csv(index=False).encode())], {"valid": 0.25, "test": 0.25})
    j = wait_job(runner.create("logistic_regression", d["id"], None, None, {"max_false_positive_rate": 0.05, "block_max_false_positive_rate": 0.005})["id"])
    assert j["status"] == "done", j["error"]
    m = runner.manifest(j["id"])
    infer, test = m["inference"], m["metrics"]["test"]
    assert infer["block_threshold"] > infer["threshold"] and "0.5% false positives" in m["block_threshold_source"]
    assert test["block_recall"] < test["flag_recall"] and test["block_false_positive_rate"] <= test["false_positive_rate"] and test["block_precision"] >= test["flag_precision"]
    points = m["operating_points"]
    assert sum(p["block"] for p in points) == 1 and sum(p["chosen"] for p in points) == 1 and next(p for p in points if p["block"])["threshold"] == infer["block_threshold"]
    quiet, flagged, sure = predict.score_records(j["id"], [{"signal": 0.0}, {"signal": 2.2}, {"signal": 6.0}])
    assert (quiet["flagged"], quiet["confident"]) == (False, False)
    assert (flagged["flagged"], flagged["confident"]) == (True, False), "past the looser bar only: a challenge, not a block"
    assert (sure["flagged"], sure["confident"]) == (True, True)
    # an anomaly model gets the same second bar, on its 0..1 score
    a = df.assign(label=bot.astype(int))
    da = ds.import_upload("noisy anomalies", "tabular_anomaly", [("d.csv", a.to_csv(index=False).encode())], {"valid": 0.25, "test": 0.25})
    ja = wait_job(runner.create("isolation_forest", da["id"], None, None, {"max_false_positive_rate": 0.1, "block_max_false_positive_rate": 0.01})["id"])
    ia = runner.manifest(ja["id"])["inference"]
    assert ja["status"] == "done" and 0.5 < ia["block_threshold"] <= 1.0
    low, high = predict.score_records(ja["id"], [{"signal": 2.6}, {"signal": 9.0}])
    assert high["flagged"] and high["confident"] and not (low["confident"] and not low["flagged"])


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
    assert code == 0 and "would be acted on" in text and blocked[0] in text and len(pd.read_csv(out)) == len(table)
    assert all(c["level"] == "block" for c in summary["top"] if c["would_block"]) and "LEVEL" in text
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


# --- the WAF automaton -------------------------------------------------------------------------------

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

    def delete_item(self, TableName, Key):
        self.items.pop(Key["ip"]["S"], None)

    def clients(self):
        return {k: v for k, v in self.items.items() if not k.startswith("#")}


class OptimisticLock(Exception):
    pass


LEVELS = ("count", "challenge", "block")


class FakeWaf:
    def __init__(self, conflicts=0):
        self.sets = {f"{level}-v{v}": set() for level in LEVELS for v in (4, 6)}
        self.updates, self.conflicts = 0, conflicts

    def get_ip_set(self, Name, Scope, Id):
        return {"IPSet": {"Addresses": sorted(self.sets[Id])}, "LockToken": f"t{self.updates}"}

    def update_ip_set(self, Name, Scope, Id, Addresses, LockToken):
        if self.conflicts:
            self.conflicts -= 1
            raise OptimisticLock("WAFOptimisticLockException")
        self.sets[Id] = set(Addresses)
        self.updates += 1

    def at(self, level):
        return self.sets[f"{level}-v4"] | self.sets[f"{level}-v6"]


class FakeSsm:
    def __init__(self):
        self.values, self.down = {}, False

    def get_parameters(self, Names):
        if self.down:
            raise ConnectionError("Parameter Store is unreachable")
        return {"Parameters": [{"Name": n, "Value": self.values[n]} for n in Names if n in self.values]}


class FakeEvents:
    def __init__(self):
        self.sent, self.down = [], False

    def put_events(self, Entries):
        if self.down:
            raise ConnectionError("no bus")
        assert len(Entries) <= 10
        self.sent += [(e["DetailType"], json.loads(e["Detail"]), e["Source"], e["EventBusName"]) for e in Entries]
        return {"FailedEntryCount": 0}

    def of(self, kind):
        return [d for k, d, _, _ in self.sent if k == kind]


ENV = {"LOG_BUCKET": "aws-waf-logs-test", "LOG_PREFIX": "AWSLogs/1/WAFLogs/eu-west-1/shop/", "DELIVERY_DELAY_SECONDS": "420", "STATE_TABLE": "state",
       "MODE": "block", "AUTOMATON_NAME": "scraper",
       "IP_SETS": json.dumps({level: {f"v{v}": [f"b-{level}-v{v}", f"{level}-v{v}"] for v in (4, 6)} for level in LEVELS})}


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
    fakes = {"s3": s3, "dynamodb": FakeDynamo(), "wafv2": FakeWaf(), "ssm": FakeSsm(), "events": FakeEvents()}
    monkeypatch.setattr(waf_blocker, "CLIENTS", fakes)
    monkeypatch.setattr(waf_blocker, "UPDATE_PAUSE", 0)
    monkeypatch.setattr(waf_blocker, "_STATE", {})
    folder = str(runner.job_dir(bot_job) / "model")

    def run(env=None, at=0, **kw):
        return waf_blocker.run({}, env={**ENV, **(env or {})}, now=start + 15 * 60 + 420 + at, folder=kw.pop("folder", folder), **kw)
    return {**fakes, "actors": actors, "folder": folder, "now": start + 15 * 60 + 420, "run": run}


def test_automaton_reads_recent_logs_blocks_bots_and_lets_actions_expire(aws):
    s = aws["run"]()
    assert s["trigger"] == "scheduled" and s["ceiling"] == "block" and s["orders"] == "settings" and s["dry_run"] is False
    assert s["requests"] > 1000 and s["windows"] > 20
    assert not any("2025/12/31" in k for k in aws["s3"].read), "only the hour folders of the examined range are listed"
    blocked = {a["ip"] for a in s["new_actions"]}
    assert blocked and all(aws["actors"][ip] not in traffic.LEGIT for ip in blocked), {ip: aws["actors"][ip] for ip in blocked}
    assert all(a["reason"] and a["windows"] >= 2 and a["level"] == "block" for a in s["new_actions"]), "one threshold: every flag is sure"
    waf = aws["wafv2"]
    assert waf.sets["block-v4"] == {f"{ip}/32" for ip in blocked if ":" not in ip} and not waf.at("count") and not waf.at("challenge")
    assert s["acting_on"] == {"count": 0, "challenge": 0, "block": len(blocked)}
    item = aws["dynamodb"].items[next(iter(blocked))]
    assert int(item["expires_at"]["N"]) == int(aws["now"]) + 3600 and item["level"]["S"] == "block" and item["reason"]["S"] and "blocked_at" in item

    # the next minute: the same clients are still misbehaving, so nothing new, and their actions are pushed out
    updates = waf.updates
    again = aws["run"](at=60)
    assert again["new_actions"] == [] and again["extended"] >= 1 and waf.updates == updates

    # two hours later the traffic is gone: every action has run out, is forgotten, and the IP sets are emptied
    later = aws["run"](at=7200)
    assert later["requests"] == 0 and later["expired"] == len(blocked) and later["acting_on"]["block"] == 0
    assert not waf.at("block") and aws["dynamodb"].clients() == {}


def test_the_ceiling_moves_clients_between_levels_without_touching_rules(aws):
    """Count is the default. Raising, lowering and pausing only ever change which IP set a client sits in."""
    counted = aws["run"]({"MODE": "count"})
    clients = {waf_blocker._cidr(a["ip"]) for a in counted["new_actions"]}
    waf = aws["wafv2"]
    assert clients and waf.at("count") == clients and not waf.at("block")
    assert all(a["level"] == "count" and a["wanted"] == "block" for a in counted["new_actions"])
    assert aws["run"]({"MODE": ""})["ceiling"] == "count" and aws["run"]({"MODE": "nonsense"})["ceiling"] == "count"

    raised = aws["run"]({"MODE": "block"}, at=60)
    assert raised["new_actions"] == [] and waf.at("block") == clients and not waf.at("count")
    # challenge is off for this automaton, so a ceiling of challenge means counting: an API client cannot pass a CAPTCHA
    assert aws["run"]({"MODE": "challenge"}, at=60)["acting_on"] == {"count": len(clients), "challenge": 0, "block": 0}
    assert aws["run"]({"MODE": "challenge", "CHALLENGE": "true"}, at=60)["acting_on"]["challenge"] == len(clients)

    paused = aws["run"]({"MODE": "paused"}, at=120)
    assert paused["trigger"] == "paused" and paused["requests"] == 0 and not (waf.at("count") | waf.at("challenge") | waf.at("block"))
    assert len(aws["dynamodb"].clients()) == len(clients), "pausing forgets nobody"
    back = aws["run"]({"MODE": "block"}, at=180)   # three minutes on, a newly arrived bot may join them
    assert clients <= waf.at("block") and back["extended"] == len(clients) and not waf.at("count")


def test_a_model_with_two_thresholds_challenges_what_it_is_not_sure_about(aws, tmp_path):
    import shutil
    folder = tmp_path / "model"
    shutil.copytree(aws["folder"], folder)
    infer = json.loads((folder / "inference.json").read_text())
    (folder / "inference.json").write_text(json.dumps({**infer, "block_threshold": 1.1}))   # nothing is ever sure enough
    waf = aws["wafv2"]
    s = aws["run"]({"CHALLENGE": "true"}, folder=str(folder))
    assert s["new_actions"] and all(a["wanted"] == "challenge" and a["level"] == "challenge" for a in s["new_actions"])
    assert len(waf.at("challenge")) == len(s["new_actions"]) and not waf.at("block")
    # without challenge, the unsure ones are only counted, even at a ceiling of block
    assert aws["run"]({"CHALLENGE": "false"}, at=60, folder=str(folder))["acting_on"] == {"count": len(s["new_actions"]), "challenge": 0, "block": 0}
    # the model becomes sure: the action is raised, never lowered
    (folder / "inference.json").write_text(json.dumps(infer))
    waf_blocker._STATE.clear()
    up = aws["run"]({"CHALLENGE": "true"}, at=60, folder=str(folder))
    assert up["raised"] == len(s["new_actions"]) and len(waf.at("block")) == len(s["new_actions"]) and not waf.at("challenge")
    assert {e["from"] for e in aws["events"].of("ActionRaised")} == set()   # no bus configured: nothing was sent


def test_levels_and_ceilings():
    eff = waf_blocker.effective
    assert [eff("block", c, True) for c in waf_blocker.MODES] == [None, "count", "challenge", "block"]
    assert [eff("challenge", c, True) for c in waf_blocker.MODES] == [None, "count", "challenge", "challenge"]
    assert [eff("block", c, False) for c in waf_blocker.MODES] == [None, "count", "count", "block"]
    assert [eff("challenge", c, False) for c in waf_blocker.MODES] == [None, "count", "count", "count"]
    cfg = waf_blocker.settings({})
    rows = [{"ip": "8.8.8.8"}] * 3 + [{"ip": "9.9.9.9"}] * 3
    results = [{"flagged": True, "confident": True, "score": 0.99, "reason": "r"}] * 3 + [{"flagged": True, "confident": False, "score": 0.7, "reason": "r"}] * 2 + [{"flagged": True, "confident": True, "score": 0.99}]
    wanted, _ = waf_blocker.decide(rows, results, cfg)
    assert [(c["ip"], c["level"]) for c in wanted] == [("8.8.8.8", "block"), ("9.9.9.9", "challenge")], "sure in one window only is not sure"


def test_in_a_swarm_the_orders_come_from_parameter_store_and_fail_safe(aws):
    ssm, waf, env = aws["ssm"], aws["wafv2"], {"SWARM": "prod-alb-shop", "MODE": "block"}
    base = "/automaton/prod-alb-shop"

    nobody = aws["run"](env)
    assert nobody["ceiling"] == "count" and "does not exist" in nobody["problems"][0], "a swarm nobody created has given no permission"
    clients = waf.at("count")
    assert clients and not waf.at("block")

    # blocking has to be permitted: without max-mode, a swarm set to block gets as far as challenge and no further
    ssm.values = {f"{base}/mode": "block"}
    capped = aws["run"](env, at=60)
    assert capped["ceiling"] == "challenge" and "max-mode (absent" in capped["limited_by"] and capped["problems"] == [] and not waf.at("block")
    ssm.values[f"{base}/max-mode"] = "count"
    low = aws["run"](env, at=60)
    assert low["ceiling"] == "count" and low["limited_by"] == f"{base}/max-mode"
    ssm.values[f"{base}/max-mode"] = "block"

    ssm.values[f"{base}/scraper/mode"] = "count"
    own = aws["run"](env, at=60)
    assert own["ceiling"] == "count" and own["limited_by"] == f"{base}/scraper/mode", "the lowest of the three"
    ssm.values[f"{base}/scraper/mode"] = "block"
    s = aws["run"](env, at=60)
    assert s["ceiling"] == "block" and s["orders"] == "parameter-store" and waf.at("block") == clients
    del ssm.values[f"{base}/scraper/mode"]
    assert aws["run"](env, at=60)["ceiling"] == "block", "no entry of its own: the swarm's mode applies"
    ssm.values[f"{base}/mode"] = "Bloc"
    odd = aws["run"](env, at=60)
    assert odd["ceiling"] == "count" and "not one of" in odd["problems"][0]

    # Parameter Store goes away: the last orders hold for ten minutes, then the automaton only counts
    ssm.values[f"{base}/mode"] = "block"
    aws["run"](env, at=60)
    ssm.down = True
    held = aws["run"](env, at=120)
    assert held["ceiling"] == "block" and held["orders"] == "cached" and clients <= waf.at("block")
    lost = aws["run"](env, at=60 + 601)
    assert lost["ceiling"] == "count" and lost["orders"] == "fallback" and not waf.at("block") and clients <= waf.at("count")
    ssm.down = False

    # the kill switch for the whole swarm
    ssm.values[f"{base}/mode"] = "paused"
    assert aws["run"](env, at=700)["ceiling"] == "paused" and not (waf.at("count") | waf.at("block"))


def test_swarm_allowlist_and_overrides_release_and_force_clients(aws):
    ssm, waf, env = aws["ssm"], aws["wafv2"], {"SWARM": "s", "MODE": "block"}
    ssm.values = {"/automaton/s/mode": "block", "/automaton/s/max-mode": "block"}
    first = aws["run"](env)
    victim, other = first["new_actions"][0]["ip"], first["new_actions"][1]["ip"]
    assert waf_blocker._cidr(victim) in waf.at("block")

    ssm.values["/automaton/s/allowlist"] = f"{victim}, 10.0.0.0/8 not-an-address"
    freed = aws["run"](env, at=60)
    assert freed["released"] == 1 and waf_blocker._cidr(victim) not in waf.at("block") and victim not in aws["dynamodb"].items
    assert "not addresses" in freed["problems"][0] and freed["spared"] == 1, "still flagged, and spared from now on"

    soon, past = aws["now"] + 3600, aws["now"] - 10
    ssm.values["/automaton/s/overrides"] = json.dumps([
        {"client": other, "action": "allow", "until": soon, "who": "ana", "why": "customer report"},
        {"client": "203.0.113.0/24", "action": "block", "until": "2099-01-01T00:00:00Z"},
        {"client": "198.51.100.7", "action": "block", "until": past}])
    s = aws["run"](env, at=120)
    assert waf_blocker._cidr(other) not in waf.at("block") and "203.0.113.0/24" in waf.at("block") and "198.51.100.7/32" not in waf.at("block")
    assert s["released"] == 1
    ssm.values["/automaton/s/mode"] = "count"
    aws["run"](env, at=180)
    assert "203.0.113.0/24" in waf.at("count") and not waf.at("block"), "a manual block is capped by the ceiling like any other"
    ssm.values["/automaton/s/overrides"] = "{broken"
    assert "overrides could not be read" in aws["run"](env, at=240)["problems"][-1]


def test_automaton_safeties_allowlist_limits_dry_run_and_lock_retries(aws):
    dry = aws["run"]({"DRY_RUN": "true"})
    wanted = [a["ip"] for a in dry["new_actions"]]
    assert dry["dry_run"] is True and len(wanted) >= 2 and aws["dynamodb"].items == {} and aws["wafv2"].updates == 0

    spared = aws["run"]({"DRY_RUN": "true", "ALLOWLIST": f"{wanted[0]}, 10.0.0.0/8"})
    assert wanted[0] not in {a["ip"] for a in spared["new_actions"]} and spared["spared"] == 1
    assert aws["run"]({"DRY_RUN": "true", "MIN_FLAGGED_WINDOWS": "99"})["candidates"] == 0

    capped = aws["run"]({"MAX_NEW_BLOCKS_PER_RUN": "1"})
    assert [a["ip"] for a in capped["new_actions"]] == wanted[:1] and capped["held_back"] == len(wanted) - 1 and capped["acting_on"]["block"] == 1
    full = aws["run"]({"MAX_BLOCKED": "1"})
    assert full["new_actions"] == [] and full["acting_on"]["block"] == 1

    aws["wafv2"].conflicts = 2  # someone else changed the set twice between our read and our write
    assert len(aws["run"]()["new_actions"]) == len(wanted) - 1 and len(aws["wafv2"].at("block")) == len(wanted)
    with pytest.raises(RuntimeError, match="IP_SETS has no block v4 set"):
        aws["run"]({"IP_SETS": json.dumps({"count": {"v4": ["a", "count-v4"]}})}, at=60)


def test_automaton_never_acts_on_private_or_malformed_addresses():
    cfg = waf_blocker.settings({"ALLOWLIST": "198.51.100.0/24"})
    rows = [{"ip": ip} for ip in ("10.1.2.3", "not-an-ip", "198.51.100.9", "8.8.8.8", "8.8.8.8", "2a00:1450::5", "2a00:1450::5", "9.9.9.9")]
    results = [{"flagged": True, "score": 0.9, "reason": "r"}] * 7 + [{"flagged": False, "score": 0.1}]
    wanted, spared = waf_blocker.decide(rows * 2, results * 2, cfg)
    assert {c["ip"] for c in wanted} == {"8.8.8.8", "2a00:1450::5"} and len(spared) == 3


@pytest.fixture(scope="module")
def automaton_package(bot_job):
    task, export_id = exports.start(bot_job, "waf_blocker", {"function_name": "Shop Blocker", "block_minutes": 30, "swarm": "Prod ALB shop", "challenge": True})
    wait_task(task)
    assert task.status == "done", task.error
    return config.exports_dir() / export_id / "package"


def test_every_run_reports_a_heartbeat_and_each_decision_as_an_event(aws, automaton_package):
    events, env = aws["events"], {"EVENT_BUS": "default", "SWARM": "prod-alb-shop"}
    aws["ssm"].values = {"/automaton/prod-alb-shop/mode": "block", "/automaton/prod-alb-shop/max-mode": "block"}
    s = aws["run"](env, folder=str(automaton_package / "src"))
    assert s["events_failed"] == 0 and {src for _, _, src, _ in events.sent} == {"automaton.swarm"} and {bus for *_, bus in events.sent} == {"default"}
    beat = events.of("Heartbeat")[0]
    assert beat["protocol"] == 1 and beat["swarm"] == "prod-alb-shop" and beat["automaton"] == "scraper" and beat["ceiling"] == "block"
    assert beat["requests"] == s["requests"] and beat["new_actions"] == len(s["new_actions"]) and beat["acting_on"]["block"] == len(s["new_actions"])
    assert beat["inputs"]["feature_shift"] >= 0 and beat["orders"] == "parameter-store" and beat["limited_by"] == "nothing"
    identity = json.loads((automaton_package / "src" / "identity.json").read_text())
    assert beat["model"]["sha256"] == identity["sha256"] and len(identity["sha256"]) == 64 and beat["model"]["job_id"] == identity["job_id"]
    added = events.of("ActionAdded")
    assert {a["client"] for a in added} == {a["ip"] for a in s["new_actions"]} and all(a["level"] == "block" and a["reason"] and a["until"] > aws["now"] for a in added)
    assert events.of("ModeApplied") == [{**{k: beat[k] for k in ("protocol", "swarm", "automaton", "time", "model")}, "from": None, "to": "block", "orders": "parameter-store"}]

    aws["ssm"].values["/automaton/prod-alb-shop/mode"] = "count"
    aws["run"](env, at=60, folder=str(automaton_package / "src"))
    assert events.of("ModeApplied")[-1]["from"] == "block" and events.of("ModeApplied")[-1]["to"] == "count"
    gone = aws["run"](env, at=7200, folder=str(automaton_package / "src"))
    assert len(events.of("ActionExpired")) == gone["expired"] == len(added)

    # a bus that is down costs the events, never the action
    events.down = True
    aws["dynamodb"].items.clear()
    aws["ssm"].values["/automaton/prod-alb-shop/mode"] = "block"
    again = aws["run"](env, folder=str(automaton_package / "src"))
    assert again["events_failed"] >= 2 and len(aws["wafv2"].at("block")) == len(again["new_actions"]) > 0


def test_automaton_export_runs_locally_and_ships_what_the_function_needs(automaton_package):
    pkg = automaton_package
    files = {p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file()}
    assert {"README.md", "template.yaml", "main.tf", "build.sh", "test_local.py", "sample_logs.jsonl.gz", "src/waf_blocker.py", "src/featurizer.py",
            "src/scoring.py", "src/model.onnx", "src/features.json", "src/inference.json", "src/featurizer.json", "src/identity.json",
            "src/requirements.txt"} == files
    for name in ("waf_blocker", "featurizer", "scoring"):  # the deployed code is the code that built the training data
        assert (pkg / "src" / f"{name}.py").read_text() == runtime.source(name)
    import yaml

    class Cfn(yaml.SafeLoader):
        pass
    Cfn.add_multi_constructor("!", lambda loader, suffix, node: {suffix: getattr(loader, f"construct_{node.id}")(node)})
    sam = yaml.load((pkg / "template.yaml").read_text(), Loader=Cfn)
    params = sam["Parameters"]
    assert params["Mode"]["Default"] == "count" and params["BlockMinutes"]["Default"] == 30 and params["Swarm"]["Default"] == "prod-alb-shop"
    assert params["Challenge"]["Default"] == "true"
    fn = sam["Resources"]["Blocker"]["Properties"]
    assert fn["FunctionName"] == "shop-blocker" and fn["Handler"] == "waf_blocker.handler" and fn["ReservedConcurrentExecutions"] == 1
    assert set(sam["Resources"]) == {"CountV4", "CountV6", "ChallengeV4", "ChallengeV6", "BlockV4", "BlockV6", "RuleGroup", "State", "OwnMode", "Blocker"}
    rules = sam["Resources"]["RuleGroup"]["Properties"]["Rules"]
    assert [(r["Name"], r["Priority"]) for r in rules] == [("block", 0), ("challenge", 1), ("count", 2)] and rules[0]["Action"] == {"Block": {}}
    tf = (pkg / "main.tf").read_text()
    assert 'default     = "prod-alb-shop"' in tf and 'resource "aws_ssm_parameter" "own_mode"' in tf and "ignore_changes = [value]" in tf
    assert "kms:Decrypt" in tf and "ssm:GetParameters" in tf and "events:PutEvents" in tf and 'default     = true' in tf
    text = tf + (pkg / "README.md").read_text() + (pkg / "template.yaml").read_text() + (pkg / "test_local.py").read_text()
    assert "__" not in text.replace("__init__", "").replace("__file__", ""), "a template placeholder was left unfilled"
    out = subprocess.run([sys.executable, "test_local.py"], cwd=pkg, capture_output=True, text=True, check=True)
    summary = json.loads(out.stdout)["waf_blocker"]
    assert summary["dry_run"] is True and summary["ceiling"] == "block" and summary["candidates"] >= 1 and "would be acted on" in out.stderr
    assert all(a["level"] == "block" for a in summary["new_actions"])


def test_blocker_export_needs_a_model_trained_on_logs(classification_dataset):
    j = wait_job(runner.create("logistic_regression", classification_dataset, None, None, {})["id"])
    opt = next(o for o in exports.options_for(j["id"]) if o["id"] == "waf_blocker")
    assert not opt["available"] and "request logs" in opt["reason"]
    with pytest.raises(ValueError, match="not trained on a dataset built from request logs"):
        predict.score_logs(j["id"], [])


def test_the_waf_recipe_describes_a_valid_pipeline():
    r = recipes.get("waf-bot-blocker")
    spec = traffic.validate_spec(r["dataset"]["spec"])
    assert spec["featurizer"]["source"] == "waf" and r["export"]["exporter"] == "waf_blocker"
    assert 0 < r["train"]["block_max_false_positive_rate"] < r["train"]["max_false_positive_rate"]
