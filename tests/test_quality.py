"""Feature handling, drift metrics, the deployable Lambda package, comparisons and sweeps, limits and safe state changes."""
import gzip
import io
import json
import subprocess
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from automatoner import __main__ as cli
from automatoner import compare, config, predict
from automatoner.app import create_app
from automatoner.datasets import service as ds
from automatoner.datasets.importers import files as ifiles
from automatoner.export import service as exports
from automatoner.export.plugins import tabular_exporters
from automatoner.runtime.scoring import Scorer
from automatoner.store import db
from automatoner.training import runner
from automatoner.training.features import OTHER, FeatureSpec, heavy_tailed
from conftest import wait_job, wait_task

ROOT = Path(__file__).resolve().parent.parent


def train(model, dataset, cfg=None):
    j = wait_job(runner.create(model, dataset, None, None, cfg or {})["id"])
    assert j["status"] == "done", j["error"]
    return j["id"]


# --- feature handling --------------------------------------------------------------------------------

def shop_frame(n=1200, seed=0):
    """Rows with a heavy-tailed count, a share in 0..1, a category with 80 values and an identifier."""
    rng = np.random.default_rng(seed)
    bot = rng.random(n) < 0.15
    countries = [f"C{i:02d}" for i in range(80)]
    weights = np.r_[np.full(10, 0.07), np.full(70, 0.3 / 70)]
    return pd.DataFrame({
        "requests": np.where(bot, rng.lognormal(6.5, 0.8, n), rng.lognormal(2.5, 0.6, n)).round(),
        "share_static": np.where(bot, rng.uniform(0, 0.1, n), rng.uniform(0.4, 0.9, n)).round(3),
        "country": rng.choice(countries, n, p=weights / weights.sum()),
        "request_id": [f"r{i}" for i in range(n)],
        "label": np.where(bot, "bot", "legit"),
    })


@pytest.fixture(scope="module")
def shop_dataset():
    meta = ds.import_upload("shop", "tabular_classification", [("d.csv", shop_frame().to_csv(index=False).encode())])
    assert meta["status"] == "ready", meta["report"]
    return meta["id"]


@pytest.fixture(scope="module")
def shop_job(shop_dataset):
    return train("logistic_regression", shop_dataset)


def test_heavy_tails_are_found_from_the_data():
    rng = np.random.default_rng(1)
    assert heavy_tailed(pd.Series(np.r_[rng.lognormal(2.5, 0.6, 900), rng.lognormal(7, 0.5, 100)]))   # request counts with a few floods
    assert not heavy_tailed(pd.Series(rng.uniform(0, 1, 1000)))            # a share
    assert not heavy_tailed(pd.Series(rng.normal(200, 30, 1000)))          # latency around a mean
    assert not heavy_tailed(pd.Series(rng.lognormal(3, 1.5, 1000) - 50))   # negative values: not a count
    assert not heavy_tailed(pd.Series([1.0, 1000.0, 5.0]))                 # too few rows to judge


def test_wide_categories_keep_the_common_values_and_identifiers_are_left_out(shop_dataset):
    meta = ds.get(shop_dataset)
    assert meta["categorical_columns"] == ["country"] and meta["numeric_columns"] == ["requests", "share_static"]
    notes = " ".join(meta["report"]["warnings"])
    assert "many distinct values ['country']" in notes and "look like identifiers" in notes and "request_id" in notes
    spec = FeatureSpec.fit(shop_frame(), ["requests", "share_static"], ["country"])
    assert spec.log == ["requests"] and spec.other == ["country"]
    assert len(spec.categorical["country"]) == 31 and spec.categorical["country"][-1] == OTHER and "C00" in spec.categorical["country"]
    X = spec.transform(pd.DataFrame({"requests": [12.0, None], "share_static": [0.5, 0.5], "country": ["C00", "Atlantis"]}))
    slot = {name: i for i, name in enumerate(spec.names)}
    assert X[0, slot["country=C00"]] == 1 and X[0, slot[f"country={OTHER}"]] == 0
    assert X[1, slot[f"country={OTHER}"]] == 1 and X[1, 2:].sum() == 1, "a value never seen in training goes to the other slot"
    assert abs(X[1, 0] - (np.log1p(spec.median["requests"]) - spec.mean["requests"]) / spec.std["requests"]) < 1e-6, "missing takes the median, then the log"
    plain = FeatureSpec.fit(shop_frame(), ["requests", "share_static"], ["country"], log_scale=False)
    assert plain.log == [] and abs(plain.mean["requests"] - shop_frame()["requests"].mean()) < 1e-6
    # models saved before these options existed still load
    old = FeatureSpec.from_dict({k: v for k, v in spec.to_dict().items() if k not in ("log", "other")})
    assert old.log == [] and old.other == []


def test_exported_scoring_builds_exactly_the_features_training_did(shop_job):
    """The scorer that ships in exports is separate code from the trainer's. They must agree to the last digit."""
    folder = runner.job_dir(shop_job) / "model"
    features = json.loads((folder / "features.json").read_text())
    assert features["log"] == ["requests"] and features["other"] == ["country"]
    df = shop_frame(300, seed=9)
    df.loc[3, "requests"] = None
    df.loc[5, "country"] = "Atlantis"
    records = json.loads(df.to_json(orient="records"))
    assert np.allclose(Scorer(str(folder)).transform(records), FeatureSpec.from_dict(features).transform(df), atol=1e-6)
    m = runner.manifest(shop_job)
    assert m["metrics"]["test"]["macro_f1"] > 0.95 and "log-scaled" in runner.read_log(shop_job)[0]
    # the joblib bundle has its own copy of the transform as well
    task, export_id = exports.start(shop_job, "joblib", {})
    wait_task(task)
    out = subprocess.run([sys.executable, "predict.py"], cwd=config.exports_dir() / export_id / "package", input=json.dumps({"records": records[:40]}),
                         capture_output=True, text=True, check=True).stdout
    assert [r["label"] for r in json.loads(out)] == [r["label"] for r in predict.score_records(shop_job, records[:40])]


# --- drift -------------------------------------------------------------------------------------------

def test_scoring_reports_how_far_inputs_are_from_the_training_data(shop_job, shop_dataset, tmp_path, capsys):
    scorer = Scorer(str(runner.job_dir(shop_job) / "model"))
    usual = json.loads(pd.read_csv(ds.dataset_dir(shop_dataset) / "test.csv").to_json(orient="records"))
    scorer.score(usual)
    calm = dict(scorer.last)
    assert calm["records"] == len(usual) and calm["missing_values"] == 0 and calm["feature_shift"] < 0.3 and 0 <= calm["score_mean"] <= calm["score_max"] <= 1
    odd = [{"requests": 90000, "share_static": None, "country": "Atlantis"}, {"requests": 70000, "share_static": 0.0}]
    scorer.score(odd)
    assert scorer.last["missing_values"] == 2 and scorer.last["unknown_categories"] == 1 and scorer.last["feature_shift"] > 2 and scorer.last["flagged"] == 2
    line = json.loads(scorer.metrics_line("bots", {"NewBlocks": 3}))
    spec = line["_aws"]["CloudWatchMetrics"][0]
    assert spec["Namespace"] == "Automatoner" and spec["Dimensions"] == [["Model"]] and line["Model"] == "bots"
    assert {m["Name"] for m in spec["Metrics"]} == {"Records", "Flagged", "MissingValues", "UnknownCategories", "FeatureShift", "ScoreMean", "ScoreMax", "NewBlocks"}
    assert line["UnknownCategories"] == 1 and line["NewBlocks"] == 3 and all(m["Name"] in line for m in spec["Metrics"])
    with pytest.raises(ValueError, match="none of the model's columns"):
        scorer.score([{"reqests": 5}])
    # the command line says so when a file does not look like the training data
    pd.DataFrame(odd).to_csv(tmp_path / "odd.csv", index=False)
    assert cli.main(["predict", "--job", shop_job, str(tmp_path / "odd.csv")]) == 0
    assert "inputs differ from the training data" in capsys.readouterr().out


# --- the Lambda package ------------------------------------------------------------------------------

def run_handler(pkg, event, **env):
    import os
    code = "import json,sys,handler\ntry:\n print(json.dumps(handler.handler(json.loads(sys.argv[1]))))\nexcept ValueError as e:\n print('ERROR: ' + str(e))"
    clean = {k: v for k, v in os.environ.items() if k not in ("AWS_LAMBDA_FUNCTION_NAME", "AUTOMATONER_METRICS")}
    return subprocess.run([sys.executable, "-c", code, json.dumps(event)], cwd=pkg, capture_output=True, text=True, check=True, env={**clean, **env}).stdout.strip().splitlines()


def test_lambda_package_deploys_without_extra_steps_and_explains_bad_input(shop_job):
    task, export_id = exports.start(shop_job, "lambda_zip", {"function_name": "bots"})
    wait_task(task)
    assert task.status == "done", task.error
    pkg = config.exports_dir() / export_id / "package"
    assert {"layer", "build_layer.sh", "bots.zip", "template.yaml", "main.tf"} <= {p.name for p in pkg.iterdir()} and not (pkg / "layer.zip").exists()
    pinned = (pkg / "layer" / "requirements.txt").read_text().split()
    assert len(pinned) == 2 and all("==" in line for line in pinned), "the layer uses the versions the model was checked with"

    class Cfn(yaml.SafeLoader):
        pass
    Cfn.add_multi_constructor("!", lambda loader, suffix, node: {suffix: getattr(loader, f"construct_{node.id}")(node)})
    sam = yaml.load((pkg / "template.yaml").read_text(), Loader=Cfn)["Resources"]
    assert sam["Dependencies"]["Type"] == "AWS::Serverless::LayerVersion" and sam["Dependencies"]["Metadata"]["BuildArchitecture"] == "arm64"
    fn = sam["Bots"]["Properties"]
    assert fn["CodeUri"] == "bots.zip" and fn["Layers"] == [{"Ref": "Dependencies"}]
    tf = (pkg / "main.tf").read_text()
    assert 'resource "aws_iam_role" "bots"' in tf and 'resource "aws_lambda_layer_version" "bots_deps"' in tf and "var.lambda_role_arn" not in tf
    assert "manylinux_2_28_aarch64" in (pkg / "build_layer.sh").read_text(), "current onnxruntime publishes no manylinux2014 wheel for arm64"
    assert "sh build_layer.sh" in (pkg / "README.md").read_text()

    good = {"requests": 12, "share_static": 0.7, "country": "C00"}
    assert json.loads(run_handler(pkg, {"record": good})[0])["results"][0]["label"] == "legit"
    assert run_handler(pkg, {"records": [good, {**good, "requests": "many"}]}) == ["ERROR: record 1: requests must be a number, got 'many'"]
    assert run_handler(pkg, {"Records": [{"body": json.dumps(good)}, {"body": "{oops"}]}) == ["ERROR: SQS message 1 is not valid JSON"]
    assert "send {" in run_handler(pkg, {"rows": []})[0]
    # inside Lambda each call also logs one metrics line; outside, or when switched off, it does not
    lines = run_handler(pkg, {"record": good}, AWS_LAMBDA_FUNCTION_NAME="bots")
    assert len(lines) == 2 and json.loads(lines[0])["Model"] == "bots" and json.loads(lines[0])["Records"] == 1 and "results" in json.loads(lines[1])
    assert len(run_handler(pkg, {"record": good}, AWS_LAMBDA_FUNCTION_NAME="bots", AUTOMATONER_METRICS="off")) == 1


def test_dependency_layer_is_packed_under_python_and_failures_say_what_to_do(tmp_path, monkeypatch):
    req = tmp_path / "requirements.txt"
    req.write_text("onnxruntime==1.0\n")
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        target = Path(cmd[cmd.index("--target") + 1])
        (target / "numpy" / "__pycache__").mkdir(parents=True)
        (target / "numpy" / "__init__.py").write_text("x = 1")
        (target / "numpy" / "__pycache__" / "junk.pyc").write_text("")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    tabular_exporters.build_layer(req, tmp_path / "layer.zip", log=lambda _line: None)
    assert zipfile.ZipFile(tmp_path / "layer.zip").namelist() == ["python/numpy/__init__.py"]
    assert "3.12" in calls[0] and any("manylinux_2_28" in part for part in calls[0])
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "error: no matching distribution"))
    with pytest.raises(exports.ExportError, match="no matching distribution.*build_layer.sh"):
        tabular_exporters.build_layer(req, tmp_path / "layer2.zip", log=lambda _line: None)


# --- compare and sweep -------------------------------------------------------------------------------

def test_sweep_plans_each_combination_once_and_ranks_the_runs(shop_dataset, capsys):
    jobs = compare.plan(shop_dataset, ["lightgbm", "logistic_regression"], {"num_leaves": [7, 31], "C": [0.1, 1.0]}, {"n_estimators": 30, "max_iter": 200})
    assert [(j["model"], j["config"]) for j in jobs] == [
        ("lightgbm", {"n_estimators": 30, "num_leaves": 7}), ("lightgbm", {"n_estimators": 30, "num_leaves": 31}),
        ("logistic_regression", {"max_iter": 200, "C": 0.1}), ("logistic_regression", {"max_iter": 200, "C": 1.0})]
    assert {j["model"] for j in compare.plan(shop_dataset)} >= {"lightgbm", "logistic_regression", "random_forest"}
    with pytest.raises(ValueError, match="cannot train"):
        compare.plan(shop_dataset, ["isolation_forest"])
    with pytest.raises(ValueError, match="non-empty list"):
        compare.plan(shop_dataset, None, {"C": 1})
    with pytest.raises(ValueError, match="the limit is"):
        compare.plan(shop_dataset, ["lightgbm"], {"num_leaves": list(range(4, 20)), "n_estimators": [10, 20]})

    task = compare.start_sweep(shop_dataset, ["lightgbm", "logistic_regression"], {"num_leaves": [7, 31]}, {"n_estimators": 30})
    wait_task(task, timeout=240)
    assert task.status == "done", task.error
    ids, c = task.result["job_ids"], task.result["comparison"]
    assert len(ids) == 3 and task.result["skipped"] == [] and all(db.get("jobs", i)["sweep"] == task.id for i in ids)
    assert c["primary"] == "macro_f1" and c["settings"] == ["num_leaves"] and c["notes"] == []
    scores = [j["metrics"]["macro_f1"] for j in c["jobs"]]
    assert scores == sorted(scores, reverse=True) and c["best"]["macro_f1"] == c["jobs"][0]["id"]
    assert sorted(j["settings"].get("num_leaves", 0) for j in c["jobs"]) == [0, 7, 31], "a setting is only shown for the models that have it"
    assert all(j["size_bytes"] > 0 and j["seconds"] is not None for j in c["jobs"])
    assert c["best"]["false_positive_rate"] == min(c["jobs"], key=lambda j: j["metrics"]["false_positive_rate"])["id"]

    assert cli.main(["compare", *ids]) == 0
    text = capsys.readouterr().out
    assert "ranked by macro_f1" in text and all(i in text for i in ids) and "NUM_LEAVES" not in text and "num_leaves=7" in text
    client = TestClient(create_app(), base_url="http://127.0.0.1:8765")
    assert [j["id"] for j in client.get(f"/api/compare?jobs={','.join(ids)}").json()["jobs"]] == [j["id"] for j in c["jobs"]]
    assert client.get("/api/compare?jobs=job-nope").status_code == 400
    assert {m["id"] for m in client.get("/api/sweeps/models?category=tabular_classification").json()} >= {"lightgbm", "random_forest"}
    assert client.post("/api/sweeps", json={"dataset_id": "ds-nope"}).status_code == 400


def test_comparing_runs_on_different_data_says_so(shop_job, classification_dataset):
    other = train("logistic_regression", classification_dataset)
    c = compare.compare([shop_job, other, shop_job])
    assert len(c["jobs"]) == 2 and "different datasets" in c["notes"][0]
    with pytest.raises(ValueError, match="unknown job"):
        compare.compare(["job-nope"])


# --- limits ------------------------------------------------------------------------------------------

def test_uploads_and_archives_are_bounded(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOMATONER_MAX_UPLOAD_MB", "1")
    client = TestClient(create_app(), base_url="http://127.0.0.1:8765")
    before = len(ds.list_datasets())
    big = b"a,b\n" + b"1,2\n" * 400_000
    r = client.post("/api/datasets/upload", data={"name": "big", "category": "tabular_anomaly"}, files={"files": ("big.csv", big)})
    assert r.status_code == 413 and "larger than 1 MB" in r.json()["detail"] and len(ds.list_datasets()) == before

    monkeypatch.setenv("AUTOMATONER_MAX_UNPACKED_MB", "1")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("bomb.csv", b"0" * 5_000_000)   # a few kilobytes on the wire
    assert len(buf.getvalue()) < 20_000
    with pytest.raises(ValueError, match="unpacks to more than 1 MB"):
        ifiles.safe_extract_zip(buf.getvalue(), tmp_path)
    with pytest.raises(ValueError, match="unpacks to more than 1 MB"):
        ds.import_upload("bomb", "tabular_anomaly", [("bomb.zip", buf.getvalue())])
    assert len(ds.list_datasets()) == before, "a refused upload leaves nothing behind"
    with pytest.raises(ValueError, match="gzip file unpacks to more than 1 MB"):
        ds.import_upload("bomb", "tabular_anomaly", [("l.gz", gzip.compress(b"0" * 5_000_000))], {"featurizer": {"source": "waf"}})
    # within the limit everything still reads, including several gzip members back to back
    assert ifiles.gunzip(gzip.compress(b"one\n") + gzip.compress(b"two\n")) == b"one\ntwo\n" and ifiles.gunzip(b"plain") == b"plain"
    assert [p.name for p in ifiles.safe_extract_zip(_zip({"a.csv": b"x"}), tmp_path, max_bytes=10)] == ["a.csv"]


def _zip(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_only_so_many_jobs_train_at_once(monkeypatch, anomaly_dataset):
    monkeypatch.setenv("AUTOMATONER_MAX_RUNNING_JOBS", "1")
    slow = runner.create("one_class_svm", anomaly_dataset, None, None, {"max_train_rows": 50000, "nu": 0.2})
    try:
        assert runner.running_count() == 1
        with pytest.raises(runner.JobError, match="1 training job is already running, which is the limit"):
            runner.create("isolation_forest", anomaly_dataset, None, None, {})
        with pytest.raises(RuntimeError, match="cancelled"):
            runner.wait_for_slot(lambda: True)
    finally:
        runner.cancel(slow["id"])
    assert wait_job(slow["id"])["status"] == "cancelled" and runner.running_count() == 0
    runner.wait_for_slot(timeout=5)
    monkeypatch.setenv("AUTOMATONER_MAX_RUNNING_JOBS", "0")   # no limit
    assert config.max_running_jobs() == 0
    monkeypatch.delenv("AUTOMATONER_MAX_RUNNING_JOBS")
    client = TestClient(create_app(), base_url="http://127.0.0.1:8765")
    assert client.put("/api/settings", json={"max_running_jobs": 3}).json()["max_running_jobs"] == 3 and config.max_running_jobs() == 3
    assert client.put("/api/settings", json={"max_running_jobs": -1}).status_code == 400
    assert client.put("/api/settings", json={"max_running_jobs": 2}).json()["max_running_jobs_locked"] is False


# --- state -------------------------------------------------------------------------------------------

def test_updates_from_many_threads_do_not_lose_each_other():
    db.put("exports", "exp-race", {"id": "exp-race", "status": "running"})

    def writer(n):
        for i in range(40):
            db.update("exports", "exp-race", **{f"w{n}": i})

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    doc = db.get("exports", "exp-race")
    assert {k: v for k, v in doc.items() if k.startswith("w")} == {f"w{n}": 39 for n in range(8)}
    kept = db.update("exports", "exp-race", only_if=lambda d: d["status"] == "queued", status="done")
    assert kept["status"] == "running" and db.get("exports", "exp-race")["status"] == "running"
    assert db.update("exports", "exp-missing", status="done") is None
    db.delete("exports", "exp-race")


def test_a_cancel_is_not_overwritten_by_the_worker_exiting(anomaly_dataset):
    job = runner.create("one_class_svm", anomaly_dataset, None, None, {"max_train_rows": 50000, "nu": 0.2})
    assert runner.cancel(job["id"]) is True
    # the monitor thread sees the worker die with a non-zero code; that must not turn "cancelled" into "error"
    assert runner._finalize(job["id"], 1)["status"] == "cancelled"
    assert wait_job(job["id"])["status"] == "cancelled" and runner.cancel(job["id"]) is False


def test_only_one_cancel_counts_while_the_worker_is_still_exiting():
    """A cancelled job's process can look alive for a moment. A second cancel then must report False and signal nobody."""
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        db.put("jobs", "job-exiting", {"id": "job-exiting", "status": "cancelled", "pid": worker.pid, "created": "2026-01-01"})
        runner._procs["job-exiting"] = worker
        assert runner.cancel("job-exiting") is False and worker.poll() is None

        db.update("jobs", "job-exiting", status="running")
        with ThreadPoolExecutor(4) as pool:
            assert sorted(pool.map(runner.cancel, ["job-exiting"] * 4)) == [False, False, False, True]
        assert db.get("jobs", "job-exiting")["status"] == "cancelled" and worker.wait(timeout=10) is not None
    finally:
        runner._procs.pop("job-exiting", None)
        worker.kill()
        db.delete("jobs", "job-exiting")


def test_work_left_half_done_is_settled_when_the_server_starts():
    db.put("datasets", "ds-stuck", {"id": "ds-stuck", "name": "stuck", "category": "tabular_anomaly", "source": "synthetic", "status": "generating", "created": "2026-01-01"})
    db.put("exports", "exp-stuck", {"id": "exp-stuck", "job_id": "job-x", "exporter": "onnx", "status": "running", "created": "2026-01-01"})
    try:
        create_app()
        assert ds.get("ds-stuck")["status"] == "error" and "interrupted" in ds.get("ds-stuck")["error"]
        assert db.get("exports", "exp-stuck")["status"] == "error"
        assert ds.mark_interrupted() == 0 and exports.mark_interrupted() == 0, "settled once"
    finally:
        db.delete("datasets", "ds-stuck")
        db.delete("exports", "exp-stuck")


# --- project plumbing --------------------------------------------------------------------------------

def test_ci_and_dependabot_configuration_cover_every_ecosystem():
    bot = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text())
    assert {(u["package-ecosystem"], u["directory"]) for u in bot["updates"]} == {("uv", "/"), ("npm", "/web"), ("github-actions", "/")}
    assert all(u.get("groups") for u in bot["updates"])
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert set(ci["jobs"]) == {"lint", "test", "web", "audit"} and ci["permissions"] == {"contents": "read"}
    matrix = ci["jobs"]["test"]["strategy"]["matrix"]
    assert matrix["python"] == ["3.11", "3.12", "3.13"] and {i["os"] for i in matrix["include"]} == {"macos-latest", "windows-latest"}
    assert (ROOT / "web" / ".nvmrc").read_text().strip().isdigit()
    index = (ROOT / "automatoner" / "web" / "dist" / "index.html").read_text()
    for asset in __import__("re").findall(r'(?:src|href)="/(assets/[^"]+)"', index):
        assert (ROOT / "automatoner" / "web" / "dist" / asset).exists(), f"the committed interface refers to a missing file: {asset}"
