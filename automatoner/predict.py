"""Score records, a table or request logs with a trained tabular job, using the same code an export runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from . import audit
from .store import db
from .training import runner

MAX_RECORDS = 1000  # per request from the web interface or an agent; files have no limit


def _scorer(job_id: str):
    job = db.get("jobs", job_id)
    if job is None:
        raise ValueError(f"unknown job {job_id}")
    manifest = runner.manifest(job_id)
    if job["status"] != "done" or manifest is None:
        raise ValueError("scoring needs a finished training job")
    if not {"onnx", "features", "inference"} <= set(manifest.get("artifacts", {})):
        raise ValueError("scoring works for tabular models (anomaly detection and tabular classification)")
    try:
        from .runtime.scoring import Scorer
    except ModuleNotFoundError as e:
        raise ValueError(f"scoring needs the 'tabular' extra (missing {e.name}). Install it from the Doctor page.") from e
    return Scorer(str(runner.job_dir(job_id) / "model")), manifest


def sample_record(job_id: str) -> dict[str, Any]:
    """A record with typical values, as a starting point to edit."""
    scorer, _ = _scorer(job_id)
    typical = scorer.infer.get("typical") or {}
    rec: dict[str, Any] = {c: typical.get(c, round(scorer.features["median"][c], 4)) for c in scorer.numeric}
    rec.update({c: typical.get(c, values[0] if values else "") for c, values in scorer.categorical.items()})
    return rec


def score_records(job_id: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scorer, _ = _scorer(job_id)
    if not isinstance(records, list):
        raise ValueError("records must be a list of objects")
    audit.record("job.predict", job=job_id, records=len(records))
    return scorer.score(records)


def _flag_summary(results: list[dict[str, Any]], scorer: Any = None) -> dict[str, Any]:
    flagged = sum(1 for r in results if r.get("flagged"))
    out = {"rows": len(results), "flagged": flagged, "flagged_share": round(flagged / len(results), 6) if results else 0.0}
    if scorer is not None:  # how well the inputs match what the model was trained on
        out["inputs"] = {k: scorer.last.get(k, 0) for k in ("missing_values", "unknown_categories", "feature_shift")}
    return out


def score_table(job_id: str, path: str | Path):
    """Score every row of a CSV, TSV, Parquet or JSONL file. Returns (the table with result columns added, summary)."""
    from .datasets.importers import files as ifiles
    scorer, _ = _scorer(job_id)
    df = ifiles.read_table(Path(path))
    missing = [c for c in scorer.columns if c not in df.columns]
    if missing:
        raise ValueError(f"the file lacks the model's columns {missing}")
    results = scorer.score(df.to_dict(orient="records"))
    audit.record("job.predict", job=job_id, records=len(results), source="file")
    return _with_results(df, results), _flag_summary(results, scorer)


def _with_results(df, results: list[dict[str, Any]]):
    import pandas as pd
    keep = [k for k in ("label", "probability", "score", "flagged", "reason") if results and k in results[0]]
    out = df.reset_index(drop=True).copy()
    for k in keep:
        out[f"predicted_{k}" if k in ("label",) else k] = pd.Series([r[k] for r in results])
    return out


def score_logs(job_id: str, paths: list[str | Path], min_windows: int = 2):
    """Replay request logs through a model trained on logs: which clients would have been flagged, and why.

    Returns (per-window table, summary). A client counts as `would_block` when it is flagged in at least `min_windows`
    windows, the same rule the WAF blocker export applies by default; `level` is what the automaton would then want
    for it (block when the model is sure, challenge otherwise), before its ceiling is applied.
    """
    import pandas as pd

    from .runtime import featurizer
    scorer, manifest = _scorer(job_id)
    fz = manifest.get("featurizer")
    if not fz:
        raise ValueError("this model was not trained on a dataset built from request logs; score a table of its columns instead")
    stats: dict[str, int] = {}

    def requests():
        for p in paths:
            yield from featurizer.parse(featurizer.iter_lines(Path(p).read_bytes()), fz["source"], stats)

    rows = featurizer.aggregate(requests(), fz)
    results = scorer.score(rows)
    audit.record("job.predict", job=job_id, records=len(results), source="logs", lines=stats.get("lines", 0))
    per_ip: dict[str, dict[str, Any]] = {}
    for row, res in zip(rows, results):
        c = per_ip.setdefault(row["ip"], {"ip": row["ip"], "windows": 0, "flagged_windows": 0, "sure_windows": 0, "max_score": 0.0, "requests": 0, "reason": ""})
        c["windows"] += 1
        c["requests"] += row.get("requests", 0)
        if res.get("flagged"):
            c["flagged_windows"] += 1
            c["sure_windows"] += 1 if res.get("confident", True) else 0
            if res.get("score", 0.0) >= c["max_score"]:
                c["reason"] = res.get("reason", "")
        c["max_score"] = max(c["max_score"], float(res.get("score", 0.0)))
    clients = sorted(per_ip.values(), key=lambda c: (-c["flagged_windows"], -c["max_score"]))
    for c in clients:
        c["would_block"] = c["flagged_windows"] >= min_windows
        # the level the automaton would want: block when the model is sure, challenge (or only count) when it merely flags
        c["level"] = None if not c["would_block"] else "block" if c.pop("sure_windows") >= min_windows else "challenge"
        c.pop("sure_windows", None)
    summary = {**_flag_summary(results, scorer), "lines": stats.get("lines", 0), "skipped_lines": stats.get("skipped", 0), "clients": len(clients),
               "clients_flagged": sum(1 for c in clients if c["flagged_windows"]), "would_block": sum(1 for c in clients if c["would_block"]),
               "min_windows": min_windows, "window_seconds": fz["window_seconds"],
               "top": [c for c in clients if c["flagged_windows"]][:50]}
    return _with_results(pd.DataFrame(rows), results) if rows else pd.DataFrame(), summary
