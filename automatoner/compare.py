"""Compare training jobs side by side, and sweeps: train several models or settings on one dataset and rank them."""
from __future__ import annotations

import itertools
import time
from datetime import datetime
from typing import Any

from . import audit, tasks
from .catalogue import service as catalogue
from .datasets import service as datasets
from .store import db
from .training import plugins, runner

MAX_SWEEP_JOBS = 24
LOWER_IS_BETTER = {"false_positive_rate", "valid_loss", "train_loss", "loss", "wer", "cer"}
# the metric a category is ranked by, first one present wins
PRIMARY = {"tabular_classification": ["macro_f1", "accuracy"], "tabular_anomaly": ["average_precision", "auroc"],
           "text_classification": ["macro_f1", "accuracy"], "tool_calling": ["exact_match"], "text_to_json": ["exact_keys", "valid_json"]}
NEUTRAL = {"flagged_share"}  # reported, but neither higher nor lower is better
_NOT_METRICS = {"n", "k"}


def _seconds(doc: dict[str, Any]) -> float | None:
    try:
        return round((datetime.fromisoformat(doc["finished"]) - datetime.fromisoformat(doc["started"])).total_seconds(), 1)
    except (KeyError, TypeError, ValueError):
        return None


def compare(job_ids: list[str]) -> dict[str, Any]:
    """Test metrics, size, duration and the settings that differ, for a list of jobs. Jobs are ranked by the category's
    main metric; ones that did not finish come last."""
    if not job_ids:
        raise ValueError("give at least one job id")
    rows = []
    for job_id in dict.fromkeys(job_ids):
        doc = runner.refresh(job_id)
        if doc is None:
            raise ValueError(f"unknown job {job_id}")
        manifest = runner.manifest(job_id) or {}
        by_split = manifest.get("metrics") or {}
        split = "test" if by_split.get("test") else "valid" if by_split.get("valid") else None
        nums = {k: v for k, v in (by_split.get(split) or {}).items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in _NOT_METRICS}
        rows.append({"id": job_id, "status": doc["status"], "model": doc["model_id"], "model_name": doc.get("model_name"), "trainer": doc["trainer"],
                     "category": doc["category"], "dataset": doc["dataset_id"], "dataset_name": doc.get("dataset_name"), "split": split,
                     "metrics": nums, "size_bytes": manifest.get("size_bytes"), "seconds": _seconds(doc), "error": doc.get("error"),
                     "config": doc.get("config") or {}})
    names = list(dict.fromkeys(k for r in rows for k in r["metrics"]))
    category = rows[0]["category"]
    primary = next((m for m in PRIMARY.get(category, []) if m in names), names[0] if names else None)
    sign = -1.0 if primary in LOWER_IS_BETTER else 1.0
    rows.sort(key=lambda r: (primary not in r["metrics"], -sign * r["metrics"].get(primary, 0.0)))
    best = {}
    for m in names:
        if m in NEUTRAL:
            continue
        have = [r for r in rows if m in r["metrics"]]
        pick = min if m in LOWER_IS_BETTER else max
        best[m] = pick(have, key=lambda r: r["metrics"][m])["id"]
    # a setting is worth a column when the jobs that have it disagree on it; one that only some trainers have is not a difference
    keys = sorted({k for r in rows for k in r["config"]} - {"algorithm"})
    differing = [k for k in keys if len({repr(r["config"][k]) for r in rows if k in r["config"]}) > 1]
    for r in rows:
        r["settings"] = {k: r["config"][k] for k in differing if k in r["config"]}
        del r["config"]
    notes = []
    if len({r["dataset"] for r in rows}) > 1:
        notes.append("these jobs were trained on different datasets, so their scores are not measured on the same rows")
    if len({r["category"] for r in rows}) > 1:
        notes.append("these jobs are of different categories; their metrics mean different things")
    return {"jobs": rows, "metrics": names, "primary": primary, "best": best, "lower_is_better": sorted(LOWER_IS_BETTER & set(names)),
            "settings": differing, "notes": notes}


# --- sweeps ----------------------------------------------------------------------------------------

def trainable_models(category: str) -> list[dict[str, Any]]:
    """Models that can be trained for a category right now: downloaded (or built in) and with their trainer installed."""
    out = []
    for m in catalogue.list_models(category):
        options = m["trainer_options"].get(category) or []
        if not options or not catalogue.is_ready(m["id"]):
            continue
        trainer = next((t for t in options if plugins.available(t)["ready"]), None)
        if trainer:
            out.append({"id": m["id"], "name": m["name"], "trainer": trainer})
    return out


def plan(dataset_id: str, models: list[str] | None = None, grid: dict[str, list[Any]] | None = None,
         config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """The jobs a sweep would run: every model crossed with every combination of the grid's values.

    A grid key is applied only to models whose trainer has that setting, and identical combinations are run once, so
    {"num_leaves": [15, 31]} over LightGBM and logistic regression gives three jobs, not four.
    """
    ds = datasets.get(dataset_id)
    if ds is None:
        raise ValueError(f"unknown dataset {dataset_id}")
    if ds.get("status") != "ready":
        raise ValueError(f"dataset is {ds.get('status')}")
    category = ds["category"]
    ready = {m["id"]: m for m in trainable_models(category)}
    if models:
        unknown = [m for m in models if m not in ready]
        if unknown:
            raise ValueError(f"cannot train {unknown} for {category} right now; ready models: {sorted(ready)}")
    chosen = [ready[m] for m in (models or sorted(ready))]
    if not chosen:
        raise ValueError(f"no model can be trained for {category} right now. Check the Doctor page.")
    grid = grid or {}
    for k, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"grid: {k} must be a non-empty list of values to try")
    out, seen = [], set()
    for m in chosen:
        entry = catalogue.get_entry(m["id"])
        own = {f["key"] for f in plugins.load(m["trainer"]).schema(category, entry)}
        keys = [k for k in grid if k in own]
        for combo in itertools.product(*(grid[k] for k in keys)):
            cfg = {**{k: v for k, v in (config or {}).items() if k in own}, **dict(zip(keys, combo))}
            mark = (m["id"], repr(sorted(cfg.items())))
            if mark not in seen:
                seen.add(mark)
                out.append({"model": m["id"], "model_name": m["name"], "trainer": m["trainer"], "config": cfg})
    if len(out) > MAX_SWEEP_JOBS:
        raise ValueError(f"this sweep is {len(out)} jobs; the limit is {MAX_SWEEP_JOBS}. Try fewer models or values.")
    return out


def start_sweep(dataset_id: str, models: list[str] | None = None, grid: dict[str, list[Any]] | None = None,
                config: dict[str, Any] | None = None) -> tasks.Task:
    """Train the planned jobs one after another and compare them. The task's result has job_ids and the comparison."""
    jobs = plan(dataset_id, models, grid, config)
    audit.record("sweep.start", dataset=dataset_id, jobs=len(jobs), models=sorted({j["model"] for j in jobs}))

    def run(task: tasks.Task) -> dict[str, Any]:
        ids: list[str] = []
        skipped: list[dict[str, Any]] = []
        for n, j in enumerate(jobs):
            label = f"{j['model_name']} {j['config'] or ''}".strip()
            task.set(n / len(jobs), f"{n + 1} of {len(jobs)}: {label}")
            runner.wait_for_slot(lambda: task.cancelled)
            try:
                job = runner.create(j["model"], dataset_id, j["trainer"], None, j["config"])
            except runner.JobError as e:
                task.say(f"skipped {label}: {e}")
                skipped.append({**j, "reason": str(e)})
                continue
            db.update("jobs", job["id"], sweep=task.id)
            ids.append(job["id"])
            while (db.get("jobs", job["id"]) or {}).get("status") in ("queued", "running"):
                if task.cancelled:
                    runner.cancel(job["id"])
                    return {"job_ids": ids, "skipped": skipped, "comparison": compare(ids)}
                time.sleep(0.3)
            done = runner.refresh(job["id"]) or {}
            task.say(f"{label}: {done.get('status')}" + (f" ({done.get('error')})" if done.get("error") else ""))
        if not ids:
            raise RuntimeError("no job could be started: " + "; ".join(s["reason"] for s in skipped))
        return {"job_ids": ids, "skipped": skipped, "comparison": compare(ids)}

    return tasks.start("sweep", f"Compare {len(jobs)} runs", run)
