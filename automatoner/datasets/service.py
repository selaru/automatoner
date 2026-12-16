"""Dataset lifecycle: import, synthesize, validate, split, preview, delete."""
from __future__ import annotations

import io
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .. import audit, config, tasks, util
from ..store import db
from . import schemas, validators
from .importers import files as ifiles
from .importers import hf as ihf
from .providers import get_provider
from .synth import llm as synth_llm
from .synth import tabular as synth_tabular
from .synth import traffic as synth_traffic
from ..runtime import featurizer
from ..training.features import MAX_CATEGORIES


SPLITS = ("random", "time", "group")


def _time_order(col: pd.Series) -> list[float] | None:
    """Sortable numbers for a time column, or None when some rows have no readable time."""
    if pd.api.types.is_numeric_dtype(col):
        return None if col.isna().any() else [float(v) for v in col]
    try:
        when = pd.to_datetime(col, errors="coerce", utc=True)
    except (TypeError, ValueError):
        return None
    return None if when.isna().any() else [w.timestamp() for w in when]


def dataset_dir(ds_id: str) -> Path:
    return util.safe_child(config.datasets_dir(), ds_id)


# --- core: rows or DataFrame -> validated, split dataset ------------------------------------------

def _finish(ds_id: str, *, name: str, category: str, source: str, rows: list[dict[str, Any]] | None = None,
            df: pd.DataFrame | None = None, options: dict[str, Any] | None = None, extra: dict[str, Any] | None = None,
            warnings: list[str] | None = None) -> dict[str, Any]:
    options = options or {}
    d = dataset_dir(ds_id)
    d.mkdir(parents=True, exist_ok=True)
    valid_frac = float(options.get("valid", 0.1))
    test_frac = float(options.get("test", 0.1))
    seed = int(options.get("seed", 42))
    meta: dict[str, Any] = {"id": ds_id, "name": name, "category": category, "source": source, "status": "ready",
                            "created": util.now_iso(), "options": options, **(extra or {})}

    if category in schemas.TABULAR:
        assert df is not None
        rep = schemas.Report()
        rep.warnings.extend(warnings or [])
        label = options.get("label_column")
        if not label:
            label = next((c for c in df.columns if str(c).lower() in schemas.LABEL_NAMES), None)
        if category == "tabular_classification" and (not label or label not in df.columns):
            rep.errors.append("a label column is required; set label_column")
        if label and label not in df.columns:
            rep.errors.append(f"label column {label!r} not found")
            label = None
        before = len(df)
        df = df.dropna(axis=0, how="all").reset_index(drop=True)
        split_by = str(options.get("split_by") or "random")
        time_col, group_col = options.get("time_column"), options.get("group_column")
        if split_by not in SPLITS:
            rep.errors.append(f"split_by must be one of {list(SPLITS)}")
        for what, col in (("time", time_col), ("group", group_col)):
            if col and col not in df.columns:
                rep.errors.append(f"{what} column {col!r} not found")
            elif split_by == what and not col:
                rep.errors.append(f"splitting by {what} needs {what}_column")
        # columns that identify a row (when it happened, who it belongs to) are kept in the files but are not features
        ignored_ids = [c for c in dict.fromkeys([*(options.get("ignore_columns") or []), time_col, group_col]) if c and c in df.columns and c != label]
        features = [c for c in df.columns if c != label and c not in ignored_ids]
        numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
        distinct = {c: int(df[c].nunique()) for c in features if c not in numeric}
        # a text column is a category when its values repeat; one that is different on nearly every row is an identifier
        categorical = [c for c in distinct if distinct[c] <= 50 or distinct[c] <= len(df) / 2]
        wide = [c for c in categorical if distinct[c] > MAX_CATEGORIES]
        if wide:
            rep.warnings.append(f"columns with many distinct values {wide}: training keeps the {MAX_CATEGORIES} most common of each and counts the rest as 'other'")
        ignored = [c for c in distinct if c not in categorical]
        if ignored:
            rep.warnings.append(f"ignored text columns that look like identifiers (different on most rows): {ignored}")
        if not numeric and not categorical:
            rep.errors.append("no usable feature columns")
        if len(df) < 50:
            rep.errors.append(f"only {len(df)} rows; need at least 50")
        if before != len(df):
            rep.dropped = before - len(df)
        if numeric:
            nan_rows = int(df[numeric].isna().any(axis=1).sum())
            if nan_rows:
                rep.warnings.append(f"{nan_rows} rows have missing numeric values; they are filled with the median at training time")
        order = None
        if split_by == "time" and not rep.errors:
            order = _time_order(df[time_col])
            if order is None:
                rep.errors.append(f"time column {time_col!r} must hold numbers or dates in every row")
        if not rep.errors:
            strata = [str(v) for v in df[label]] if label else ["x"] * len(df)
            if split_by == "time":
                tr, va, te = validators.split_by_time(order, valid_frac, test_frac)
            elif split_by == "group":
                tr, va, te = validators.split_by_group([str(v) for v in df[group_col]], strata, valid_frac, test_frac, seed)
            else:
                tr, va, te = validators.split_indices(strata, valid_frac, test_frac, seed)
            if label and split_by != "random":
                for part, idx in (("validation", va), ("test", te)):
                    missing = sorted(set(strata) - {strata[i] for i in idx})
                    if missing:
                        rep.warnings.append(f"the {part} split has no rows labelled {missing}; scores for them cannot be measured")
            for part, idx in (("train", tr), ("valid", va), ("test", te)):
                df.iloc[idx].to_csv(d / f"{part}.csv", index=False)
            df.to_csv(d / "all.csv", index=False)
            meta["splits"] = {"train": len(tr), "valid": len(va), "test": len(te)}
        meta.update({"rows": len(df), "columns": list(df.columns), "label_column": label,
                     "numeric_columns": numeric, "categorical_columns": categorical, "ignored_columns": ignored_ids,
                     "split": {"by": split_by, "time_column": time_col, "group_column": group_col},
                     "format": "csv", "positive_rate": float(pd.Series(df[label]).astype(float).mean()) if label and pd.api.types.is_numeric_dtype(df[label]) else None})
    else:
        assert rows is not None
        require_json = bool(options.get("require_json", category == "text_to_json"))
        cleaned, rep = validators.clean_rows(category, rows, base_dir=d, require_json=require_json)
        if not rep.errors:
            strata = [schemas.stratum(category, r) for r in cleaned]
            tr, va, te = validators.split_indices(strata, valid_frac, test_frac, seed)
            for part, idx in (("train", tr), ("valid", va), ("test", te)):
                validators.write_jsonl(d / f"{part}.jsonl", [cleaned[i] for i in idx])
            validators.write_jsonl(d / "all.jsonl", cleaned)
            meta["splits"] = {"train": len(tr), "valid": len(va), "test": len(te)}
        meta.update({"rows": len(cleaned), "format": "jsonl"})
        if category == "text_classification":
            meta["labels"] = sorted({str(r["label"]) for r in cleaned})

    meta["report"] = rep.public()
    if rep.errors:
        meta["status"] = "invalid"
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    db.put("datasets", ds_id, meta)
    return meta


# --- imports -------------------------------------------------------------------------------------

def import_upload(name: str, category: str, uploads: list[tuple[str, bytes]], options: dict[str, Any] | None = None) -> dict[str, Any]:
    options = options or {}
    if options.get("featurizer"):
        return import_logs(name, category, uploads, options)
    ds_id = util.new_id("ds-")
    audit.record("dataset.import", dataset=ds_id, name=name, category=category, source="upload", files=[n for n, _ in uploads])
    d = dataset_dir(ds_id)
    d.mkdir(parents=True, exist_ok=True)
    try:
        table_file: Path | None = None
        for fname, data in uploads:
            safe = Path(fname).name
            if safe.lower().endswith(".zip"):
                extracted = ifiles.safe_extract_zip(data, d)
                for p in extracted:
                    if p.suffix.lower() in (".jsonl", ".ndjson", ".csv", ".tsv", ".parquet", ".json") and table_file is None:
                        table_file = p
            else:
                (d / safe).write_bytes(data)
                if Path(safe).suffix.lower() in (".jsonl", ".ndjson", ".csv", ".tsv", ".parquet", ".json") and table_file is None:
                    table_file = d / safe
        if table_file is None:
            raise ValueError("no data file found; upload a CSV, TSV, Parquet, JSON or JSONL file (or a zip containing one)")
        if category in schemas.TABULAR:
            df = ifiles.read_table(table_file)
            return _finish(ds_id, name=name, category=category, source="upload", df=df, options=options)
        rows = ifiles.read_records(table_file)
        rows = _map_columns(category, rows, options)
        # speech: audio paths are relative to the table file's folder; make them relative to the dataset dir
        if category == "speech":
            rel = table_file.resolve().parent.relative_to(d.resolve())
            for r in rows:
                if r.get("audio"):
                    r["audio"] = (rel / r["audio"]).as_posix()
        return _finish(ds_id, name=name, category=category, source="upload", rows=rows, options=options)
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise


# --- request logs ----------------------------------------------------------------------------------

def _seconds(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and value != value) or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return float(pd.to_datetime(value, utc=True).timestamp())


def _read_labels(data: bytes) -> dict[str, list[tuple[str, float | None, float | None]]]:
    """Labels for client IPs: a CSV with columns ip and label, and optionally start and end (seconds since 1970 or a date)
    when an IP was only a bot for part of the time."""
    table = pd.read_csv(io.BytesIO(data))
    table.columns = [str(c).strip().lower() for c in table.columns]
    if "ip" not in table.columns or "label" not in table.columns:
        raise ValueError("the labels file needs the columns ip and label (optionally start and end)")
    out: dict[str, list[tuple[str, float | None, float | None]]] = defaultdict(list)
    for r in table.to_dict(orient="records"):
        try:
            out[str(r["ip"]).strip()].append((str(r["label"]).strip(), _seconds(r.get("start")), _seconds(r.get("end"))))
        except (ValueError, TypeError) as e:
            raise ValueError(f"labels file: cannot read the time range for {r['ip']} ({e})") from e
    return out


def import_logs(name: str, category: str, uploads: list[tuple[str, bytes]], options: dict[str, Any]) -> dict[str, Any]:
    """Build a tabular dataset from request logs: one row per client IP and time window.

    options: featurizer (at least {"source": "waf"}), labels_file (name of the uploaded CSV of ip,label),
    default_label (the label of every IP the file does not mention), plus the usual split settings.
    """
    if category not in schemas.TABULAR:
        raise ValueError("request logs can only become a tabular dataset (tabular_classification or tabular_anomaly)")
    fz = featurizer.normalise(options["featurizer"])
    labels_name = options.get("labels_file")
    label_blob: bytes | None = None
    logs: list[bytes] = []
    for fname, data in uploads:
        safe = Path(fname).name
        if safe == labels_name or (not labels_name and safe.lower() == "labels.csv"):
            label_blob = data
        elif safe.lower().endswith(".zip"):
            logs += ifiles.read_zip_members(data)
        else:
            logs.append(data)
    logs = [ifiles.gunzip(data) for data in logs]  # bounded, unlike a plain decompress: a small upload cannot fill the memory
    if labels_name and label_blob is None:
        raise ValueError(f"labels file {labels_name!r} was not uploaded")
    if not logs:
        raise ValueError("no log files found")
    stats: dict[str, int] = {}
    rows = featurizer.aggregate((r for data in logs for r in featurizer.parse(featurizer.iter_lines(data), fz["source"], stats)), fz)
    lines, skipped = stats.get("lines", 0), stats.get("skipped", 0)
    if not rows:
        raise ValueError(f"no rows came out of {lines} log lines ({skipped} could not be read as {fz['source']} logs). "
                         f"A row needs one IP with at least {fz['min_requests']} requests inside {fz['window_seconds']} seconds.")
    df = pd.DataFrame(rows)
    notes = [f"{skipped} of {lines} log lines could not be read and were skipped"] if skipped else []
    extra: dict[str, Any] = {"featurizer": fz, "log_stats": {"lines": lines, "skipped": skipped, "windows": len(rows), "clients": int(df["ip"].nunique())}}
    default = options.get("default_label")
    label_column = None
    if label_blob is not None or (default and category == "tabular_classification"):
        known = _read_labels(label_blob) if label_blob is not None else {}
        found: list[Any] = []
        for ip, start in zip(df["ip"], df["window_start"]):
            hit = next((lab for lab, s0, s1 in known.get(ip, ()) if (s0 is None or start >= s0) and (s1 is None or start < s1)), None)
            found.append(hit if hit is not None else default)
        if category == "tabular_anomaly":
            df["label"] = [int(v is not None and v != default) for v in found]
        else:
            df["label"] = found
            unlabelled = int(df["label"].isna().sum())
            if unlabelled:
                notes.append(f"{unlabelled} rows belong to IPs with no label and were left out; set default_label to keep them")
                df = df[df["label"].notna()].reset_index(drop=True)
            names = sorted(str(v) for v in df["label"].unique())
            positive = options.get("positive_label") or (next(n for n in names if n != default) if default in names and len(names) == 2 else None)
            if positive:
                extra["positive_label"] = positive
        label_column = "label"
    elif category == "tabular_classification":
        raise ValueError("a classifier needs labels: add a CSV with the columns ip and label, and set default_label for every other IP")
    ds_id = util.new_id("ds-")
    audit.record("dataset.import", dataset=ds_id, name=name, category=category, source="logs", log_source=fz["source"], lines=lines)
    opts = {**{k: v for k, v in options.items() if k not in ("featurizer", "labels_file")}, "label_column": label_column,
            "split_by": options.get("split_by") or "group", "group_column": "ip", "time_column": "window_start"}
    try:
        return _finish(ds_id, name=name, category=category, source="logs", df=df, options=opts, extra=extra, warnings=notes)
    except Exception:
        shutil.rmtree(dataset_dir(ds_id), ignore_errors=True)
        raise


def _map_columns(category: str, rows: list[dict[str, Any]], options: dict[str, Any]) -> list[dict[str, Any]]:
    m = options.get("columns") or {}
    if not m:
        return rows
    out = []
    for r in rows:
        nr = dict(r)
        for target, source in m.items():
            if source in r:
                nr[target] = r[source]
        out.append(nr)
    return out


def import_hf(name: str, category: str, repo: str, *, split: str = "train", subset: str | None = None,
              max_rows: int = 50000, options: dict[str, Any] | None = None) -> dict[str, Any]:
    options = options or {}
    df = ihf.fetch(repo, split=split, subset=subset, max_rows=max_rows)
    ds_id = util.new_id("ds-")
    audit.record("dataset.import", dataset=ds_id, name=name, category=category, source="huggingface", repo=repo)
    if category in schemas.TABULAR:
        return _finish(ds_id, name=name, category=category, source="hf", df=df, options=options, extra={"repo": repo})
    rows = json.loads(df.to_json(orient="records", force_ascii=False))
    rows = _map_columns(category, rows, options)
    return _finish(ds_id, name=name, category=category, source="hf", rows=rows, options=options, extra={"repo": repo})


# --- synthetic -----------------------------------------------------------------------------------

def start_synthetic(name: str, category: str, spec: dict[str, Any], *, provider: str | None = None, model: str | None = None,
                    options: dict[str, Any] | None = None) -> tuple[tasks.Task, str]:
    options = options or {}
    ds_id = util.new_id("ds-")
    audit.record("dataset.generate", dataset=ds_id, name=name, category=category, provider=provider, model=model)
    d = dataset_dir(ds_id)
    d.mkdir(parents=True, exist_ok=True)
    db.put("datasets", ds_id, {"id": ds_id, "name": name, "category": category, "source": "synthetic", "status": "generating",
                               "created": util.now_iso(), "rows": 0, "spec": spec, "provider": provider})

    def run(task: tasks.Task) -> dict[str, Any]:
        meta = _run(task)
        return {"dataset_id": ds_id, "status": meta.get("status"), "rows": meta.get("rows")}

    def _run(task: tasks.Task) -> dict[str, Any]:
        try:
            if category in schemas.TABULAR and spec.get("kind") == "traffic":
                task.say("simulating traffic")
                df, info = synth_traffic.simulate(spec, d)
                task.say(f"{info['requests']:,} requests from {info['clients']:,} clients became {len(df):,} rows")
                extra = {"spec": info["spec"], "featurizer": info["featurizer"]}
                if category == "tabular_anomaly":
                    df["label"] = (df["label"] == info["positive_label"]).astype(int)
                else:
                    extra["positive_label"] = info["positive_label"]
                # a fifth each for validation and test: a false-positive budget needs many legitimate rows to be measured
                opts = {"valid": 0.2, "test": 0.2, "split_by": "group", **options, "label_column": "label", "group_column": "ip", "time_column": "window_start"}
                return _finish(ds_id, name=name, category=category, source="synthetic", df=df, options=opts, extra=extra)
            if category in schemas.TABULAR and not spec.get("describe"):
                task.say("simulating")
                df = synth_tabular.simulate(spec)
                return _finish(ds_id, name=name, category=category, source="synthetic", df=df,
                               options={**options, "label_column": spec.get("label_column", "label")}, extra={"spec": spec})
            prov = get_provider(provider, model)
            if category in schemas.TABULAR:
                task.say(f"asking {prov.name}/{prov.model} to design the simulator")
                tspec = synth_llm.propose_tabular_spec(spec["describe"], prov, int(spec.get("rows", 5000)))
                task.say("simulating")
                df = synth_tabular.simulate(tspec)
                return _finish(ds_id, name=name, category=category, source="synthetic", df=df,
                               options={**options, "label_column": tspec.get("label_column", "label")}, extra={"spec": tspec})
            gen = synth_llm.GENERATORS.get(category)
            if gen is None:
                raise ValueError(f"no synthetic generator for category {category}")
            task.say(f"generating with {prov.name}/{prov.model}")
            rows = gen(spec, prov, task, d)
            if task.cancelled:
                db.update("datasets", ds_id, status="cancelled", rows=len(rows))
                return {"id": ds_id, "status": "cancelled", "rows": len(rows)}
            return _finish(ds_id, name=name, category=category, source="synthetic", rows=rows, options=options,
                           extra={"spec": {k: v for k, v in spec.items() if k != "seeds"}, "provider": prov.name, "model": prov.model})
        except Exception as e:
            db.update("datasets", ds_id, status="error", error=str(e))
            raise

    task = tasks.start("dataset", f"Generate {name}", run, id=f"gen-{ds_id}")
    return task, ds_id


def mark_interrupted() -> int:
    """On startup, settle datasets left in 'generating' by a process that is gone. Returns how many."""
    n = 0
    for d in db.list_("datasets"):
        if d.get("status") == "generating" and tasks.get(f"gen-{d['id']}") is None:
            db.update("datasets", d["id"], only_if=lambda doc: doc.get("status") == "generating", status="error",
                      error="generation was interrupted (the server stopped). Generate the dataset again.")
            n += 1
    return n


# --- read ----------------------------------------------------------------------------------------

def list_datasets(category: str | None = None) -> list[dict[str, Any]]:
    out = db.list_("datasets")
    return [d for d in out if not category or d["category"] == category]


def get(ds_id: str) -> dict[str, Any] | None:
    return db.get("datasets", ds_id)


def preview(ds_id: str, limit: int = 20) -> dict[str, Any]:
    meta = get(ds_id)
    if meta is None:
        raise KeyError(ds_id)
    d = dataset_dir(ds_id)
    if meta.get("format") == "csv" and (d / "train.csv").exists():
        df = pd.read_csv(d / "train.csv", nrows=limit)
        return {"columns": list(df.columns), "rows": json.loads(df.to_json(orient="values"))}
    rows = validators.read_jsonl(d / "train.jsonl")[:limit]
    return {"columns": None, "rows": rows}


def delete(ds_id: str) -> None:
    audit.record("dataset.delete", dataset=ds_id)
    shutil.rmtree(dataset_dir(ds_id), ignore_errors=True)
    db.delete("datasets", ds_id)
