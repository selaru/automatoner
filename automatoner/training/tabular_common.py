"""Shared pieces for the scikit-learn, LightGBM and tiny PyTorch trainers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .base import TrainContext, field_
from .features import FeatureSpec


def load_splits(ctx: TrainContext) -> dict[str, pd.DataFrame]:
    d = ctx.dataset_dir
    return {p: pd.read_csv(d / f"{p}.csv") for p in ("train", "valid", "test") if (d / f"{p}.csv").exists()}


def build_features(ctx: TrainContext, train: pd.DataFrame) -> FeatureSpec:
    ds = ctx.dataset
    spec = FeatureSpec.fit(train, ds["numeric_columns"], ds["categorical_columns"], log_scale=bool(ctx.config.get("log_scale", True)))
    if spec.log:
        ctx.log(f"log-scaled (a few values far above the rest): {', '.join(spec.log)}")
    for c in spec.other:
        ctx.log(f"{c}: kept the {len(spec.categorical[c]) - 1} most common values, the rest count as 'other'")
    return spec


def feature_fields() -> list[dict[str, Any]]:
    return [field_("log_scale", "Log-scale heavy-tailed columns", "bool", True, advanced=True,
                   help="Counts and sizes where a few values dwarf the rest are put on a log scale first. Chosen per column from the training data.")]



def threshold_by_f1(raw_valid: np.ndarray, y_valid: np.ndarray) -> float | None:
    if y_valid is None or len(set(y_valid.tolist())) < 2:
        return None
    best, best_f1 = None, -1.0
    for t in np.unique(np.quantile(raw_valid, np.linspace(0.5, 0.999, 200))):
        pred = raw_valid >= t
        tp = float((pred & (y_valid == 1)).sum()); fp = float((pred & (y_valid == 0)).sum()); fn = float(((~pred) & (y_valid == 1)).sum())
        f1 = 2 * tp / max(1.0, 2 * tp + fp + fn)
        if f1 > best_f1:
            best, best_f1 = float(t), f1
    return best


def anomaly_metrics(raw: np.ndarray, y: np.ndarray | None, threshold: float | None) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    out: dict[str, Any] = {"n": int(len(raw))}
    if y is None or len(set(y.tolist())) < 2:
        out["note"] = "no labels in the test split; only score distribution is available"
        out["score_p50"] = float(np.median(raw)); out["score_p99"] = float(np.quantile(raw, 0.99))
        return out
    out["auroc"] = float(roc_auc_score(y, raw))
    out["average_precision"] = float(average_precision_score(y, raw))
    k = int(y.sum())
    top = np.argsort(-raw)[:k]
    out["precision_at_k"] = float(y[top].mean())
    out["k"] = k
    if threshold is not None:
        pred = raw >= threshold
        tp = float((pred & (y == 1)).sum()); fp = float((pred & (y == 0)).sum()); fn = float(((~pred) & (y == 1)).sum())
        out.update({"threshold_precision": tp / max(1.0, tp + fp), "threshold_recall": tp / max(1.0, tp + fn),
                    "threshold_f1": 2 * tp / max(1.0, 2 * tp + fp + fn), "false_positive_rate": fp / max(1.0, float((y == 0).sum()))})
    return out


# --- where to draw the line: thresholds chosen by what a false alarm costs ----------------------------

FPR_TARGETS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)


def decision_fields(anomaly: bool = False) -> list[dict[str, Any]]:
    fields = [
        field_("max_false_positive_rate", "Max false-positive rate", "float", 0.0, min=0.0, max=0.5,
               help="Raise the bar until at most this share of normal rows is flagged on the validation split. 0.001 means 1 in 1000. 0 turns it off."),
        field_("min_precision", "Min precision", "float", 0.0, min=0.0, max=1.0,
               help="Raise the bar until at least this share of flags is right on the validation split. 0 turns it off."),
        field_("block_max_false_positive_rate", "Max false-positive rate for blocking", "float", 0.0, min=0.0, max=0.5,
               help="A second, stricter bar for the strongest action (the WAF blocker blocks above it and only challenges below). "
                    "0 uses the same bar as a flag."),
    ]
    if not anomaly:
        fields.append(field_("positive_class", "Class to flag", "text", "", advanced=True,
                             help="The class a flag means, for example bot. Blank uses the dataset's, or the rarer of two classes."))
    return fields


def _pct(x: float) -> str:
    return f"{x * 100:.3g}%"


def _curve(score: np.ndarray, positive: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distinct scores from highest to lowest, with the true and false positives when everything at or above each is flagged."""
    order = np.argsort(-score, kind="stable")
    s, pos = score[order], positive[order].astype(bool)
    tp, fp = np.cumsum(pos), np.cumsum(~pos)
    last = np.r_[s[1:] != s[:-1], True]
    return s[last], tp[last], fp[last]


def pick_threshold(score: np.ndarray, positive: np.ndarray, max_fpr: float = 0.0, min_precision: float = 0.0) -> tuple[float | None, str]:
    """The threshold that catches the most while keeping false positives within max_fpr and precision above min_precision.

    Returns (threshold, how it was chosen). The threshold sits halfway to the next lower score, so a rounding difference
    between the trainer and the exported model cannot flip a decision. None when the split cannot say (one class only).
    """
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0 or (max_fpr <= 0 and min_precision <= 0):
        return None, ""
    thr, tp, fp = _curve(np.asarray(score, dtype=float), positive)
    fpr, precision = fp / n_neg, tp / (tp + fp)
    ok = np.ones(len(thr), dtype=bool)
    wants = []
    if max_fpr > 0:
        ok &= fpr <= max_fpr
        wants.append(f"at most {_pct(max_fpr)} false positives")
    if min_precision > 0:
        ok &= precision >= min_precision
        wants.append(f"at least {_pct(min_precision)} precision")
    note = " and ".join(wants) + " on the validation split"
    if max_fpr > 0 and max_fpr * n_neg < 1:
        note += f" (it has {n_neg} normal rows, too few to measure that rate, so none of them may be flagged)"
    if ok.any():
        # most caught within the budget; when several thresholds catch the same, the highest one, which flags the fewest normal rows
        best = tp[ok].max()
        i = int(np.nonzero(ok & (tp == best))[0].min())
    else:
        allowed = fpr <= max_fpr if max_fpr > 0 and (fpr <= max_fpr).any() else np.ones(len(thr), dtype=bool)
        i = int(np.nonzero(allowed)[0][np.argmax(precision[allowed])])
        note += "; not reachable, so the closest point was used"
    low = thr[i + 1] if i + 1 < len(thr) else thr[i]
    return float((thr[i] + low) / 2), note


def flag_metrics(flagged: np.ndarray, positive: np.ndarray) -> dict[str, float]:
    flagged, positive = np.asarray(flagged, dtype=bool), np.asarray(positive, dtype=bool)
    tp, fp = float((flagged & positive).sum()), float((flagged & ~positive).sum())
    return {"flag_precision": tp / max(1.0, tp + fp), "flag_recall": tp / max(1.0, float(positive.sum())),
            "false_positive_rate": fp / max(1.0, float((~positive).sum())), "flagged_share": float(flagged.mean()) if len(flagged) else 0.0}


def operating_points(valid_score: np.ndarray, valid_pos: np.ndarray, test_score: np.ndarray, test_pos: np.ndarray,
                     chosen: float | None, chosen_note: str = "", block: float | None = None) -> list[dict[str, Any]]:
    """The trade-off table: a threshold picked on validation for each false-positive budget, then measured on test."""
    n_neg = int((~np.asarray(valid_pos, dtype=bool)).sum())
    rows: list[dict[str, Any]] = []
    targets = [(0.5 / max(1, n_neg), "no false positives")] + [(t, f"{_pct(t)} false positives") for t in FPR_TARGETS if t * n_neg >= 1]
    seen: set[float] = set()
    for target, name in targets:
        thr, _ = pick_threshold(valid_score, valid_pos, max_fpr=target)
        if thr is None or thr in seen:
            continue
        seen.add(thr)
        rows.append({"target": name, "threshold": thr})
    if chosen is not None:
        asked = chosen_note.split(" on the validation")[0] or "chosen"
        match = next((r for r in rows if r["threshold"] == chosen), None)
        if match is None:
            rows.append({"target": asked, "threshold": chosen})
        else:
            match["target"] = asked  # several budgets can land on one threshold; show the one that was asked for
    if block is not None and not any(r["threshold"] == block for r in rows):
        rows.append({"target": "blocking", "threshold": block})
    rows.sort(key=lambda r: -r["threshold"])
    for r in rows:
        m = flag_metrics(np.asarray(test_score) >= r["threshold"], test_pos)
        r.update({"false_positive_rate": m["false_positive_rate"], "precision": m["flag_precision"], "recall": m["flag_recall"],
                  "flagged_share": m["flagged_share"], "chosen": chosen is not None and r["threshold"] == chosen,
                  "block": block is not None and r["threshold"] == block})
    return rows


def block_threshold(cfg: dict[str, Any], score: np.ndarray, positive: np.ndarray, flag_threshold: float | None) -> tuple[float | None, str]:
    """The stricter threshold above which a flag is sure enough for the strongest action. Never below the flag threshold."""
    budget = float(cfg.get("block_max_false_positive_rate") or 0)
    if budget <= 0:
        return None, ""
    thr, note = pick_threshold(score, positive, max_fpr=budget)
    if thr is None:
        return None, ""
    return (max(thr, flag_threshold) if flag_threshold is not None else thr), note


def anomaly_threshold(cfg: dict[str, Any], raw_valid: np.ndarray | None, y_valid: np.ndarray | None) -> tuple[float | None, str]:
    """Threshold on raw anomaly scores from a labelled validation split: a false-positive budget when one is set, else best F1."""
    if raw_valid is None or y_valid is None or len(set(y_valid.tolist())) < 2:
        return None, ""
    thr, note = pick_threshold(raw_valid, y_valid == 1, float(cfg.get("max_false_positive_rate") or 0), float(cfg.get("min_precision") or 0))
    if thr is not None:
        return thr, note
    return threshold_by_f1(raw_valid, y_valid), "best F1 on the validation split"


def anomaly_block_threshold(cfg: dict[str, Any], raw: dict[str, tuple[np.ndarray, np.ndarray | None]], thr: float, lo: float, hi: float) -> tuple[float | None, float | None, str]:
    """(threshold on the 0..1 score, the same on raw scores, how it was chosen) for the strongest action of an anomaly model."""
    sv, yv = raw.get("valid", (None, None))
    if sv is None or yv is None or len(set(yv.tolist())) < 2:
        return None, None, ""
    strict, note = block_threshold(cfg, sv, yv == 1, thr)
    if strict is None:
        return None, None, ""
    return float(min(1.0, max(0.5, (strict - lo) / (hi - lo)))), strict, note


def anomaly_points(raw: dict[str, tuple[np.ndarray, np.ndarray | None]], thr: float, note: str, block: float | None = None) -> list[dict[str, Any]] | None:
    """Trade-off table for an anomaly model; raw maps split name to (scores, 0/1 labels)."""
    if "valid" not in raw or "test" not in raw:
        return None
    (sv, yv), (st, yt) = raw["valid"], raw["test"]
    if yv is None or yt is None or len(set(yv.tolist())) < 2 or len(set(yt.tolist())) < 2:
        return None
    return operating_points(sv, yv == 1, st, yt == 1, thr, note, block)


def positive_class(cfg: dict[str, Any], dataset: dict[str, Any], classes: list[str], y_train: np.ndarray) -> str | None:
    """The class a flag stands for: the trainer setting, else the dataset's, else the rarer of two classes."""
    asked = str(cfg.get("positive_class") or "").strip()
    if asked:
        if asked not in classes:
            raise ValueError(f"positive_class {asked!r} is not one of the labels {classes}")
        return asked
    if dataset.get("positive_label") in classes:
        return dataset["positive_label"]
    if len(classes) == 2:
        return classes[int(np.bincount(y_train, minlength=2).argmin())]
    return None


def typical_values(df: pd.DataFrame, spec: FeatureSpec) -> dict[str, Any]:
    """What a normal row looks like, column by column: the yardstick the exported model explains a flag against."""
    out: dict[str, Any] = {}
    for c in spec.numeric:
        v = df[c].median() if len(df) else spec.median[c]
        out[c] = float(spec.median[c] if pd.isna(v) else v)
    for c, values in spec.categorical.items():
        mode = df[c].astype(str).mode() if len(df) else []
        out[c] = str(mode[0]) if len(mode) else values[0]
    return out


def decide(proba: np.ndarray, pos: int | None, threshold: float | None) -> np.ndarray:
    """Predicted class per row. With a threshold, the positive class must clear it; otherwise the best other class wins."""
    if pos is None or threshold is None:
        return proba.argmax(1)
    rest = proba.copy()
    rest[:, pos] = -1.0
    out = rest.argmax(1)
    out[proba[:, pos] >= threshold] = pos
    return out


def evaluate_classifier(ctx: TrainContext, classes: list[str], spec: FeatureSpec, splits: dict[str, pd.DataFrame], label: str,
                        predict_proba: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Score a trained classifier on validation and test and settle how its output becomes a decision.

    Returns (inference settings for the exported model, metrics per split, extra manifest entries).
    """
    cfg = ctx.config
    idx = {c: i for i, c in enumerate(classes)}
    scored: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in ("valid", "test"):
        df = splits.get(name)
        if df is not None and len(df):
            y = df[label].astype(str).map(idx).fillna(-1).astype(int).to_numpy()
            keep = y >= 0
            if keep.any():
                scored[name] = (y[keep], predict_proba(spec.transform(df)[keep]))
    train = splits["train"]
    name = positive_class(cfg, ctx.dataset, classes, train[label].astype(str).map(idx).to_numpy())
    inference: dict[str, Any] = {"mode": "classification", "classes": classes}
    extras: dict[str, Any] = {}
    pos, threshold, note = None, None, ""
    if name is not None:
        pos = classes.index(name)
        inference["positive_class"] = name
        inference["typical"] = typical_values(train[train[label].astype(str) != name], spec)
        max_fpr, min_precision = float(cfg.get("max_false_positive_rate") or 0), float(cfg.get("min_precision") or 0)
        if max_fpr > 0 or min_precision > 0:
            if "valid" not in scored:
                raise ValueError("a false-positive or precision target needs a validation split")
            yv, pv = scored["valid"]
            threshold, note = pick_threshold(pv[:, pos], yv == pos, max_fpr, min_precision)
            if threshold is None:
                ctx.log(f"no threshold set: the validation split does not hold both {name!r} and other rows")
            else:
                inference["threshold"] = threshold
                extras["threshold_source"] = note
                ctx.log(f"flag {name!r} when its probability is at least {threshold:.4f} ({note})")
    elif cfg.get("max_false_positive_rate") or cfg.get("min_precision") or cfg.get("block_max_false_positive_rate"):
        raise ValueError(f"with {len(classes)} classes, set positive_class to say which one a flag means")
    strict = None
    if pos is not None and "valid" in scored:
        yv, pv = scored["valid"]
        strict, strict_note = block_threshold(cfg, pv[:, pos], yv == pos, threshold)
        if strict is not None:
            inference["block_threshold"] = strict
            extras["block_threshold_source"] = strict_note
            ctx.log(f"sure enough to block at {strict:.4f} ({strict_note})")
    metrics: dict[str, Any] = {}
    for split, (y, proba) in scored.items():
        pred = decide(proba, pos, threshold)
        metrics[split] = classification_metrics(y, pred, proba, classes)
        if pos is not None:
            metrics[split].update(flag_metrics(pred == pos, y == pos))
            if strict is not None:
                sure = flag_metrics((pred == pos) & (proba[:, pos] >= strict), y == pos)
                metrics[split].update(block_precision=sure["flag_precision"], block_recall=sure["flag_recall"], block_false_positive_rate=sure["false_positive_rate"])
    if pos is not None and "valid" in scored and "test" in scored:
        (yv, pv), (yt, pt) = scored["valid"], scored["test"]
        if len(set((yv == pos).tolist())) == 2 and len(set((yt == pos).tolist())) == 2:
            extras["operating_points"] = operating_points(pv[:, pos], yv == pos, pt[:, pos], yt == pos, threshold, note, strict)
    return inference, metrics, extras


def calibrate(raw_train: np.ndarray, threshold_raw: float) -> tuple[float, float]:
    """Map raw anomaly scores to 0..1 so the alert threshold is exactly 0.5.

    0 is the typical normal score (the median on training data); the scale saturates at 1 for scores twice as far
    above normal as the threshold is. Returns (lo, hi).
    """
    lo = float(np.median(raw_train))
    gap = max(float(threshold_raw) - lo, 1e-9)
    return lo, lo + 2.0 * gap


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None, classes: list[str]) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, roc_auc_score
    out: dict[str, Any] = {"n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
                           "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(classes))), zero_division=0)
    out["per_class"] = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(classes)}
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()
    if proba is not None and len(classes) == 2 and len(set(y_true.tolist())) == 2:
        out["auroc"] = float(roc_auc_score(y_true, proba[:, 1]))
    return out


def onnx_parity(onnx_bytes: bytes, X: np.ndarray, expected: np.ndarray, output_name: str) -> dict[str, Any]:
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    got = sess.run([output_name], {sess.get_inputs()[0].name: X.astype(np.float32)})[0]
    got = np.asarray(got, dtype=float).reshape(expected.shape)
    return {"output": output_name, "outputs": names, "max_abs_diff": float(np.max(np.abs(got - expected))), "rows": int(len(X))}


def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
