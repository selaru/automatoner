"""Score records with a tabular model trained by Automatoner. Needs numpy and onnxruntime, nothing else.

After each score() call, Scorer.last says what came in: how many records, how many flagged, how many values were
missing or never seen in training, and how far the inputs have drifted from the training data.

A model folder holds model.onnx, features.json (how to turn a record into numbers) and inference.json (how to
read the model's output). Results:

  anomaly models   {"score": 0..1, "is_anomaly": bool, "flagged": bool, "confident": bool, "reason": "..."}
  classifiers      {"label": "...", "probability": 0..1, "probabilities": {...}}
                   plus, when the model has a class to flag: "score" (that class's probability), "flagged",
                   "confident" (the score also clears the model's stricter bar, when it has one; else same as flagged),
                   "reason" and "reasons" (the columns that push the score up most, against typical normal values;
                   "effect" is how far the score falls when that column alone is put back to typical)
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import onnxruntime as ort

MAX_REASONS = 3
OTHER = "__other__"
MIN_EFFECT = 0.1  # in log-odds: smaller shifts are not worth naming


def _short(v) -> str:
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3g}"
    return str(v)


def _log_odds(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


class Scorer:
    def __init__(self, folder: str) -> None:
        with open(os.path.join(folder, "features.json"), encoding="utf-8") as f:
            self.features = json.load(f)
        with open(os.path.join(folder, "inference.json"), encoding="utf-8") as f:
            self.infer = json.load(f)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.session = ort.InferenceSession(os.path.join(folder, "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.numeric = list(self.features["numeric"])
        self.categorical = dict(self.features["categorical"])
        self.log = set(self.features.get("log") or [])      # columns put on a log scale before standardising
        self.other = set(self.features.get("other") or [])  # columns whose unseen values go to an "other" slot
        self.columns = self.numeric + list(self.categorical)
        # one slice of the input vector per column: the unit a reason is about
        self.groups, at = [], len(self.numeric)
        for i, c in enumerate(self.numeric):
            self.groups.append((c, slice(i, i + 1)))
        for c, values in self.categorical.items():
            self.groups.append((c, slice(at, at + len(values))))
            at += len(values)
        self.dim = at
        self.last: dict = {}  # what the latest score() call saw: counts and how far its inputs sit from the training data

    # --- records to numbers ----------------------------------------------------------------------

    def transform(self, records: list[dict]) -> np.ndarray:
        f = self.features
        rows = []
        missing = unknown = 0
        for n, r in enumerate(records):
            if not isinstance(r, dict):
                raise ValueError(f"record {n} is not an object")
            if self.columns and not any(c in r for c in self.columns):
                raise ValueError(f"record {n} has none of the model's columns ({', '.join(self.columns)})")
            v = []
            for c in self.numeric:
                x = r.get(c)
                if x is None or x == "":
                    x = f["median"][c]
                    missing += 1
                else:
                    try:
                        x = float(x)
                    except (TypeError, ValueError):
                        raise ValueError(f"record {n}: {c} must be a number, got {x!r}") from None
                    if x != x:  # NaN, as pandas writes a missing value
                        x = f["median"][c]
                        missing += 1
                if c in self.log:
                    x = math.copysign(math.log1p(abs(x)), x)
                v.append((x - f["mean"][c]) / f["std"][c])
            for c, values in self.categorical.items():
                s = str(r.get(c))
                if s not in values:
                    if r.get(c) is None:
                        missing += 1
                    else:
                        unknown += 1  # a value the training data never had
                    if c in self.other:
                        s = OTHER
                v.extend(1.0 if s == val else 0.0 for val in values)
            rows.append(v)
        X = np.asarray(rows, dtype=np.float32).reshape(len(rows), self.dim)
        k = len(self.numeric)
        # in training every numeric column averages 0 with spread 1, so the batch average is the drift, in standard deviations
        shift = float(np.abs(X[:, :k].mean(axis=0)).mean()) if k and len(rows) else 0.0
        self._inputs = {"missing_values": missing, "unknown_categories": unknown, "feature_shift": round(shift, 4)}
        return X

    def _run(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.session.run([self.infer["onnx_output"]], {self.input: X})[0], dtype=float)

    # --- scoring ---------------------------------------------------------------------------------

    def score(self, records: list[dict], reasons: bool = True) -> list[dict]:
        if not records:
            self.last = {"records": 0, "flagged": 0, "missing_values": 0, "unknown_categories": 0, "feature_shift": 0.0}
            return []
        X = self.transform(records)
        inputs = self._inputs  # _explain() transforms again for its baseline, so keep this call's numbers
        out = self._run(X)
        results = self._anomaly(X, out) if self.infer["mode"] == "anomaly" else self._classify(records, X, out, reasons)
        scores = [r["score"] for r in results if "score" in r]
        self.last = {"records": len(results), "flagged": sum(1 for r in results if r.get("flagged")), **inputs}
        if scores:
            self.last.update(score_mean=round(float(np.mean(scores)), 4), score_max=round(float(np.max(scores)), 4))
        return results

    def metrics_line(self, model: str, extra: dict | None = None) -> str:
        """The latest call's numbers as one CloudWatch embedded-metric line: printed from a Lambda, it becomes metrics
        in the "Automatoner" namespace without any API call. `extra` adds more counts under the same model name."""
        names = {"records": "Records", "flagged": "Flagged", "missing_values": "MissingValues", "unknown_categories": "UnknownCategories",
                 "feature_shift": "FeatureShift", "score_mean": "ScoreMean", "score_max": "ScoreMax"}
        values = {names[k]: v for k, v in self.last.items() if k in names}
        values.update(extra or {})
        counts = {"Records", "Flagged", "MissingValues", "UnknownCategories"} | set(extra or {})
        return json.dumps({"_aws": {"Timestamp": int(time.time() * 1000), "CloudWatchMetrics": [{
            "Namespace": "Automatoner", "Dimensions": [["Model"]],
            "Metrics": [{"Name": k, "Unit": "Count" if k in counts else "None"} for k in values]}]}, "Model": model, **values})

    def _anomaly(self, X: np.ndarray, out: np.ndarray) -> list[dict]:
        infer = self.infer
        raw = infer["raw_sign"] * out.reshape(-1)
        score = np.clip((raw - infer["lo"]) / (infer["hi"] - infer["lo"]), 0.0, 1.0)
        strict = infer.get("block_threshold", infer["threshold"])
        results = []
        for s, x in zip(score, X):
            flag = bool(s >= infer["threshold"])
            results.append({"score": round(float(s), 4), "is_anomaly": flag, "flagged": flag, "confident": flag and float(s) >= strict,
                            "reason": self._outlier_reason(x) if flag else ""})
        return results

    def _outlier_reason(self, x: np.ndarray) -> str:
        z = np.abs(x[: len(self.numeric)])
        if z.size == 0:
            return ""
        i = int(z.argmax())
        direction = "high" if x[i] > 0 else "low"
        return f"{self.numeric[i]} is unusually {direction} ({x[i]:+.1f} standard deviations from normal)"

    def _classify(self, records: list[dict], X: np.ndarray, probs: np.ndarray, reasons: bool) -> list[dict]:
        classes = self.infer["classes"]
        positive = self.infer.get("positive_class")
        pos = classes.index(positive) if positive in classes else None
        threshold = self.infer.get("threshold")
        strict = self.infer.get("block_threshold", 0.0)  # without a stricter bar, every flag is as sure as it gets
        results = []
        for p in probs:
            if pos is not None and threshold is not None:
                # a flag needs the positive class to clear its bar; otherwise the best of the other classes wins
                if p[pos] >= threshold:
                    i = pos
                else:
                    rest = p.copy()
                    rest[pos] = -1.0
                    i = int(rest.argmax())
            else:
                i = int(p.argmax())
            res = {"label": classes[i], "probability": round(float(p[i]), 4),
                   "probabilities": {c: round(float(v), 4) for c, v in zip(classes, p)}}
            if pos is not None:
                res.update({"score": round(float(p[pos]), 4), "flagged": i == pos, "confident": i == pos and float(p[pos]) >= strict,
                            "reason": "", "reasons": []})
            results.append(res)
        if reasons and pos is not None and self.infer.get("typical"):
            self._explain(records, X, probs[:, pos], results, pos)
        return results

    def _baseline(self) -> np.ndarray:
        typical = self.infer["typical"]
        return self.transform([{c: typical.get(c) for c in self.columns}])[0]

    def _explain(self, records: list[dict], X: np.ndarray, p_pos: np.ndarray, results: list[dict], pos: int) -> None:
        """For each flagged record, put one column at a time back to its typical value and see how far the score falls."""
        flagged = [i for i, r in enumerate(results) if r["flagged"]]
        if not flagged or not self.groups:
            return
        base = self._baseline()
        typical = self.infer["typical"]
        trials = np.repeat(X[flagged], len(self.groups), axis=0)
        for k in range(len(flagged)):
            for g, (_, sl) in enumerate(self.groups):
                trials[k * len(self.groups) + g, sl] = base[sl]
        after = self._run(trials)[:, pos].reshape(len(flagged), len(self.groups))
        n_numeric = len(self.numeric)
        for k, i in enumerate(flagged):
            # log-odds, because a score of 0.9999 that falls to 0.99 has moved a long way even though the probability barely has
            effect = _log_odds(p_pos[i:i + 1])[0] - _log_odds(after[k])
            picked = [int(g) for g in np.argsort(-effect)[:MAX_REASONS] if effect[g] >= MIN_EFFECT]
            if not picked and n_numeric:
                # several columns each condemn the record on their own, so removing one changes nothing: name the furthest from typical
                picked = [int(np.abs(X[i, :n_numeric] - base[:n_numeric]).argmax())]
            found = []
            for g in picked:
                name = self.groups[g][0]
                value = records[i].get(name)
                if name in self.numeric and value not in (None, ""):
                    value = float(value)
                found.append({"feature": name, "value": value, "typical": typical.get(name), "effect": round(float(p_pos[i] - after[k, g]), 4)})
            results[i]["reasons"] = found
            results[i]["reason"] = "; ".join(f"{r['feature']} is {_short(r['value'])} (typical {_short(r['typical'])})" for r in found)
