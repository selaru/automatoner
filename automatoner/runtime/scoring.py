"""Score records with a tabular model trained by Automatoner. Needs numpy and onnxruntime, nothing else.

A model folder holds model.onnx, features.json (how to turn a record into numbers) and inference.json (how to
read the model's output). Results:

  anomaly models   {"score": 0..1, "is_anomaly": bool, "flagged": bool, "reason": "..."}
  classifiers      {"label": "...", "probability": 0..1, "probabilities": {...}}
                   plus, when the model has a class to flag: "score" (that class's probability), "flagged",
                   "reason" and "reasons" (the columns that push the score up most, against typical normal values;
                   "effect" is how far the score falls when that column alone is put back to typical)
"""
from __future__ import annotations

import json
import os

import numpy as np
import onnxruntime as ort

MAX_REASONS = 3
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
        self.columns = self.numeric + list(self.categorical)
        # one slice of the input vector per column: the unit a reason is about
        self.groups, at = [], len(self.numeric)
        for i, c in enumerate(self.numeric):
            self.groups.append((c, slice(i, i + 1)))
        for c, values in self.categorical.items():
            self.groups.append((c, slice(at, at + len(values))))
            at += len(values)
        self.dim = at

    # --- records to numbers ----------------------------------------------------------------------

    def transform(self, records: list[dict]) -> np.ndarray:
        f = self.features
        rows = []
        for n, r in enumerate(records):
            if not isinstance(r, dict):
                raise ValueError(f"record {n} is not an object")
            v = []
            for c in self.numeric:
                x = r.get(c)
                if x is None or x == "":
                    x = f["median"][c]
                else:
                    try:
                        x = float(x)
                    except (TypeError, ValueError):
                        raise ValueError(f"record {n}: {c} must be a number, got {x!r}") from None
                    if x != x:  # NaN, as pandas writes a missing value
                        x = f["median"][c]
                v.append((x - f["mean"][c]) / f["std"][c])
            for c, values in self.categorical.items():
                s = str(r.get(c))
                v.extend(1.0 if s == val else 0.0 for val in values)
            rows.append(v)
        return np.asarray(rows, dtype=np.float32).reshape(len(rows), self.dim)

    def _run(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.session.run([self.infer["onnx_output"]], {self.input: X})[0], dtype=float)

    # --- scoring ---------------------------------------------------------------------------------

    def score(self, records: list[dict], reasons: bool = True) -> list[dict]:
        if not records:
            return []
        X = self.transform(records)
        out = self._run(X)
        if self.infer["mode"] == "anomaly":
            return self._anomaly(X, out)
        return self._classify(records, X, out, reasons)

    def _anomaly(self, X: np.ndarray, out: np.ndarray) -> list[dict]:
        infer = self.infer
        raw = infer["raw_sign"] * out.reshape(-1)
        score = np.clip((raw - infer["lo"]) / (infer["hi"] - infer["lo"]), 0.0, 1.0)
        results = []
        for s, x in zip(score, X):
            flag = bool(s >= infer["threshold"])
            results.append({"score": round(float(s), 4), "is_anomaly": flag, "flagged": flag, "reason": self._outlier_reason(x) if flag else ""})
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
                res.update({"score": round(float(p[pos]), 4), "flagged": i == pos, "reason": "", "reasons": []})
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
