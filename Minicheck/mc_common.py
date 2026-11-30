"""Shared helpers for the MiniCheck detector: config, claim splitting, documents,
aggregation and metrics. No model code here (see score.py)."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

MC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(MC_DIR)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

NLTK_DIR = os.path.join(MC_DIR, "nltk_data")


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    with open(path or os.path.join(MC_DIR, "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def rpath(p: str) -> str:
    """Resolve a config path relative to the project root."""
    return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)


def out_dir(cfg: Dict[str, Any]) -> str:
    d = rpath(cfg["paths"]["outputs"])
    os.makedirs(d, exist_ok=True)
    return d


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=False)
        f.write("\n")


# --------------------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------------------

def ensure_nltk() -> None:
    import nltk
    if NLTK_DIR not in nltk.data.path:
        nltk.data.path.insert(0, NLTK_DIR)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", download_dir=NLTK_DIR, quiet=True)


_HAS_ALNUM = re.compile(r"[A-Za-z0-9]")


def split_claims(answer: str) -> List[Dict[str, Any]]:
    """Answer -> sentences with character offsets into the original answer.

    nltk sent_tokenize within each newline-separated block (the library's own document
    splitter). Pieces with no letter or digit are dropped. Offsets are found by searching
    forward in the answer, so they always satisfy answer[start:end] == text.
    """
    from nltk.tokenize import sent_tokenize
    ensure_nltk()
    claims: List[Dict[str, Any]] = []
    cursor = 0
    for block in answer.split("\n"):
        for sent in sent_tokenize(block):
            sent = sent.strip()
            if not sent:
                continue
            start = answer.find(sent, cursor)
            if start < 0:  # should not happen; fall back to an unanchored search
                start = answer.find(sent)
            end = start + len(sent)
            cursor = max(cursor, end)
            if _HAS_ALNUM.search(sent):
                claims.append({"text": sent, "start": start, "end": end})
    return claims


def build_document(evidence: Sequence[Dict[str, Any]], question: str, doc_format: str) -> str:
    passages = "\n\n".join(item["text"] for item in evidence)
    if doc_format == "evidence":
        return passages
    if doc_format == "question_evidence":
        return f"Question: {question}\n\n{passages}"
    raise ValueError(f"unknown doc_format {doc_format!r}")


def refusal_flags(claims: Sequence[str], patterns: Sequence[str]) -> List[bool]:
    regs = [re.compile(p, re.I) for p in patterns]
    return [any(r.search(c) for r in regs) for c in claims]


def overlaps_span(start: int, end: int, labels: Sequence[Dict[str, Any]]) -> bool:
    return any(lb["start"] < end and start < lb["end"] for lb in labels)


# --------------------------------------------------------------------------------------
# Aggregation: sentence support probabilities -> one response support score
# --------------------------------------------------------------------------------------

def response_support(probs: Sequence[float], is_refusal: Sequence[bool],
                     aggregation: str, refusal_sentences: str) -> float:
    vals = [p for p, r in zip(probs, is_refusal) if not (refusal_sentences == "drop" and r)]
    if not vals:
        # No checkable claim left (only refusals, or an answer with no sentences):
        # nothing is asserted, so nothing is unsupported.
        return 1.0
    if aggregation == "min":
        return float(min(vals))
    if aggregation == "mean":
        return float(sum(vals) / len(vals))
    raise ValueError(f"unknown aggregation {aggregation!r}")


# --------------------------------------------------------------------------------------
# Metrics. Positive class = hallucinated. Score = 1 - support (higher = more suspicious).
# Prediction: hallucinated iff support < tau.
# --------------------------------------------------------------------------------------

def auroc(y: Sequence[int], score: Sequence[float]) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, score))


def confusion(y: Sequence[int], support: Sequence[float], tau: float) -> Dict[str, Any]:
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(support) < tau).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tpr = tp / (tp + fn) if tp + fn else float("nan")
    tnr = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * tpr / (prec + tpr) if tp and (prec + tpr) else 0.0
    return {
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "recall_hallucinated": tpr,          # hallucinated answers caught
        "specificity_clean": tnr,            # clean answers passed
        "false_alarm_rate": 1 - tnr if tnr == tnr else float("nan"),
        "balanced_accuracy": (tpr + tnr) / 2,
        "precision": prec,
        "f1": f1,
        "flag_rate": float(pred.mean()),
    }


def best_threshold(y: Sequence[int], support: Sequence[float]) -> Tuple[float, float]:
    """tau maximising balanced accuracy. Candidates are midpoints between consecutive
    distinct support values (plus the ends). Ties -> the tau closest to 0.5."""
    s = np.unique(np.asarray(support, dtype=float))
    cands = np.concatenate([[s[0] - 1e-9], (s[:-1] + s[1:]) / 2, [s[-1] + 1e-9]])
    y = np.asarray(y, dtype=int)
    sup = np.asarray(support, dtype=float)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    best = (-1.0, 0.5)
    for t in cands:
        pred = sup < t
        ba = ((pred & (y == 1)).sum() / pos + (~pred & (y == 0)).sum() / neg) / 2
        if ba > best[0] + 1e-12 or (abs(ba - best[0]) <= 1e-12 and abs(t - 0.5) < abs(best[1] - 0.5)):
            best = (float(ba), float(t))
    return best[1], best[0]


def bootstrap_ci(fn, n: int, samples: int, seed: int) -> Tuple[float, float]:
    """Percentile 95% CI of fn(idx) over resampled index arrays of length n."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(samples):
        v = fn(rng.integers(0, n, n))
        if v == v:  # skip NaN (single-class resample)
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def fmt(x: Any, nd: int = 3) -> str:
    if isinstance(x, float):
        return "n/a" if x != x else f"{x:.{nd}f}"
    return str(x)
