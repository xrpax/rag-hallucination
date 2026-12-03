"""Shared helpers for the MiniCheck detector: config, claims (shared splitter), documents,
aggregation and metrics. No model code here (see run_minicheck.py)."""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "detectors.yaml")
sys.path.insert(0, SRC_DIR)

from detector_inputs import SEGMENTATION_VERSION as SEGMENTATION, split_sentences  # noqa: E402

NLTK_DIR = os.path.join(PROJECT_ROOT, "models", "nltk_data")  # gitignored


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """MiniCheck settings: the `minicheck` section of configs/detectors.yaml (or of --config)."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["minicheck"] if "minicheck" in cfg else cfg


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
    """The library's document chunking (sent_tokenize_with_newlines) needs nltk punkt."""
    import nltk
    if NLTK_DIR not in nltk.data.path:
        nltk.data.path.insert(0, NLTK_DIR)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", download_dir=NLTK_DIR, quiet=True)


def claims_of(answer: str) -> List[Dict[str, Any]]:
    """Answer -> claims, using the splitter shared by every detector
    (src/detector_inputs.split_sentences, version SEGMENTATION). Each claim is
    {"index", "start", "end", "text"} with answer[start:end] == text."""
    return [dict(c) for c in split_sentences(answer)]


def build_document(evidence: Sequence[Dict[str, Any]]) -> str:
    """The document MiniCheck checks claims against: the evidence passages only."""
    return "\n\n".join(item["text"] for item in evidence)


def score_path(od: str, name: str, chunk: int, tag: str = "") -> str:
    """outputs/minicheck/scores/<name>__evidence__c<chunk>__<segmentation><tag>.jsonl"""
    return os.path.join(od, "scores", f"{name}__evidence__c{chunk}__{SEGMENTATION}{tag}.jsonl")


def check_segmentation(rows: Iterable[Dict[str, Any]], path: str) -> None:
    """Refuse score files written with another sentence splitter."""
    bad = {r.get("segmentation") for r in rows} - {SEGMENTATION}
    if bad:
        raise SystemExit(f"{path}: segmentation {sorted(map(str, bad))} != {SEGMENTATION}; re-score")


def overlaps_span(start: int, end: int, labels: Sequence[Dict[str, Any]]) -> bool:
    return any(lb["start"] < end and start < lb["end"] for lb in labels)


# --------------------------------------------------------------------------------------
# Aggregation: sentence support probabilities -> one response support score
# --------------------------------------------------------------------------------------

def response_support(probs: Sequence[float], aggregation: str) -> float:
    if not len(probs):
        raise ValueError("response has no claims")  # never happens with split_sentences on dev/tune
    if aggregation == "min":
        return float(min(probs))
    if aggregation == "mean":
        return float(sum(probs) / len(probs))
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


def best_threshold_f1(y: Sequence[int], support: Sequence[float]) -> Tuple[float, float]:
    """tau maximising F1 (flag iff support < tau). Same candidates as best_threshold.
    Ties -> the larger tau (flags more), as HHEM's first dev summary did
    (scripts/hhem_dev_summary.py: ties -> the lower risk threshold)."""
    s = np.unique(np.asarray(support, dtype=float))
    cands = np.concatenate([[s[0] - 1e-9], (s[:-1] + s[1:]) / 2, [s[-1] + 1e-9]])
    y = np.asarray(y, dtype=int)
    best = (-1.0, 0.0)
    for t in cands:
        f1 = confusion(y, support, t)["f1"]
        if f1 > best[0] + 1e-12 or (abs(f1 - best[0]) <= 1e-12 and t > best[1]):
            best = (float(f1), float(t))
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
