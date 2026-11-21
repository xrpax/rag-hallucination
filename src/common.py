"""Shared helpers for base-dataset preparation and validation.

Kept deliberately small: deterministic serialization, hashing, JSONL/YAML IO, and the
canonical RAGTruth QA record builder. Both prepare_base_data.py and validate_base_data.py
import from here so that the two scripts cannot drift apart in how they hash or read data.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from typing import Any, Dict, Iterator, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --------------------------------------------------------------------------------------
# Deterministic serialization and hashing
# --------------------------------------------------------------------------------------

#: Serialization used for every structured value that gets hashed. Documented in
#: configs/data_prep.yaml under `hashing.json_serialization`. `sort_keys` makes object key
#: order irrelevant; JSON arrays keep their order, so evidence ordering is part of the hash.
def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    """SHA-256 of a string, hashed as UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    """SHA-256 of a structured value under the canonical serialization."""
    return sha256_text(canonical_json(obj))


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------------------

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:  # pragma: no cover - corrupt input
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            # ensure_ascii=False keeps the original characters readable on disk; the file is
            # written as UTF-8. Note this is *file* serialization, not hash serialization.
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_config(path: str) -> Dict[str, Any]:
    import yaml  # imported here so the dependency is only needed when a config is loaded

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(path: str) -> str:
    """Resolve a config-relative path against the project root."""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def git_revision() -> Optional[str]:
    """Current git commit of this working tree, or None if not under version control."""
    try:
        out = subprocess.run(
            ["git", "-C", PROJECT_ROOT, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


# --------------------------------------------------------------------------------------
# RAGTruth QA specifics
# --------------------------------------------------------------------------------------

def passage_offsets(passages: str, marker_regex: str) -> List[Dict[str, Any]]:
    """Character offsets of the official ``passage N:`` markers inside the passages string.

    Returns derived metadata only. The canonical evidence text is never modified or split.
    For each marker we record where the marker itself starts, and the span of the text that
    follows it up to the next marker (or end of string). Concatenating
    ``passages[marker_start:text_end]`` over all entries reproduces the original string from
    the first marker onward; ``prefix_end`` of the first entry marks any text before it.
    """
    matches = list(re.finditer(marker_regex, passages))
    segments: List[Dict[str, Any]] = []
    for i, m in enumerate(matches):
        text_end = matches[i + 1].start() if i + 1 < len(matches) else len(passages)
        segments.append({
            "index": i + 1,
            "declared_number": int(m.group(1)),
            "marker": m.group(0),
            "marker_start": m.start(),
            "text_start": m.end(),
            "text_end": text_end,
        })
    return segments


def natural_sort_key(response_id: str, source_id: str):
    """Stable ordering key from official identifiers.

    Numeric identifiers sort numerically; anything non-numeric falls back to string order
    while staying deterministic. Ordering is computed from identifiers only, never from the
    order records happen to appear in the raw files.
    """
    def part(value: str):
        s = str(value)
        return (0, int(s), "") if s.isdigit() else (1, 0, s)
    return (part(source_id), part(response_id))


def build_record(
    response: Dict[str, Any],
    source: Dict[str, Any],
    project_split: str,
    marker_regex: str,
) -> Dict[str, Any]:
    """Build one canonical base record from an official response + its source record.

    Answer and evidence text are copied verbatim: no truncation, no whitespace
    normalization, no rewriting.
    """
    source_info = source["source_info"]
    question = source_info["question"]
    passages = source_info["passages"]
    answer = response["response"]

    evidence = [{
        "evidence_id": f"{source['source_id']}:passages",
        "text": passages,
    }]

    labels = response.get("labels", []) or []
    official_annotations = {
        # Verbatim official span annotations; nothing dropped.
        "labels": labels,
        "quality": response.get("quality"),
        "temperature": response.get("temperature"),
        # Derived convenience counts (additive; the raw labels above remain authoritative).
        "n_spans": len(labels),
        "n_spans_implicit_true": sum(1 for lb in labels if lb.get("implicit_true")),
        "label_type_counts": _count_label_types(labels),
    }

    record = {
        "answer_id": f"ragtruth-qa-{response['id']}",
        "official_response_id": response["id"],
        "source_id": source["source_id"],
        "source_group_id": source_group_id(question, passages),
        "split": project_split,
        "official_split": response["split"],
        "question": question,
        "answer": answer,
        "evidence": evidence,
        "generating_model": response.get("model"),
        "official_annotations": official_annotations,
        # Justified by the README statistics check documented in the report; see
        # configs/data_prep.yaml -> annotations.has_hallucination_rule.
        "official_has_hallucination": len(labels) > 0,
        "answer_sha256": sha256_text(answer),
        "evidence_sha256": sha256_json(evidence),
        "pair_sha256": sha256_json({"answer": answer, "evidence": evidence}),
        "answer_char_count": len(answer),
        "evidence_char_count": sum(len(item["text"]) for item in evidence),
        # Provenance and derived helpers for members B and C.
        "official_task_type": source.get("task_type"),
        "official_source_corpus": source.get("source"),
        "official_passage_offsets": passage_offsets(passages, marker_regex),
    }
    return record


def normalize_refusal_text(text: str) -> str:
    """Comparison form for refusal detection: lowercase, collapsed whitespace, no trailing
    sentence punctuation. Used only to decide eligibility; stored text is never altered."""
    return re.sub(r"\s+", " ", str(text)).strip().lower().rstrip(".!").strip()


def is_pure_refusal(answer: str, refusal_texts: List[str]) -> bool:
    """True if the answer consists of nothing but a refusal (no claim of any kind).

    Answers that refuse AND explain ("The passages do not mention X. Unable to answer...")
    are deliberately NOT pure refusals: they make checkable claims about the evidence.
    """
    targets = {normalize_refusal_text(t) for t in refusal_texts}
    return normalize_refusal_text(answer) in targets


def _count_label_types(labels: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for lb in labels:
        key = str(lb.get("label_type"))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def source_group_id(question: str, passages: str) -> str:
    """Canonical content group used for leakage checks.

    Derived from source *content* rather than from the official source_id, so that the same
    content published under two different source_ids collapses into one group.
    """
    return "grp-" + sha256_json({"question": question, "passages": passages})[:16]


def render_evidence_for_review(record: Dict[str, Any]) -> str:
    """Human-readable evidence rendering for the annotation CSV.

    Presentation only. The canonical text lives in the JSONL files; this inserts visible
    document separators at the official passage boundaries so annotators can see where one
    retrieved passage ends and the next begins.
    """
    parts: List[str] = []
    for item in record["evidence"]:
        text = item["text"]
        offsets = record.get("official_passage_offsets") or []
        if not offsets:
            parts.append(text)
            continue
        preamble = text[: offsets[0]["marker_start"]].strip()
        if preamble:
            parts.append(preamble)
        for seg in offsets:
            body = text[seg["text_start"]: seg["text_end"]].strip()
            parts.append(f"===== passage {seg['index']} =====\n{body}")
    return "\n\n".join(parts)


def iter_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)
