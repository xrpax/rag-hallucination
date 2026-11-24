"""Shared helpers for stage 2 (three levels of irrelevant evidence).

Used by irrelevant_candidates.py and irrelevant_build.py so that text handling, variant
construction and the annotation file formats cannot drift apart.

Annotation files per round NN (data/review/irrelevant/):
  round_NN_tasks.jsonl      written by the pipeline; one blind task per candidate
  round_NN_ai_labels.jsonl  written by Codex (GPT-6.1 sol); one label per task
  round_NN_check.xlsx       written by the pipeline from the AI labels; a person marks each
                            AI label ok, or wrong + corrected_relation
  round_NN_manual.xlsx      manual round (no AI): every remaining candidate of each open
                            item, which a person labels directly
"""

from __future__ import annotations

import collections
import glob
import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from common import passage_offsets, read_jsonl, resolve, sha256_json, sha256_text

LEVELS = ("random", "topical")

STOPWORDS = frozenset("""
the a an and or of to in on for with is are was were be been being by as at from that this
it its which what who whom whose how when where why can do does did not no yes you your
we our they their them he she his her him i me my about into than then there these those
also has have had will would should could may might more most other some such only over
under after before between out up down so if but all any each per via use used using one
two new get got make made many much very just like well
""".split())

MARKER_LINE = re.compile(r"(?im)^\s*passage\s*\d+\s*:")


def content_words(text: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) >= 3 and w not in STOPWORDS}


def normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def jaccard(a: Set[str], b: Set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def passage_bodies(record: Dict[str, Any]) -> List[str]:
    """Body of each official passage: marker excluded, trailing separator included."""
    text = record["evidence"][0]["text"]
    return [text[o["text_start"]:o["text_end"]] for o in record["official_passage_offsets"]]


def as_body(passage_text: str) -> str:
    """An MS MARCO passage formatted like a RAGTruth passage body."""
    return passage_text.strip() + "\n\n"


def review_id(level: str, group_id: str, source: str) -> str:
    """Opaque, deterministic ID: reveals neither the level nor the rank to reviewers."""
    return "rv-" + hashlib.sha256(f"{level}|{group_id}|{source}".encode()).hexdigest()[:10]


# --------------------------------------------------------------------------------------
# Base records grouped by source
# --------------------------------------------------------------------------------------

def load_groups(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Base records grouped by source_group_id (the review unit), in a stable order."""
    groups: Dict[str, Dict[str, Any]] = collections.OrderedDict()
    for split in ("dev", "test"):
        for r in read_jsonl(resolve(cfg["base"][split])):
            g = groups.setdefault(r["source_group_id"], {
                "source_group_id": r["source_group_id"], "source_id": r["source_id"],
                "split": split, "question": r["question"], "base": r,
                "bodies": passage_bodies(r), "answers": [], "answer_ids": [],
            })
            g["answers"].append(r["answer"])
            g["answer_ids"].append(r["answer_id"])
    return groups


def render_passages_for_review(bodies: List[str]) -> str:
    return "\n\n".join(f"[passage {i}] {b.strip()}" for i, b in enumerate(bodies, 1))


# --------------------------------------------------------------------------------------
# Variant construction (contract: configs/variants.yaml, docs/variant_contract.md)
# --------------------------------------------------------------------------------------

def make_variant(base: Dict[str, Any], condition: str, added_body: str, position: int,
                 source_of_added_text: str, marker_regex: str, seed: int,
                 extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Insert one passage at 1-based `position`, renumber markers, keep everything else.

    The answer and every original passage body are untouched. The evidence keeps the base
    shape (one item holding the full passages string), so detectors see the same
    structure in every condition and only the content differs.
    """
    bodies = passage_bodies(base)
    if not 1 <= position <= len(bodies) + 1:
        raise ValueError(f"{base['answer_id']}: insert position {position} out of range")
    if MARKER_LINE.search(added_body):
        raise ValueError(f"{base['answer_id']}: added passage contains a passage marker")
    new_bodies = bodies[:position - 1] + [added_body] + bodies[position - 1:]
    text = "".join(f"passage {i}:{b}" for i, b in enumerate(new_bodies, 1))
    offsets = passage_offsets(text, marker_regex)
    if len(offsets) != len(new_bodies):
        raise ValueError(f"{base['answer_id']}: passage boundaries not recoverable")

    answer = base["answer"]
    if sha256_text(answer) != base["answer_sha256"]:
        raise ValueError(f"{base['answer_id']}: base answer hash mismatch")
    evidence = [{"evidence_id": base["evidence"][0]["evidence_id"], "text": text}]

    out = dict(base)
    out.update({
        "condition": condition,
        "evidence": evidence,
        "evidence_sha256": sha256_json(evidence),
        "pair_sha256": sha256_json({"answer": answer, "evidence": evidence}),
        "base_pair_sha256": base["pair_sha256"],
        "evidence_char_count": len(text),
        "official_passage_offsets": offsets,
        "human_label": None,
        "annotation_status": "pending",
        "perturbation": {
            "added_text": added_body,
            "removed_text": None,
            "insert_position": position,
            "source_of_added_text": source_of_added_text,
            "target_claim": None,
            "seed": seed,
            "markers_renumbered": True,
            "added_length_ratio": round(len(added_body) / len(base["evidence"][0]["text"]), 4),
            **(extra or {}),
        },
    })
    return out


# --------------------------------------------------------------------------------------
# Annotation files
# --------------------------------------------------------------------------------------

def task_record(rid: str, split: str, question: str, bodies: List[str],
                candidate_text: str) -> Dict[str, Any]:
    """One blind annotation task: no level, rank or donor query."""
    return {"review_id": rid, "split": split, "question": question,
            "original_passages": [b.strip() for b in bodies],
            "candidate_passage": candidate_text.strip()}


def write_tasks(path: str, tasks: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")


def round_files(review_dir: str) -> Dict[int, Dict[str, str]]:
    """{round: {"tasks"|"ai"|"check"|"manual": path}} for files that exist."""
    found: Dict[int, Dict[str, str]] = collections.defaultdict(dict)
    pat = re.compile(r"round_(\d+)_(tasks\.jsonl|ai_labels\.jsonl|check\.xlsx|manual\.xlsx)$")
    for p in glob.glob(os.path.join(review_dir, "round_*")):
        m = pat.search(os.path.basename(p))
        if m:
            kind = {"tasks.jsonl": "tasks", "ai_labels.jsonl": "ai",
                    "check.xlsx": "check", "manual.xlsx": "manual"}[m.group(2)]
            found[int(m.group(1))][kind] = p
    return dict(sorted(found.items()))


def round_path(review_dir: str, n: int, kind: str) -> str:
    name = {"tasks": "tasks.jsonl", "ai": "ai_labels.jsonl", "check": "check.xlsx",
            "manual": "manual.xlsx"}[kind]
    return os.path.join(review_dir, f"round_{n:02d}_{name}")


CHECK_COLUMNS = [
    ("review_id", 14), ("split", 7), ("question", 30), ("original_passages", 60),
    ("candidate_passage", 55), ("ai_relation", 18), ("ai_rationale", 40),
    ("human_check", 12), ("corrected_relation", 20), ("checker", 10), ("notes", 28),
]
HUMAN_COLUMNS = ("human_check", "corrected_relation", "checker", "notes")

# Manual round: a person labels candidates directly, going down each question's list.
MANUAL_COLUMNS = [
    ("review_id", 14), ("split", 7), ("question", 30), ("original_passages", 60),
    ("candidate_rank", 9), ("candidate_passage", 55),
    ("ai_relation", 16), ("relation", 20), ("labeller", 10), ("notes", 28),
]
MANUAL_HUMAN_COLUMNS = ("relation", "labeller", "notes")


def write_workbook(path: str, columns: List[Tuple[str, int]], rows: List[Dict[str, Any]],
                   dropdowns: Dict[str, List[str]], title: str,
                   instructions: List[str], legend: Dict[str, str],
                   highlight: Tuple[str, ...] = ()) -> None:
    """Check workbook: one data sheet with drop-downs, plus an instructions sheet. Plain
    values only, so it opens in Excel, Numbers or Google Sheets."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "check"
    names = [c for c, _ in columns]
    ws.append(names)
    for row in rows:
        ws.append([row.get(c, "") for c in names])
    for i, (_, width) in enumerate(columns, 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = width
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDDDDD")
    wrap = Alignment(wrap_text=True, vertical="top")
    for r in ws.iter_rows(min_row=2):
        for cell in r:
            cell.alignment = wrap
    ws.freeze_panes = "C2"
    for col, values in dropdowns.items():
        letter = ws.cell(1, names.index(col) + 1).column_letter
        dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"',
                            allow_blank=True, showErrorMessage=True,
                            errorTitle="Unknown value", error="Pick a value from the list.")
        ws.add_data_validation(dv)
        if rows:
            dv.add(f"{letter}2:{letter}{len(rows) + 1}")
    for col in highlight:
        idx = names.index(col) + 1
        for r in range(2, len(rows) + 2):
            ws.cell(r, idx).fill = PatternFill("solid", fgColor="FFF5CC")

    info = wb.create_sheet("instructions")
    info.column_dimensions["A"].width = 22
    info.column_dimensions["B"].width = 110
    info.append([title])
    info["A1"].font = Font(bold=True, size=13)
    for line in instructions:
        info.append(["", line])
    info.append([])
    info.append(["label", "meaning"])
    for name, meaning in legend.items():
        info.append([name, meaning])
    for r in info.iter_rows():
        for cell in r:
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb.save(path)


def read_workbook(path: str) -> List[Dict[str, Any]]:
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        # Apple Numbers and Google Sheets may rename the sheet on export
        # (e.g. "check - Table 1"), so find it by its header row, not its name.
        rows = []
        names = (["check"] if "check" in wb.sheetnames else []) + \
            [n for n in wb.sheetnames if n != "check"]
        for name in names:
            candidate = list(wb[name].iter_rows(values_only=True))
            header = [str(h).strip() if h is not None else "" for h in (candidate[0] if candidate else [])]
            if "review_id" in header and ("human_check" in header or "relation" in header):
                rows = candidate
                break
    finally:
        wb.close()  # read-only mode keeps the file open otherwise (locks it on Windows)
    if not rows:
        return []
    header = [str(h).strip() if h is not None else "" for h in rows[0]]
    out = []
    for r in rows[1:]:
        if r is None or all(v in (None, "") for v in r):
            continue
        out.append({h: ("" if v is None else str(v).strip()) for h, v in zip(header, r)})
    return out
