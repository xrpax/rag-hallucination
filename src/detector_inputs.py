"""Shared detector inputs: answer sentences and evidence chunks.

Every detector (TF-IDF, MiniCheck, DeBERTa, HHEM) must build its inputs with this module,
so that sentence boundaries and chunks are identical across pipelines, as the proposal
requires. Settings and versions: configs/detectors.yaml (`segmentation`, `chunking`).

    from detector_inputs import load_records, split_sentences, evidence_chunks
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterator, List, Optional

from common import read_jsonl, resolve

SEGMENTATION_VERSION = "rule-v1"
CHUNKING_VERSION = "passage-v1"

# Tokens after which a period does not end a sentence (compared lower-case, without the dot).
ABBREVIATIONS = frozenset("""
e.g i.e etc vs mr mrs ms dr prof sr jr st mt no approx fig dept inc ltd co corp u.s u.k
a.m p.m jan feb mar apr jun jul aug sep sept oct nov dec min max est
""".split())

_LIST_MARKER = re.compile(r"\s*(\d{1,3}|[A-Za-z]|[ivxlcIVXLC]{1,6})[.)]\s*")
_BOUNDARY = re.compile(r"""[.!?]+["')\]]*(?=\s+["'(\[]?[A-Z0-9])""")


def _ends_with_abbreviation(text: str) -> bool:
    m = re.search(r"(\S+)$", text)
    if not m:
        return False
    tok = m.group(1).lower().rstrip(".!?\"')]").lstrip("(\"'[")
    if tok in ABBREVIATIONS:
        return True
    return len(tok) == 1 and tok.isalpha()          # initials such as "J. K."


def split_sentences(answer: str) -> List[Dict[str, Any]]:
    """Sentences of an answer, with character offsets into the answer text.

    Returns [{"index": 0, "start": s, "end": e, "text": answer[s:e]}, ...], where text is
    an exact slice of the answer (stripped). Nothing is filtered except segments that
    contain no letter or digit.
    """
    out: List[Dict[str, Any]] = []
    for line in re.finditer(r"[^\n]+", answer):
        seg_start = line.start()
        line_text = line.group()
        cuts = []
        for m in _BOUNDARY.finditer(line_text):
            since_cut = line_text[(cuts[-1] if cuts else 0):m.end()]
            if _LIST_MARKER.fullmatch(since_cut):        # "1." / "a)" / "iv." opening an item
                continue
            if not _ends_with_abbreviation(line_text[:m.end()]):
                cuts.append(m.end())
        bounds = [0] + cuts + [len(line_text)]
        for a, b in zip(bounds, bounds[1:]):
            piece = line_text[a:b]
            lead = len(piece) - len(piece.lstrip())
            s, e = seg_start + a + lead, seg_start + a + len(piece.rstrip())
            if e > s and re.search(r"[A-Za-z0-9]", answer[s:e]):
                out.append({"index": len(out), "start": s, "end": e, "text": answer[s:e]})
    return out


def evidence_chunks(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One chunk per official passage, "passage N:" marker removed, whitespace stripped."""
    text = record["evidence"][0]["text"]
    chunks = []
    for o in record["official_passage_offsets"]:
        body = text[o["text_start"]:o["text_end"]].strip()
        chunks.append({"index": o["index"], "text": body})
    return chunks


def load_records(cfg: Dict[str, Any], condition: str, split: str) -> List[Dict[str, Any]]:
    path = os.path.join(cfg["processed_dir"],
                        cfg["file_pattern"].format(condition=condition, split=split))
    return read_jsonl(resolve(path))


def iter_inputs(cfg: Dict[str, Any], conditions: List[str], splits: List[str],
                answer_ids: Optional[set] = None) -> Iterator[Dict[str, Any]]:
    """Yield one dict per (record, condition) with its sentences and chunks."""
    for cond in conditions:
        for split in splits:
            for r in load_records(cfg, cond, split):
                if answer_ids is not None and r["answer_id"] not in answer_ids:
                    continue
                yield {"answer_id": r["answer_id"], "condition": cond, "split": split,
                       "source_id": r["source_id"], "record": r,
                       "sentences": split_sentences(r["answer"]),
                       "chunks": evidence_chunks(r)}
