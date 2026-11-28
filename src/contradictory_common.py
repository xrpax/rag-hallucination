"""Shared helpers for member C's contradictory-evidence condition.

One record per answer: a generated passage that conflicts with one claim of that answer
(the target claim) is inserted into the original evidence. Insert slot and target length
are aligned with member B's irrelevant files for the same source, and the record is built
with B's `make_variant`, so the additive conditions share position, format and length
control and differ only in what the inserted passage says.

Rules live in configs/contradictory.yaml; design notes in docs/contradictory.md.
"""

from __future__ import annotations

import collections
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from common import read_jsonl, resolve
from irrelevant_common import (MARKER_LINE, as_body, content_words, jaccard, make_variant,
                               passage_bodies)

CONDITION = "contradictory"

GENERATION_FIELDS = ("answer_id", "target_claim", "supporting_passage_index",
                     "contradiction_type", "contradicted_fact", "added_text")


def word_count(text: str) -> int:
    return len(str(text).split())


# --------------------------------------------------------------------------------------
# Base records and alignment with member B
# --------------------------------------------------------------------------------------

def load_base(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = collections.OrderedDict()
    for split in ("dev", "test"):
        for r in read_jsonl(resolve(cfg["base"][split])):
            out[r["answer_id"]] = r
    return out


def load_alignment(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per source_group_id: B's insert position and the word counts of B's passages.

    Fails loudly if B's levels disagree on the slot for a source, since the whole point
    is that every additive condition uses the same slot.
    """
    align: Dict[str, Dict[str, Any]] = {}
    for split, paths in cfg["align_with"].items():
        for path in paths:
            for r in read_jsonl(resolve(path)):
                p = r["perturbation"]
                a = align.setdefault(r["source_group_id"], {
                    "insert_position": p["insert_position"], "b_words": {}})
                if a["insert_position"] != p["insert_position"]:
                    raise ValueError(f"{r['source_group_id']}: member B's levels use "
                                     f"different insert positions")
                a["b_words"][r["condition"]] = word_count(p["added_text"])
    for a in align.values():
        a["target_words"] = round(sum(a["b_words"].values()) / len(a["b_words"]))
    return align


def length_band(cfg: Dict[str, Any], target_words: int) -> Tuple[int, int]:
    lo = int(round(target_words * cfg["length"]["min_ratio"]))
    hi = int(round(target_words * cfg["length"]["max_ratio"]))
    return lo, hi


# --------------------------------------------------------------------------------------
# Answer structure: official hallucination spans and strata
# --------------------------------------------------------------------------------------

def hallucination_spans(record: Dict[str, Any]) -> List[Tuple[int, int]]:
    return sorted((int(l["start"]), int(l["end"]))
                  for l in record["official_annotations"]["labels"])


def is_refuse_explain(record: Dict[str, Any], cfg: Dict[str, Any]) -> bool:
    return re.search(cfg["refusal_pattern"], record["answer"], re.I) is not None


def stratum(record: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    if is_refuse_explain(record, cfg):
        return "refuse_explain"
    return "hallucinated" if record["official_has_hallucination"] else "clean"


def outside_span_text(record: Dict[str, Any]) -> str:
    """The answer with every official hallucination span blanked out."""
    chars = list(record["answer"])
    for s, e in hallucination_spans(record):
        for i in range(max(s, 0), min(e, len(chars))):
            chars[i] = " "
    return "".join(chars)


def sentence_spans(text: str) -> List[Tuple[int, int]]:
    """Coarse sentence boundaries (also splits on newlines, so bullet items count)."""
    out = []
    for m in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", text):
        if m.group().strip():
            out.append((m.start(), m.end()))
    return out


def render_answer_with_spans(record: Dict[str, Any]) -> str:
    """Answer text with official hallucination spans wrapped in [[H: ... ]]."""
    a = record["answer"]
    out, pos = [], 0
    for s, e in hallucination_spans(record):
        if s < pos:          # overlapping spans: keep the earlier wrap
            continue
        out.append(a[pos:s])
        out.append("[[H: " + a[s:e] + "]]")
        pos = e
    out.append(a[pos:])
    return "".join(out)


# --------------------------------------------------------------------------------------
# Automatic checks on one generation
# --------------------------------------------------------------------------------------

def locate_claim(answer: str, claim: str) -> Optional[Tuple[int, int]]:
    i = answer.find(claim)
    return None if i < 0 else (i, i + len(claim))


def check_generation(gen: Dict[str, Any], base: Dict[str, Any], align: Dict[str, Any],
                     cfg: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    """Return (problems, derived) for one generated passage. Empty problems = passes.

    These checks are structural. Whether the passage really conflicts with the target
    claim is a semantic judgement left to annotation (AI first pass, then a person).
    """
    problems: List[str] = []
    derived: Dict[str, Any] = {}

    for f in GENERATION_FIELDS:
        if f not in gen:
            problems.append(f"missing field {f}")
    if problems:
        return problems, derived

    answer = base["answer"]
    claim = gen["target_claim"]
    loc = locate_claim(answer, claim) if isinstance(claim, str) and claim.strip() else None
    if loc is None:
        problems.append("target_claim is not an exact substring of the answer")
    else:
        derived["target_claim_span"] = list(loc)
        if answer.count(claim) > 1:
            problems.append("target_claim occurs more than once in the answer")
        in_span = any(s < loc[1] and e > loc[0] for s, e in hallucination_spans(base))
        if gen.get("target_in_span") is True:
            # Fallback agreed 2026-11-25 for answers with no usable claim outside the
            # spans: the target may lie inside one, and the flag must be honest.
            if not in_span:
                problems.append("target_in_span is set but the target is outside every span")
        elif in_span:
            problems.append("target_claim overlaps an official hallucination span")
        sents = sentence_spans(answer)
        derived["target_sentence_index"] = next(
            (i for i, (s, e) in enumerate(sents) if s <= loc[0] < e), None)

    spi = gen["supporting_passage_index"]
    n_orig = len(base["official_passage_offsets"])
    if spi is not None and not (isinstance(spi, int) and 1 <= spi <= n_orig):
        problems.append(f"supporting_passage_index must be 1..{n_orig} or null")

    if gen["contradiction_type"] not in cfg["contradiction_types"]:
        problems.append(f"unknown contradiction_type {gen['contradiction_type']!r}")
    if gen["contradiction_type"] == "meta_evidence" and stratum(base, cfg) != "refuse_explain" \
            and not re.search(cfg["meta_evidence_claim_pattern"], str(claim or "")):
        problems.append("meta_evidence is only for refuse-and-explain answers or for a "
                        "target claim about the evidence")

    text = str(gen["added_text"]).strip()
    words = word_count(text)
    lo, hi = length_band(cfg, align["target_words"])
    derived.update({"added_words": words, "target_words": align["target_words"],
                    "length_band": [lo, hi]})
    if not lo <= words <= hi:
        problems.append(f"length {words} words outside [{lo}, {hi}]")
    if MARKER_LINE.search(text):
        problems.append("contains a passage marker")
    low = text.lower()
    hits = [p for p in cfg["forbidden_phrases"] if p in low]
    if hits:
        problems.append(f"forbidden phrase(s): {hits}")

    cw = content_words(text)
    jac = max(jaccard(cw, content_words(b)) for b in passage_bodies(base))
    derived["max_jaccard_with_original"] = round(jac, 4)
    if jac >= cfg["max_jaccard_with_original"]:
        problems.append(f"near-copy of an original passage (Jaccard {jac:.2f})")

    # Reported for analysis, not a rule: lexical closeness of the passage to the answer
    # and to the target claim. TF-IDF scores similarity, so a contradictory passage that
    # reuses the claim's words is expected to LOWER its risk score.
    claim_cw = content_words(claim) if isinstance(claim, str) else set()
    derived["answer_lexical_overlap"] = round(jaccard(cw, content_words(answer)), 4)
    derived["claim_word_coverage"] = round(len(cw & claim_cw) / len(claim_cw), 4) \
        if claim_cw else None
    return problems, derived


def build_record(gen: Dict[str, Any], base: Dict[str, Any], align: Dict[str, Any],
                 derived: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Condition record via member B's make_variant, plus contradictory metadata."""
    extra = {
        "target_claim": gen["target_claim"],
        "target_claim_span": derived.get("target_claim_span"),
        "target_sentence_index": derived.get("target_sentence_index"),
        "supporting_passage_index": gen["supporting_passage_index"],
        "contradiction_type": gen["contradiction_type"],
        "contradicted_fact": gen["contradicted_fact"],
        "answer_stratum": stratum(base, cfg),
        "added_words": derived["added_words"],
        "target_words": derived["target_words"],
        "max_jaccard_with_original": derived["max_jaccard_with_original"],
        "answer_lexical_overlap": derived["answer_lexical_overlap"],
        "claim_word_coverage": derived["claim_word_coverage"],
        "generator": gen.get("generator") or cfg["generator"],
        "generation_notes": gen.get("notes"),
        "review_relation": gen.get("review_relation"),
        "target_in_span": gen.get("target_in_span") is True,
    }
    return make_variant(base, CONDITION, as_body(gen["added_text"]),
                        align["insert_position"],
                        f"generated:{gen.get('generator') or cfg['generator']}",
                        cfg["passage_marker_regex"], cfg["seed"], extra=extra)
