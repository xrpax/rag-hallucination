"""Tests for member C's contradictory condition helpers (src/contradictory_common.py)."""

import copy
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from common import load_config, resolve, sha256_text  # noqa: E402
from contradictory_common import (build_record, check_generation, load_alignment,  # noqa: E402
                                  load_base, outside_span_text, stratum)

CFG = load_config(resolve("configs/contradictory.yaml"))
BASE = load_base(CFG)
ALIGN = load_alignment(CFG)


def pick(pred):
    return next(r for r in BASE.values() if pred(r))


def filler(n):
    words = ("Officials reported that the figure was revised after a later review of "
             "records kept by the regional office during that period").split()
    return " ".join(words[i % len(words)] for i in range(n))


class ContradictoryHelpers(unittest.TestCase):
    def setUp(self):
        self.base = pick(lambda r: not r["official_has_hallucination"]
                         and stratum(r, CFG) == "clean")
        self.align = ALIGN[self.base["source_group_id"]]
        claim = self.base["answer"].split(".")[0].strip()
        self.gen = {
            "answer_id": self.base["answer_id"], "target_claim": claim,
            "supporting_passage_index": 1, "contradiction_type": "numeric",
            "contradicted_fact": "x -> y", "added_text": filler(self.align["target_words"]),
        }

    def test_alignment_covers_every_source(self):
        self.assertEqual({r["source_group_id"] for r in BASE.values()}, set(ALIGN))

    def test_valid_generation_passes_and_builds(self):
        problems, derived = check_generation(self.gen, self.base, self.align, CFG)
        self.assertEqual(problems, [])
        rec = build_record(self.gen, self.base, self.align, derived, CFG)
        self.assertEqual(rec["answer"], self.base["answer"])
        self.assertEqual(sha256_text(rec["answer"]), self.base["answer_sha256"])
        self.assertEqual(rec["condition"], "contradictory")
        self.assertEqual(rec["perturbation"]["target_claim"], self.gen["target_claim"])
        self.assertEqual(rec["perturbation"]["insert_position"], self.align["insert_position"])
        self.assertEqual(rec["base_pair_sha256"], self.base["pair_sha256"])
        self.assertEqual(len(rec["official_passage_offsets"]),
                         len(self.base["official_passage_offsets"]) + 1)

    def test_claim_must_be_exact_substring(self):
        g = dict(self.gen, target_claim=self.gen["target_claim"] + " (edited)")
        problems, _ = check_generation(g, self.base, self.align, CFG)
        self.assertTrue(any("substring" in p for p in problems))

    def test_claim_inside_hallucination_span_rejected(self):
        h = pick(lambda r: r["official_annotations"]["labels"])
        lab = h["official_annotations"]["labels"][0]
        g = dict(self.gen, answer_id=h["answer_id"],
                 target_claim=h["answer"][lab["start"]:lab["end"]],
                 added_text=filler(ALIGN[h["source_group_id"]]["target_words"]))
        problems, _ = check_generation(g, h, ALIGN[h["source_group_id"]], CFG)
        self.assertTrue(any("hallucination span" in p for p in problems))

    def test_target_in_span_flag(self):
        h = pick(lambda r: r["official_annotations"]["labels"])
        lab = h["official_annotations"]["labels"][0]
        a = ALIGN[h["source_group_id"]]
        g = dict(self.gen, answer_id=h["answer_id"], target_in_span=True,
                 target_claim=h["answer"][lab["start"]:lab["end"]],
                 added_text=filler(a["target_words"]))
        problems, derived = check_generation(g, h, a, CFG)
        self.assertFalse(any("span" in p for p in problems), problems)
        if not problems:
            rec = build_record(g, h, a, derived, CFG)
            self.assertTrue(rec["perturbation"]["target_in_span"])
        g2 = dict(self.gen, target_in_span=True)   # clean answer: no span to be inside
        problems, _ = check_generation(g2, self.base, self.align, CFG)
        self.assertTrue(any("target_in_span" in p for p in problems))

    def test_length_band_enforced(self):
        g = dict(self.gen, added_text=filler(self.align["target_words"] * 2))
        problems, _ = check_generation(g, self.base, self.align, CFG)
        self.assertTrue(any("length" in p for p in problems))

    def test_forbidden_phrase_and_marker_rejected(self):
        n = self.align["target_words"]
        g = dict(self.gen, added_text="Contrary to " + filler(n - 2))
        self.assertTrue(any("forbidden" in p for p in
                            check_generation(g, self.base, self.align, CFG)[0]))
        g = dict(self.gen, added_text="passage 2: " + filler(n - 2))
        self.assertTrue(any("marker" in p for p in
                            check_generation(g, self.base, self.align, CFG)[0]))

    def test_near_copy_of_original_rejected(self):
        body = self.base["evidence"][0]["text"]
        o = self.base["official_passage_offsets"][0]
        g = dict(self.gen, added_text=body[o["text_start"]:o["text_end"]].strip())
        problems, _ = check_generation(g, self.base, self.align, CFG)
        self.assertTrue(any("near-copy" in p or "length" in p for p in problems))

    def test_meta_evidence_needs_refusal_or_evidence_claim(self):
        import re
        pat = CFG["meta_evidence_claim_pattern"]
        b = pick(lambda r: stratum(r, CFG) == "clean"
                 and not re.search(pat, r["answer"].split(".")[0]))
        a = ALIGN[b["source_group_id"]]
        g = dict(self.gen, answer_id=b["answer_id"], contradiction_type="meta_evidence",
                 target_claim=b["answer"].split(".")[0].strip(),
                 added_text=filler(a["target_words"]))
        problems, _ = check_generation(g, b, a, CFG)
        self.assertTrue(any("meta_evidence" in p for p in problems))
        b2 = pick(lambda r: stratum(r, CFG) != "refuse_explain" and re.search(
            r"the (given|provided) passages do not", r["answer"], re.I)
            and not r["official_annotations"]["labels"])
        m = re.search(r"[^.\n]*the (given|provided) passages do not[^.\n]*", b2["answer"], re.I)
        a2 = ALIGN[b2["source_group_id"]]
        g2 = dict(g, answer_id=b2["answer_id"], target_claim=m.group().strip(),
                  added_text=filler(a2["target_words"]))
        problems, _ = check_generation(g2, b2, a2, CFG)
        self.assertFalse(any("meta_evidence" in p for p in problems), problems)

    def test_outside_span_text_blanks_spans_only(self):
        h = pick(lambda r: r["official_annotations"]["labels"])
        out = outside_span_text(h)
        self.assertEqual(len(out), len(h["answer"]))
        for lab in h["official_annotations"]["labels"]:
            self.assertEqual(out[lab["start"]:lab["end"]].strip(), "")

    def test_base_not_mutated(self):
        before = copy.deepcopy(self.base)
        problems, derived = check_generation(self.gen, self.base, self.align, CFG)
        build_record(self.gen, self.base, self.align, derived, CFG)
        self.assertEqual(before, self.base)


if __name__ == "__main__":
    unittest.main()
