#!/usr/bin/env python3
"""Tests for the evidence-condition (variant) validator.

The validator's whole value is that it fails when a condition file breaks the contract, so
these tests are mostly about confirming it *rejects* bad input. Each test builds a
synthetic base record and variant in a temp directory — no dependency on the real dataset.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import validate_variants as vv  # noqa: E402
from common import sha256_json, sha256_text  # noqa: E402

PASSAGES = "passage 1:Alpha body text.\n\npassage 2:Beta body text.\n\n"
ADDED = "passage 3:Entirely unrelated material about deep-sea trenches.\n\n"

CFG = {
    "preserved_fields": ["answer_id", "source_id", "source_group_id", "split",
                         "question", "answer"],
    "conditions": {
        "original": {"owner": "A", "evidence_must_change": False, "direction": "none",
                     "requires": []},
        "irrelevant": {"owner": "B", "evidence_must_change": True, "direction": "add",
                       "requires": ["added_text", "insert_position",
                                    "source_of_added_text"]},
        "support_removed": {"owner": "?", "evidence_must_change": True,
                            "direction": "remove", "requires": ["removed_text"]},
    },
    "annotation": {"status_values": ["pending", "annotated", "adjudicated"],
                   "label_options": ["supported", "contradicted", "insufficient",
                                     "conflict"],
                   "unannotated_status": "pending"},
    "length_policy": {"added_ratio_expected_min": 0.25, "added_ratio_expected_max": 2.0},
}


def make_base(answer_id="ragtruth-qa-1", split="dev"):
    answer = "The capital is Vex and the currency is Kral."
    evidence = [{"evidence_id": "s1:passages", "text": PASSAGES}]
    return {
        "answer_id": answer_id, "official_response_id": "1", "source_id": "s1",
        "source_group_id": "grp-aaaa", "split": split, "official_split": "train",
        "question": "What is the capital?", "answer": answer, "evidence": evidence,
        "answer_sha256": sha256_text(answer),
        "evidence_sha256": sha256_json(evidence),
        "pair_sha256": sha256_json({"answer": answer, "evidence": evidence}),
        "official_passage_offsets": [
            {"index": 1, "marker": "passage 1:", "marker_start": 0,
             "text_start": 10, "text_end": 26},
            {"index": 2, "marker": "passage 2:", "marker_start": 26,
             "text_start": 36, "text_end": len(PASSAGES)},
        ],
    }


def make_variant(base, condition="irrelevant"):
    ev = [{"evidence_id": "s1:passages", "text": PASSAGES},
          {"evidence_id": "s1:added", "text": ADDED}]
    return {
        "answer_id": base["answer_id"], "source_id": base["source_id"],
        "source_group_id": base["source_group_id"], "split": base["split"],
        "question": base["question"], "answer": base["answer"],
        "answer_sha256": base["answer_sha256"], "condition": condition,
        "evidence": ev, "evidence_sha256": sha256_json(ev),
        "base_pair_sha256": base["pair_sha256"],
        "human_label": None, "annotation_status": "pending",
        "perturbation": {"added_text": ADDED, "removed_text": None,
                         "insert_position": 3, "source_of_added_text": "MARCO:other",
                         "seed": 42},
    }


def run(variant_records, base_records, condition="irrelevant", split="dev"):
    """Validate records in a temp file; returns (n_failures, captured_output)."""
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, f"{condition}_{split}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for r in variant_records:
                fh.write(json.dumps(r) + "\n")
        rep = vv.Report()
        base_by_id = {b["answer_id"]: b for b in base_records}
        buf = io.StringIO()
        with redirect_stdout(buf):
            vv.validate_one(path, condition, split, base_by_id, CFG, rep)
        return len(rep.failures), buf.getvalue()


class TestAcceptsValidInput(unittest.TestCase):
    def test_well_formed_variant_passes(self):
        b = make_base()
        fails, _ = run([make_variant(b)], [b])
        self.assertEqual(fails, 0)

    def test_insertion_between_passages_is_allowed(self):
        """Inserting *between* original passages must pass — content is still intact."""
        b = make_base()
        v = make_variant(b)
        head = PASSAGES[:26]   # passage 1
        tail = PASSAGES[26:]   # passage 2
        v["evidence"] = [{"evidence_id": "s1:p1", "text": head},
                         {"evidence_id": "s1:added", "text": ADDED},
                         {"evidence_id": "s1:p2", "text": tail}]
        v["evidence_sha256"] = sha256_json(v["evidence"])
        fails, out = run([v], [b])
        self.assertEqual(fails, 0, out)

    def test_original_condition_requires_unchanged_evidence(self):
        b = make_base()
        v = make_variant(b, condition="original")
        v["evidence"] = b["evidence"]
        v["evidence_sha256"] = b["evidence_sha256"]
        v["perturbation"] = {}
        fails, out = run([v], [b], condition="original")
        self.assertEqual(fails, 0, out)

    def test_annotated_record_with_valid_label_passes(self):
        b = make_base()
        v = make_variant(b)
        v["annotation_status"] = "annotated"
        v["human_label"] = "supported"
        fails, out = run([v], [b])
        self.assertEqual(fails, 0, out)


class TestRejectsAnswerTampering(unittest.TestCase):
    """The rule the entire experimental design rests on."""

    def test_modified_answer_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["answer"] = v["answer"].replace("Vex", "Zenn")
        fails, out = run([v], [b])
        self.assertGreaterEqual(fails, 1)
        self.assertIn("ANSWER TEXT UNMODIFIED", out)

    def test_modified_answer_caught_even_if_hash_updated_to_match(self):
        """Recomputing the hash over the edited answer must not launder the change."""
        b = make_base()
        v = make_variant(b)
        v["answer"] = v["answer"] + " Extra sentence."
        v["answer_sha256"] = sha256_text(v["answer"])
        fails, out = run([v], [b])
        self.assertIn("ANSWER TEXT UNMODIFIED", out)
        self.assertGreaterEqual(fails, 1)

    def test_whitespace_only_answer_change_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["answer"] = v["answer"] + " "
        fails, out = run([v], [b])
        self.assertIn("ANSWER TEXT UNMODIFIED", out)


class TestRejectsBrokenEvidence(unittest.TestCase):
    def test_deleted_original_content_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["evidence"] = [{"evidence_id": "s1:passages", "text": PASSAGES[30:]},
                         {"evidence_id": "s1:added", "text": ADDED}]
        v["evidence_sha256"] = sha256_json(v["evidence"])
        fails, out = run([v], [b])
        self.assertIn("all original passages still present", out)

    def test_unperturbed_record_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["evidence"] = [{"evidence_id": "s1:passages", "text": PASSAGES}]
        v["evidence_sha256"] = sha256_json(v["evidence"])
        fails, out = run([v], [b])
        self.assertIn("evidence actually differs", out)

    def test_added_text_not_actually_present_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["perturbation"]["added_text"] = "text that was never inserted"
        fails, out = run([v], [b])
        self.assertIn("added_text actually appears", out)

    def test_stale_evidence_hash_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["evidence_sha256"] = sha256_json(b["evidence"])
        fails, out = run([v], [b])
        self.assertIn("evidence_sha256 recomputes", out)

    def test_answer_used_as_evidence_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["evidence"] = [{"evidence_id": "s1:passages", "text": PASSAGES},
                         {"evidence_id": "s1:bad", "text": b["answer"]}]
        v["evidence_sha256"] = sha256_json(v["evidence"])
        fails, out = run([v], [b])
        self.assertIn("never used as its own evidence", out)

    def test_empty_evidence_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["evidence"] = []
        fails, out = run([v], [b])
        self.assertIn("evidence well-formed", out)


class TestRejectsMetadataProblems(unittest.TestCase):
    def test_missing_required_metadata_is_caught(self):
        b = make_base()
        v = make_variant(b)
        del v["perturbation"]["source_of_added_text"]
        fails, out = run([v], [b])
        self.assertIn("perturbation metadata present", out)

    def test_blank_required_metadata_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["perturbation"]["added_text"] = "   "
        fails, out = run([v], [b])
        self.assertIn("perturbation metadata present", out)

    def test_filler_drawn_from_own_source_is_caught(self):
        """Self-contamination: 'irrelevant' material taken from the item's own source."""
        b = make_base()
        v = make_variant(b)
        v["perturbation"]["source_of_added_text"] = b["source_id"]
        fails, out = run([v], [b])
        self.assertIn("not drawn from the item's own source", out)

    def test_broken_link_to_base_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["base_pair_sha256"] = "0" * 64
        fails, out = run([v], [b])
        self.assertIn("base_pair_sha256 links back", out)

    def test_wrong_condition_label_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["condition"] = "contradictory"
        fails, out = run([v], [b])
        self.assertIn('condition field is "irrelevant"', out)

    def test_changed_preserved_field_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["question"] = "a different question"
        fails, out = run([v], [b])
        self.assertIn("preserved fields unchanged", out)


class TestRejectsAnnotationInconsistency(unittest.TestCase):
    def test_label_set_while_pending_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["human_label"] = "supported"
        fails, out = run([v], [b])
        self.assertIn("annotation fields internally consistent", out)

    def test_invalid_label_value_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["annotation_status"] = "annotated"
        v["human_label"] = "probably fine"
        fails, out = run([v], [b])
        self.assertIn("annotation fields internally consistent", out)


class TestCoverage(unittest.TestCase):
    def test_missing_record_is_caught(self):
        b1, b2 = make_base("ragtruth-qa-1"), make_base("ragtruth-qa-2")
        fails, out = run([make_variant(b1)], [b1, b2])
        self.assertIn("base records are covered", out)

    def test_duplicate_record_is_caught(self):
        b = make_base()
        v = make_variant(b)
        fails, out = run([v, dict(v)], [b])
        self.assertIn("no duplicate answer_id", out)

    def test_unknown_answer_id_is_caught(self):
        b = make_base()
        v = make_variant(b)
        v["answer_id"] = "ragtruth-qa-does-not-exist"
        fails, out = run([v], [b])
        self.assertIn("exists in the base dataset", out)

    def test_record_from_other_split_is_caught(self):
        b = make_base(split="dev")
        v = make_variant(b)
        v["split"] = "test"
        fails, out = run([v], [b])
        self.assertIn('split field is "dev"', out)


class TestRemovalCondition(unittest.TestCase):
    def test_valid_removal_passes(self):
        b = make_base()
        v = make_variant(b, condition="support_removed")
        kept = PASSAGES[:26]
        v["evidence"] = [{"evidence_id": "s1:passages", "text": kept}]
        v["evidence_sha256"] = sha256_json(v["evidence"])
        v["perturbation"] = {"added_text": None, "removed_text": PASSAGES[26:],
                             "seed": 42}
        fails, out = run([v], [b], condition="support_removed")
        self.assertEqual(fails, 0, out)

    def test_text_claimed_removed_but_still_present_is_caught(self):
        b = make_base()
        v = make_variant(b, condition="support_removed")
        v["evidence"] = [{"evidence_id": "s1:passages", "text": PASSAGES}]
        v["evidence_sha256"] = sha256_json(v["evidence"])
        v["perturbation"] = {"removed_text": "passage 2:Beta body text.", "seed": 42}
        fails, out = run([v], [b], condition="support_removed")
        self.assertIn("removed_text is absent", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
