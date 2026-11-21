#!/usr/bin/env python3
"""Tests for the base-dataset preparation step.

Focus, per the stage-1 contract: source isolation, deterministic selection, and exact text
preservation. Synthetic fixtures keep these fast and independent of the 36 MB raw corpus;
a final group of checks runs against the real produced outputs when they exist.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from common import (  # noqa: E402
    build_record, canonical_json, is_pure_refusal, natural_sort_key, passage_offsets,
    render_evidence_for_review, sha256_json, sha256_text, source_group_id,
)
from prepare_base_data import (  # noqa: E402
    build_pools, official_class, sample_pool, sample_stratified, to_original_condition,
)

REFUSALS = ["Unable to answer based on given passages.",
            "I am unable to answer the question based on the given passages."]
SPAN = [{"start": 0, "end": 3, "text": "ans", "label_type": "Evident Conflict"}]

MARKER = r'(?im)^passage\s*(\d+)\s*:'


def make_source(sid, question="q?", passages=None, task="QA"):
    if passages is None:
        passages = f"passage 1:alpha {sid}\n\npassage 2:beta {sid}\n\n"
    return {"source_id": sid, "task_type": task, "source": "MARCO",
            "source_info": {"question": question, "passages": passages},
            "prompt": "instructions ...\n" + passages}


def make_response(rid, sid, split="train", response=None, labels=None, model="gpt-4-0613"):
    return {"id": rid, "source_id": sid, "model": model, "temperature": 0.7,
            "labels": labels if labels is not None else [], "split": split,
            "quality": "good", "response": response or f"answer {rid}"}


BASE_CFG = {
    "scope": {"task_type": "QA"},
    "split_mapping": {"train": "dev", "test": "test"},
    "eligibility": {"require_nonempty_answer": True, "require_nonempty_evidence": True,
                    "require_source_link": True, "require_known_split": True,
                    "require_question": True},
    "leakage": {"group_on": ["question", "passages"], "forbid_group_across_splits": True,
                "exclude_cross_split_groups": True},
}


class TestSourceIsolation(unittest.TestCase):
    def test_official_splits_are_kept_separate(self):
        sources = [make_source(str(i)) for i in range(10)]
        responses = ([make_response(f"1{i}", str(i), "train") for i in range(5)] +
                     [make_response(f"2{i}", str(i), "test") for i in range(5, 10)])
        pools, _, stats = build_pools(BASE_CFG, responses, sources)
        self.assertEqual(len(pools["dev"]), 5)
        self.assertEqual(len(pools["test"]), 5)
        dev_sources = {r["source_id"] for r in pools["dev"]}
        test_sources = {r["source_id"] for r in pools["test"]}
        self.assertEqual(dev_sources & test_sources, set())

    def test_identical_content_under_different_ids_is_one_group(self):
        """Same question+passages under two source_ids must collapse to one group."""
        a = make_source("100", "same?", "passage 1:identical text\n\n")
        b = make_source("200", "same?", "passage 1:identical text\n\n")
        self.assertEqual(
            source_group_id(a["source_info"]["question"], a["source_info"]["passages"]),
            source_group_id(b["source_info"]["question"], b["source_info"]["passages"]),
        )

    def test_cross_split_content_group_is_excluded_from_both_pools(self):
        """Duplicate content straddling train and test is dropped, not silently kept."""
        shared_q, shared_p = "dup?", "passage 1:duplicated body\n\n"
        sources = [make_source("1", shared_q, shared_p),     # appears in train
                   make_source("2", shared_q, shared_p),     # same content, in test
                   make_source("3", "unique?", "passage 1:unique body\n\n")]
        responses = [make_response("11", "1", "train"),
                     make_response("22", "2", "test"),
                     make_response("33", "3", "train")]
        pools, _, stats = build_pools(BASE_CFG, responses, sources)
        self.assertEqual(stats["content_groups_spanning_official_splits"], 1)
        self.assertEqual(stats["exclusions"].get("cross_split_content_group"), 2)
        self.assertEqual([r["id"] for r in pools["dev"]], ["33"])
        self.assertEqual(pools["test"], [])

    def test_non_qa_tasks_excluded(self):
        sources = [make_source("1"), make_source("2", task="Summary")]
        responses = [make_response("11", "1"), make_response("22", "2")]
        pools, qa_sources, stats = build_pools(BASE_CFG, responses, sources)
        self.assertEqual(len(qa_sources), 1)
        self.assertEqual(stats["exclusions"].get("not_target_task_type"), 1)


class TestEligibility(unittest.TestCase):
    def test_empty_answer_and_evidence_excluded(self):
        sources = [make_source("1"), make_source("2", passages="   "),
                   make_source("3", question="  ")]
        responses = [make_response("11", "1", response="   "),
                     make_response("22", "2"), make_response("33", "3"),
                     make_response("44", "1")]
        pools, _, stats = build_pools(BASE_CFG, responses, sources)
        self.assertEqual(stats["exclusions"].get("empty_answer"), 1)
        self.assertEqual(stats["exclusions"].get("empty_evidence"), 1)
        self.assertEqual(stats["exclusions"].get("empty_question"), 1)
        self.assertEqual([r["id"] for r in pools["dev"]], ["44"])

    def test_unresolvable_source_link_excluded(self):
        sources = [make_source("1")]
        responses = [make_response("11", "1"), make_response("99", "does-not-exist")]
        pools, _, stats = build_pools(BASE_CFG, responses, sources)
        self.assertEqual(stats["exclusions"].get("no_source_link"), 1)

    def test_no_length_cutoff_is_applied(self):
        """A very long answer must survive: length is recorded, never filtered."""
        sources = [make_source("1")]
        responses = [make_response("11", "1", response="x" * 50_000)]
        pools, _, _ = build_pools(BASE_CFG, responses, sources)
        self.assertEqual(len(pools["dev"]), 1)

    def test_hallucinated_and_clean_both_eligible(self):
        sources = [make_source("1"), make_source("2")]
        responses = [make_response("11", "1", labels=[]),
                     make_response("22", "2", labels=[{"start": 0, "end": 3, "text": "ans",
                                                       "label_type": "Evident Conflict"}])]
        pools, _, _ = build_pools(BASE_CFG, responses, sources)
        self.assertEqual(len(pools["dev"]), 2)


class TestPureRefusals(unittest.TestCase):
    CFG = dict(BASE_CFG, eligibility=dict(BASE_CFG["eligibility"],
                                          exclude_pure_refusals=True,
                                          pure_refusal_texts=REFUSALS))

    def test_exact_refusal_is_pure(self):
        self.assertTrue(is_pure_refusal("Unable to answer based on given passages.", REFUSALS))

    def test_case_whitespace_and_final_period_ignored(self):
        self.assertTrue(is_pure_refusal("  unable to answer  based on\ngiven passages  ",
                                        REFUSALS))

    def test_refusal_with_explanation_is_not_pure(self):
        """Refuse-and-explain answers make claims about the evidence; they must stay."""
        self.assertFalse(is_pure_refusal(
            "The passages do not mention X. Unable to answer based on given passages.",
            REFUSALS))

    def test_pure_refusals_excluded_and_counted(self):
        sources = [make_source("1"), make_source("2"), make_source("3")]
        responses = [make_response("11", "1", response=REFUSALS[0]),
                     make_response("22", "2", response=REFUSALS[1]),
                     make_response("33", "3", response="Paris. " + REFUSALS[0])]
        pools, _, stats = build_pools(self.CFG, responses, sources)
        self.assertEqual(stats["exclusions"].get("pure_refusal"), 2)
        self.assertEqual([r["id"] for r in pools["dev"]], ["33"])

    def test_rule_off_keeps_refusals(self):
        sources = [make_source("1")]
        responses = [make_response("11", "1", response=REFUSALS[0])]
        pools, _, _ = build_pools(BASE_CFG, responses, sources)
        self.assertEqual(len(pools["dev"]), 1)


class TestStratifiedSelection(unittest.TestCase):
    def setUp(self):
        self.pool = [make_response(str(1000 + i), str(i % 40),
                                   labels=SPAN if i % 4 == 0 else [])
                     for i in range(400)]  # 100 hallucinated, 300 clean

    def test_exact_per_class_counts(self):
        sel = sample_stratified(self.pool, {"hallucinated": 30, "clean": 30}, 42)
        self.assertEqual(len(sel), 60)
        self.assertEqual(sum(official_class(r) == "hallucinated" for r in sel), 30)
        self.assertEqual(len({r["id"] for r in sel}), 60)

    def test_deterministic_and_order_independent(self):
        shuffled = list(self.pool)
        random.Random(7).shuffle(shuffled)
        want = {"hallucinated": 30, "clean": 30}
        a = sample_stratified(self.pool, want, 42)
        b = sample_stratified(shuffled, want, 42)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])

    def test_different_seed_changes_selection(self):
        want = {"hallucinated": 30, "clean": 30}
        self.assertNotEqual({r["id"] for r in sample_stratified(self.pool, want, 42)},
                            {r["id"] for r in sample_stratified(self.pool, want, 43)})

    def test_shortfall_raises_instead_of_shrinking(self):
        with self.assertRaises(ValueError):
            sample_stratified(self.pool, {"hallucinated": 101, "clean": 10}, 42)


class TestDeterministicSelection(unittest.TestCase):
    def setUp(self):
        self.pool = [make_response(str(1000 + i), str(i % 40)) for i in range(400)]

    def test_same_seed_same_selection(self):
        a = sample_pool(self.pool, 50, 42)
        b = sample_pool(self.pool, 50, 42)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])

    def test_selection_independent_of_input_order(self):
        """Shuffling the input must not change which records are chosen."""
        shuffled = list(self.pool)
        random.Random(7).shuffle(shuffled)
        a = sample_pool(self.pool, 50, 42)
        b = sample_pool(shuffled, 50, 42)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])

    def test_different_seed_changes_selection(self):
        a = {r["id"] for r in sample_pool(self.pool, 50, 42)}
        b = {r["id"] for r in sample_pool(self.pool, 50, 43)}
        self.assertNotEqual(a, b)

    def test_sample_without_replacement(self):
        sel = sample_pool(self.pool, 120, 42)
        self.assertEqual(len(sel), 120)
        self.assertEqual(len({r["id"] for r in sel}), 120)

    def test_sort_key_is_numeric_not_lexicographic(self):
        self.assertLess(natural_sort_key("9", "1"), natural_sort_key("10", "1"))
        self.assertLess(natural_sort_key("1", "2"), natural_sort_key("1", "10"))


class TestExactTextPreservation(unittest.TestCase):
    def setUp(self):
        # Deliberately awkward text: trailing whitespace, tabs, CRLF, unicode, blank lines.
        self.passages = ("passage 1:Alpha  text with  double spaces.\t\n\n"
                         "passage 2:Beta — unicode ünïcode \r\n and a trailing newline.\n\n")
        self.answer = "  Leading and trailing spaces, a tab\there, emoji 🎯, and CRLF\r\n  "
        self.source = make_source("77", "Why?", self.passages)
        self.response = make_response("777", "77", "test", response=self.answer)
        self.rec = build_record(self.response, self.source, "test", MARKER)

    def test_answer_is_byte_identical(self):
        self.assertEqual(self.rec["answer"], self.answer)

    def test_evidence_is_byte_identical_and_single_item(self):
        self.assertEqual(len(self.rec["evidence"]), 1)
        self.assertEqual(self.rec["evidence"][0]["text"], self.passages)

    def test_no_whitespace_normalization(self):
        self.assertIn("  double spaces", self.rec["evidence"][0]["text"])
        self.assertTrue(self.rec["answer"].endswith("\r\n  "))
        self.assertIn("\t", self.rec["answer"])

    def test_question_preserved(self):
        self.assertEqual(self.rec["question"], "Why?")

    def test_hashes_recompute(self):
        self.assertEqual(self.rec["answer_sha256"], sha256_text(self.answer))
        self.assertEqual(self.rec["evidence_sha256"], sha256_json(self.rec["evidence"]))
        self.assertEqual(self.rec["pair_sha256"],
                         sha256_json({"answer": self.answer, "evidence": self.rec["evidence"]}))

    def test_char_counts(self):
        self.assertEqual(self.rec["answer_char_count"], len(self.answer))
        self.assertEqual(self.rec["evidence_char_count"], len(self.passages))

    def test_answer_is_not_used_as_evidence(self):
        self.assertNotEqual(self.rec["evidence"][0]["text"].strip(), self.rec["answer"].strip())

    def test_prompt_instructions_excluded_from_evidence(self):
        self.assertNotIn("instructions ...", self.rec["evidence"][0]["text"])

    def test_identifiers_are_stable_not_random(self):
        again = build_record(self.response, self.source, "test", MARKER)
        self.assertEqual(self.rec["answer_id"], again["answer_id"])
        self.assertEqual(self.rec["answer_id"], "ragtruth-qa-777")
        self.assertEqual(canonical_json(self.rec), canonical_json(again))

    def test_official_annotations_preserved_verbatim(self):
        labels = [{"start": 0, "end": 5, "text": "  Lea", "label_type": "Subtle Conflict",
                   "implicit_true": False, "due_to_null": False, "meta": "note"}]
        resp = make_response("778", "77", "test", response=self.answer, labels=labels)
        rec = build_record(resp, self.source, "test", MARKER)
        self.assertEqual(rec["official_annotations"]["labels"], labels)
        self.assertTrue(rec["official_has_hallucination"])
        self.assertEqual(rec["official_annotations"]["n_spans"], 1)

    def test_empty_labels_map_to_false(self):
        self.assertFalse(self.rec["official_has_hallucination"])
        self.assertEqual(self.rec["official_annotations"]["labels"], [])


class TestPassageOffsets(unittest.TestCase):
    def test_offsets_round_trip_to_the_original_string(self):
        passages = "passage 1:aaa\n\npassage 2:bbb\n\npassage 3:ccc\n\n"
        segs = passage_offsets(passages, MARKER)
        self.assertEqual(len(segs), 3)
        rebuilt = passages[: segs[0]["marker_start"]] + "".join(
            passages[s["marker_start"]: s["text_end"]] for s in segs)
        self.assertEqual(rebuilt, passages)

    def test_markers_match_recorded_text(self):
        passages = "passage 1:aaa\n\npassage 2:bbb\n\n"
        for seg in passage_offsets(passages, MARKER):
            self.assertEqual(passages[seg["marker_start"]: seg["text_start"]], seg["marker"])

    def test_no_markers_yields_empty_offsets(self):
        self.assertEqual(passage_offsets("plain evidence with no markers", MARKER), [])

    def test_review_rendering_does_not_alter_canonical_text(self):
        rec = build_record(make_response("1", "77"), make_source("77"), "dev", MARKER)
        before = rec["evidence"][0]["text"]
        render_evidence_for_review(rec)
        self.assertEqual(rec["evidence"][0]["text"], before)


class TestOriginalCondition(unittest.TestCase):
    def setUp(self):
        self.rec = build_record(make_response("5", "77", labels=[{"start": 0, "end": 1,
                                "text": "a", "label_type": "Evident Baseless Info"}]),
                                make_source("77"), "dev", MARKER)
        self.orig = to_original_condition(self.rec)

    def test_marks_condition_and_pending_annotation(self):
        self.assertEqual(self.orig["condition"], "original")
        self.assertIsNone(self.orig["human_label"])
        self.assertEqual(self.orig["annotation_status"], "pending")

    def test_official_labels_are_not_copied_into_human_label(self):
        self.assertIsNone(self.orig["human_label"])
        self.assertTrue(self.rec["official_has_hallucination"])

    def test_content_and_hashes_match_base(self):
        for f in ("answer", "question", "evidence", "answer_sha256", "evidence_sha256",
                  "pair_sha256", "source_id", "source_group_id", "split"):
            self.assertEqual(canonical_json(self.orig[f]), canonical_json(self.rec[f]))

    def test_does_not_mutate_the_base_record(self):
        self.assertNotIn("condition", self.rec)


class TestProducedOutputs(unittest.TestCase):
    """Light checks against the real generated files, skipped if they do not exist yet."""

    @classmethod
    def setUpClass(cls):
        cls.dev_path = os.path.join(ROOT, "data/processed/base_dev.jsonl")
        cls.test_path = os.path.join(ROOT, "data/processed/base_test.jsonl")
        if not (os.path.exists(cls.dev_path) and os.path.exists(cls.test_path)):
            raise unittest.SkipTest("datasets not generated yet; run prepare_base_data.py")
        def load(p):
            with open(p, encoding="utf-8") as fh:
                return [json.loads(line) for line in fh if line.strip()]
        cls.dev, cls.test = load(cls.dev_path), load(cls.test_path)

    def test_counts(self):
        self.assertEqual(len(self.dev), 200)
        self.assertEqual(len(self.test), 300)

    def test_classes_balanced(self):
        for rows, half in ((self.dev, 100), (self.test, 150)):
            self.assertEqual(sum(r["official_has_hallucination"] for r in rows), half)
            self.assertEqual(sum(not r["official_has_hallucination"] for r in rows), half)

    def test_no_pure_refusals(self):
        self.assertFalse([r["answer_id"] for r in self.dev + self.test
                          if is_pure_refusal(r["answer"], REFUSALS)])

    def test_source_isolation_across_splits(self):
        self.assertEqual({r["source_group_id"] for r in self.dev} &
                         {r["source_group_id"] for r in self.test}, set())

    def test_split_policy(self):
        self.assertTrue(all(r["official_split"] == "train" for r in self.dev))
        self.assertTrue(all(r["official_split"] == "test" for r in self.test))

    def test_both_classes_present(self):
        for rows in (self.dev, self.test):
            classes = {r["official_has_hallucination"] for r in rows}
            self.assertEqual(classes, {True, False})

    def test_ids_unique(self):
        ids = [r["answer_id"] for r in self.dev + self.test]
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
