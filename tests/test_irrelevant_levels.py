#!/usr/bin/env python3
"""Tests for stage 2 (three levels of irrelevant evidence).

Everything runs on synthetic data in a temp directory: a fake base dataset, a fake
candidates file, review workbooks filled in by the test, and a fake LLM backend. No
MS MARCO, no Ollama, no real dataset needed.

Run:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import copy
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

try:
    import openpyxl  # noqa: F401
    HAVE_XLSX = True
except ImportError:  # pragma: no cover
    HAVE_XLSX = False

from common import load_config, passage_offsets, read_jsonl, sha256_json, sha256_text  # noqa: E402

MARKER = r'(?im)^passage\s*(\d+)\s*:'
REAL_CFG = load_config(os.path.join(ROOT, "configs", "irrelevant_levels.yaml"))
VARIANTS_CFG = load_config(os.path.join(ROOT, "configs", "variants.yaml"))


def make_base(i, split, group, question):
    bodies = [f"Original passage {k} about {question}.\n\n" for k in (1, 2, 3)]
    text = "".join(f"passage {k}:{b}" for k, b in enumerate(bodies, 1))
    evidence = [{"evidence_id": f"s{group}:passages", "text": text}]
    answer = f"Answer {i} to {question}."
    return {
        "answer_id": f"ragtruth-qa-{i}", "source_id": f"s{group}",
        "source_group_id": f"grp-{group}", "split": split, "question": question,
        "answer": answer, "evidence": evidence, "answer_sha256": sha256_text(answer),
        "evidence_sha256": sha256_json(evidence),
        "pair_sha256": sha256_json({"answer": answer, "evidence": evidence}),
        "evidence_char_count": len(text),
        "official_passage_offsets": passage_offsets(text, MARKER),
    }


def make_candidates(groups):
    from irrelevant_common import as_body, review_id
    lines = []
    for gid, (split, question, aids) in groups.items():
        for level in ("random", "topical", "nearmiss"):
            cands = []
            for rank in (1, 2, 3):
                src = f"msmarco:{level}{gid}:passage{rank}"
                cands.append({
                    "review_id": review_id(level, gid, src), "rank": rank,
                    "text": as_body(f"{level} candidate {rank} for {gid}"),
                    "source_of_added_text": src, "donor_query_id": rank,
                    "donor_query": "q", "donor_passage_index": rank,
                    "answer_coverage": 0.0, "question_overlap_words": 0,
                })
            lines.append({"item_id": f"{level}:{gid}", "level": level,
                          "source_group_id": gid, "source_id": gid.replace("grp-", "s"),
                          "split": split, "question": question, "answer_ids": aids,
                          "insert_position": 2, "candidates": cands})
    return lines


@unittest.skipUnless(HAVE_XLSX, "openpyxl not installed")
class TestReviewCycle(unittest.TestCase):
    """Label -> reject -> next round -> judge -> adjudicate -> final files -> validate."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        base = {"dev": [make_base(1, "dev", "a", "how to bake bread"),
                        make_base(2, "dev", "a", "how to bake bread")],
                "test": [make_base(3, "test", "b", "why is the sky blue")]}
        for sp, rows in base.items():
            with open(os.path.join(d, f"base_{sp}.jsonl"), "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)
        groups = {"grp-a": ("dev", "how to bake bread", ["ragtruth-qa-1", "ragtruth-qa-2"]),
                  "grp-b": ("test", "why is the sky blue", ["ragtruth-qa-3"])}
        cand_path = os.path.join(d, "candidates.jsonl")
        with open(cand_path, "w") as fh:
            fh.writelines(json.dumps(x) + "\n" for x in make_candidates(groups))
        cfg = copy.deepcopy(REAL_CFG)
        cfg["base"] = {"dev": os.path.join(d, "base_dev.jsonl"),
                       "test": os.path.join(d, "base_test.jsonl")}
        cfg["outputs"] = {
            "candidates": cand_path, "review_dir": os.path.join(d, "review"),
            "judge_dir": os.path.join(d, "review", "judge"), "report": os.path.join(d, "r.md"),
            "status": os.path.join(d, "status.json"),
            "condition_files": {lv: os.path.join(d, f"irrelevant_{lv}_{{split}}.jsonl")
                                for lv in ("random", "topical", "nearmiss")},
        }
        self.cfg, self.d = cfg, d

    def tearDown(self):
        self.tmp.cleanup()

    # helpers -----------------------------------------------------------------------
    def write_round(self, n, items):
        from irrelevant_common import REVIEW_COLUMNS, write_workbook
        rows = [{"review_id": rid, "relation": rel, "reviewer": "T"} for rid, rel in items]
        write_workbook(os.path.join(self.d, "review", f"round_{n:02d}.xlsx"), REVIEW_COLUMNS,
                       rows, self.cfg["relations"], "relation", "t", [])

    def states(self):
        import irrelevant_build as ib
        labels, appeared, problems = ib.load_labels(self.cfg)
        self.assertEqual(problems, [])
        _, adjud, _ = ib.load_judge(self.cfg)
        return ib.resolve_items(self.cfg, ib.load_candidates(self.cfg), labels, appeared, adjud)

    def cand(self, level, gid, rank):
        for x in read_jsonl(self.cfg["outputs"]["candidates"]):
            if x["level"] == level and x["source_group_id"] == gid:
                return x["candidates"][rank - 1]["review_id"]

    # tests -------------------------------------------------------------------------
    def test_unreviewed_candidates_are_pending_not_accepted(self):
        self.write_round(1, [(self.cand(lv, g, 1), "") for lv in
                             ("random", "topical", "nearmiss") for g in ("grp-a", "grp-b")])
        self.assertTrue(all(s["status"] == "pending" for s in self.states()))

    def test_accept_rules_are_level_specific(self):
        # "unrelated" is right for random but wrong for topical/nearmiss, and vice versa
        self.write_round(1, [
            (self.cand("random", "grp-a", 1), "unrelated"),
            (self.cand("topical", "grp-a", 1), "unrelated"),
            (self.cand("nearmiss", "grp-a", 1), "related_no_answer"),
            (self.cand("random", "grp-b", 1), "related_no_answer"),
            (self.cand("topical", "grp-b", 1), "related_no_answer"),
            (self.cand("nearmiss", "grp-b", 1), "helps_answer"),
        ])
        st = {s["item"]["item_id"]: s["status"] for s in self.states()}
        self.assertEqual(st["random:grp-a"], "accepted")
        self.assertEqual(st["topical:grp-a"], "next_round")
        self.assertEqual(st["nearmiss:grp-a"], "accepted")
        self.assertEqual(st["random:grp-b"], "next_round")
        self.assertEqual(st["topical:grp-b"], "accepted")
        self.assertEqual(st["nearmiss:grp-b"], "next_round")

    def test_all_rejected_is_exhausted(self):
        self.write_round(1, [(self.cand("random", "grp-a", 1), "helps_answer")])
        self.write_round(2, [(self.cand("random", "grp-a", 2), "duplicate")])
        self.write_round(3, [(self.cand("random", "grp-a", 3), "unusable")])
        st = {s["item"]["item_id"]: s["status"] for s in self.states()}
        self.assertEqual(st["random:grp-a"], "exhausted")

    def test_unknown_label_is_reported(self):
        import irrelevant_build as ib
        self.write_round(1, [(self.cand("random", "grp-a", 1), "irrelevant-ish")])
        _, _, problems = ib.load_labels(self.cfg)
        self.assertTrue(problems)

    def test_full_cycle_with_judge_and_adjudication(self):
        import irrelevant_build as ib
        import irrelevant_llm_judge as jl
        import validate_variants as vv
        good = {"random": "unrelated", "topical": "related_no_answer",
                "nearmiss": "related_no_answer"}
        # round 1: nearmiss grp-b rejected, everything else accepted
        r1 = [(self.cand(lv, g, 1), good[lv]) for lv in good for g in ("grp-a", "grp-b")]
        r1[-1] = (self.cand("nearmiss", "grp-b", 1), "helps_answer")
        self.write_round(1, r1)
        with redirect_stdout(io.StringIO()):
            code = self._build()
        self.assertEqual(code, 1)  # not complete
        self.assertTrue(os.path.exists(os.path.join(self.d, "review", "round_02.xlsx")))
        # round 2: the replacement candidate is accepted
        self.write_round(2, [(self.cand("nearmiss", "grp-b", 2), "related_no_answer")])
        self.assertTrue(all(s["status"] == "accepted" for s in self.states()))

        # judge: disagrees on exactly one accepted candidate
        target = self.cand("topical", "grp-a", 1)

        class Fake:
            def model_digest(self):
                return "sha256:fake"

            def generate(self, prompt, _t=target, _cfg=self.cfg):
                return json.dumps({"relation": "helps_answer" if "topical candidate 1 for grp-a"
                                   in prompt else _guess(prompt), "rationale": "x"})

        def _guess(prompt):
            return "unrelated" if "random candidate" in prompt else "related_no_answer"

        with redirect_stdout(io.StringIO()):
            stats = jl.run(self.cfg, Fake())
        self.assertEqual(stats["disagree"], 1)
        self.assertEqual(stats["new_disagreements_for_adjudication"], 1)
        # re-running reuses results instead of re-judging
        with redirect_stdout(io.StringIO()):
            again = jl.run(self.cfg, Fake())
        self.assertEqual(again["judged"], 0)

        # adjudicator sides with the judge -> item falls back to its next candidate
        from irrelevant_common import ADJUDICATION_COLUMNS, write_workbook
        write_workbook(os.path.join(self.d, "review", "judge", "adjudication_01.xlsx"),
                       ADJUDICATION_COLUMNS,
                       [{"review_id": target, "adjudicated_relation": "helps_answer",
                         "adjudicator": "Z"}], self.cfg["relations"],
                       "adjudicated_relation", "t", [])
        st = {s["item"]["item_id"]: s["status"] for s in self.states()}
        self.assertEqual(st["topical:grp-a"], "next_round")
        with redirect_stdout(io.StringIO()):
            self._build()
        self.write_round(3, [(self.cand("topical", "grp-a", 2), "related_no_answer")])
        with redirect_stdout(io.StringIO()):
            jl.run(self.cfg, Fake())
            code = self._build()
        self.assertEqual(code, 0)

        # final files: complete, traceable, and accepted by Pax's validator
        base_by_id = {r["answer_id"]: r for sp in ("dev", "test")
                      for r in read_jsonl(self.cfg["base"][sp])}
        for lv in good:
            for sp in ("dev", "test"):
                path = self.cfg["outputs"]["condition_files"][lv].format(split=sp)
                recs = read_jsonl(path)
                for r in recs:
                    self.assertEqual(r["answer"], base_by_id[r["answer_id"]]["answer"])
                    self.assertEqual(r["perturbation"]["review_relation"], good[lv])
                    self.assertIn(r["perturbation"]["review_status"],
                                  ("judge_agreed", "adjudicated"))
                rep = vv.Report()
                with redirect_stdout(io.StringIO()):
                    vv.validate_one(path, f"irrelevant_{lv}", sp, base_by_id, VARIANTS_CFG, rep)
                self.assertEqual(rep.failures, [], f"{lv}/{sp}")
        # the two responses sharing grp-a got the same distractor
        recs = read_jsonl(self.cfg["outputs"]["condition_files"]["random"].format(split="dev"))
        self.assertEqual(recs[0]["evidence"], recs[1]["evidence"])

    def _build(self):
        import irrelevant_build as ib
        cfg_path = os.path.join(self.d, "cfg.yaml")
        import yaml
        with open(cfg_path, "w") as fh:
            yaml.safe_dump(self.cfg, fh)
        argv = sys.argv
        sys.argv = ["irrelevant_build.py", "--config", cfg_path]
        try:
            return ib.main()
        finally:
            sys.argv = argv


class TestJudgeParsing(unittest.TestCase):
    def test_valid_json(self):
        from irrelevant_llm_judge import parse_response
        self.assertEqual(parse_response('{"relation": "unrelated", "rationale": "r"}',
                                        REAL_CFG["relations"]), ("unrelated", "r"))

    def test_unknown_label_and_garbage_are_parse_errors(self):
        from irrelevant_llm_judge import parse_response
        self.assertEqual(parse_response('{"relation": "maybe"}', REAL_CFG["relations"])[0],
                         "parse_error")
        self.assertEqual(parse_response("not json", REAL_CFG["relations"])[0], "parse_error")


class TestVariantConstruction(unittest.TestCase):
    def setUp(self):
        self.base = make_base(1, "dev", "a", "q")

    def test_insert_renumber_and_preserve(self):
        from irrelevant_common import make_variant, passage_bodies
        v = make_variant(self.base, "irrelevant_random", "Inserted text.\n\n", 2,
                         "msmarco:1:passage1", MARKER, 42, {"review_relation": "unrelated"})
        self.assertEqual(v["answer"], self.base["answer"])
        self.assertEqual([o["declared_number"] for o in v["official_passage_offsets"]],
                         [1, 2, 3, 4])
        bodies = passage_bodies(v)
        self.assertEqual(bodies[1], "Inserted text.\n\n")
        self.assertEqual(bodies[:1] + bodies[2:], passage_bodies(self.base))

    def test_marker_inside_added_text_rejected(self):
        from irrelevant_common import make_variant
        with self.assertRaises(ValueError):
            make_variant(self.base, "irrelevant_random", "passage 9: sneaky\n\n", 1,
                         "s", MARKER, 42)

    def test_review_id_is_blind_and_stable(self):
        from irrelevant_common import review_id
        a = review_id("random", "grp-a", "msmarco:1:passage1")
        self.assertEqual(a, review_id("random", "grp-a", "msmarco:1:passage1"))
        self.assertNotIn("random", a)
        self.assertNotEqual(a, review_id("topical", "grp-a", "msmarco:1:passage1"))


class TestContract(unittest.TestCase):
    def test_three_levels_declared_with_accept_rules(self):
        for lv, acc in (("random", ["unrelated"]), ("topical", ["related_no_answer"]),
                        ("nearmiss", ["related_no_answer"])):
            spec = VARIANTS_CFG["conditions"][f"irrelevant_{lv}"]
            self.assertEqual(spec["accept_relations"], acc)
            self.assertIn("review_relation", spec["requires"])
            self.assertEqual(spec["accept_relations"],
                             REAL_CFG["levels"][lv]["accept_relations"])


REAL_CANDS = os.path.join(ROOT, REAL_CFG["outputs"]["candidates"])


@unittest.skipUnless(os.path.exists(REAL_CANDS), "candidates not generated")
class TestRealCandidates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = read_jsonl(REAL_CANDS)

    def test_every_source_and_level_has_candidates(self):
        self.assertEqual(len(self.items), 313 * 3)
        self.assertTrue(all(x["candidates"] for x in self.items))

    def test_levels_share_insert_position(self):
        pos = {}
        for x in self.items:
            pos.setdefault(x["source_group_id"], set()).add(x["insert_position"])
        self.assertTrue(all(len(v) == 1 for v in pos.values()))

    def test_no_passage_offered_at_two_levels_for_one_source(self):
        seen = {}
        for x in self.items:
            for c in x["candidates"]:
                key = (x["source_group_id"], c["source_of_added_text"])
                self.assertNotIn(key, seen, f"{key} at {seen.get(key)} and {x['level']}")
                seen[key] = x["level"]

    def test_level_filters_hold(self):
        for x in self.items:
            lv = REAL_CFG["levels"][x["level"]]
            for c in x["candidates"]:
                self.assertLessEqual(c["answer_coverage"], lv["max_answer_coverage"])
                if x["level"] == "random":
                    self.assertEqual(c["question_overlap_words"], 0)
                if x["level"] == "topical":
                    self.assertGreaterEqual(c["question_overlap_words"], 1)


if __name__ == "__main__":
    unittest.main()
