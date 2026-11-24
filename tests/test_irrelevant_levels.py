#!/usr/bin/env python3
"""Tests for stage 2 (two levels of irrelevant evidence: random, topical).

Everything runs on synthetic data in a temp directory: a fake base dataset, a fake
candidates file, AI label files and check workbooks written by the test. No MS MARCO,
no Codex, no real dataset needed.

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
        for level in ("random", "topical"):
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
class TestAnnotationCycle(unittest.TestCase):
    """tasks -> AI labels -> check sheet -> manual check -> next round -> final files."""

    GOOD = {"random": "unrelated", "topical": "related_no_answer"}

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
            "report": os.path.join(d, "r.md"), "status": os.path.join(d, "status.json"),
            "condition_files": {lv: os.path.join(d, f"irrelevant_{lv}_{{split}}.jsonl")
                                for lv in ("random", "topical")},
        }
        self.cfg, self.d = cfg, d
        self.rdir = cfg["outputs"]["review_dir"]

    def tearDown(self):
        self.tmp.cleanup()

    # helpers -----------------------------------------------------------------------
    def cand(self, level, gid, rank):
        for x in read_jsonl(self.cfg["outputs"]["candidates"]):
            if x["level"] == level and x["source_group_id"] == gid:
                return x["candidates"][rank - 1]["review_id"]

    def tasks(self, n):
        from irrelevant_common import round_path
        return read_jsonl(round_path(self.rdir, n, "tasks"))

    def write_ai(self, n, labels):
        """labels: {review_id: relation}; written in task order."""
        from irrelevant_common import round_path
        with open(round_path(self.rdir, n, "ai"), "w") as fh:
            for t in self.tasks(n):
                if t["review_id"] in labels:
                    fh.write(json.dumps({"review_id": t["review_id"],
                                         "ai_relation": labels[t["review_id"]],
                                         "ai_rationale": "r",
                                         "annotator": "Codex (GPT-6.1 sol)"}) + "\n")

    def fill_check(self, n, checks):
        """checks: {review_id: ("ok", None) | ("wrong", corrected)} into the check sheet."""
        from openpyxl import load_workbook
        from irrelevant_common import round_path
        path = round_path(self.rdir, n, "check")
        wb = load_workbook(path)
        ws = wb["check"]
        head = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2):
            rid = row[head.index("review_id")].value
            if rid in checks:
                hc, corr = checks[rid]
                row[head.index("human_check")].value = hc
                row[head.index("corrected_relation")].value = corr
                row[head.index("checker")].value = "T"
        wb.save(path)

    def build(self, *extra):
        import irrelevant_build as ib
        import yaml
        cfg_path = os.path.join(self.d, "cfg.yaml")
        with open(cfg_path, "w") as fh:
            yaml.safe_dump(self.cfg, fh)
        argv = sys.argv
        sys.argv = ["irrelevant_build.py", "--config", cfg_path, *extra]
        try:
            with redirect_stdout(io.StringIO()) as out:
                code = ib.main()
            self.last_output = out.getvalue()
            return code
        finally:
            sys.argv = argv

    def round1_tasks(self):
        """Write round-1 tasks the way irrelevant_candidates.py does (rank 1 of each)."""
        from irrelevant_common import load_groups, round_path, task_record, write_tasks
        groups = load_groups(self.cfg)
        tasks = []
        for x in read_jsonl(self.cfg["outputs"]["candidates"]):
            g = groups[x["source_group_id"]]
            c = x["candidates"][0]
            tasks.append(task_record(c["review_id"], x["split"], x["question"],
                                     g["bodies"], c["text"]))
        write_tasks(round_path(self.rdir, 1, "tasks"), tasks)

    def states(self):
        import irrelevant_build as ib
        ann = ib.load_annotation(self.cfg)
        return {s["item"]["item_id"]: s["status"]
                for s in ib.resolve_items(self.cfg, ib.load_candidates(self.cfg), ann)}

    # tests -------------------------------------------------------------------------
    def test_waits_for_complete_ai_labels_then_writes_check_sheet(self):
        from irrelevant_common import round_path
        self.round1_tasks()
        self.assertEqual(self.build(), 1)
        self.assertFalse(os.path.exists(round_path(self.rdir, 1, "check")))
        ids = [t["review_id"] for t in self.tasks(1)]
        self.write_ai(1, {rid: "unrelated" for rid in ids[:-1]})   # incomplete
        self.assertEqual(self.build(), 1)
        self.assertFalse(os.path.exists(round_path(self.rdir, 1, "check")))
        self.assertTrue(all(v == "awaiting_ai" or v == "awaiting_check"
                            for v in self.states().values()))
        self.write_ai(1, {rid: "unrelated" for rid in ids})        # complete
        self.build()
        self.assertTrue(os.path.exists(round_path(self.rdir, 1, "check")))
        self.assertTrue(all(v == "awaiting_check" for v in self.states().values()))

    def test_bad_ai_labels_are_reported_and_nothing_written(self):
        from irrelevant_common import round_path
        self.round1_tasks()
        with open(round_path(self.rdir, 1, "ai"), "w") as fh:
            fh.write(json.dumps({"review_id": "rv-nope", "ai_relation": "unrelated"}) + "\n")
            fh.write(json.dumps({"review_id": self.tasks(1)[0]["review_id"],
                                 "ai_relation": "kinda_related"}) + "\n")
            fh.write("not json\n")
        self.assertEqual(self.build(), 2)
        self.assertIn("not a task in this round", self.last_output)
        self.assertIn("unknown ai_relation", self.last_output)
        self.assertIn("not valid JSON", self.last_output)
        self.assertFalse(os.path.exists(round_path(self.rdir, 1, "check")))

    def test_wrong_without_correction_is_a_problem(self):
        self.round1_tasks()
        ids = [t["review_id"] for t in self.tasks(1)]
        self.write_ai(1, {rid: "unrelated" for rid in ids})
        self.build()
        self.fill_check(1, {ids[0]: ("wrong", None)})
        self.assertEqual(self.build(), 2)
        self.assertIn("marked wrong but corrected_relation", self.last_output)

    def test_human_check_overrides_ai_and_accept_rules_are_level_specific(self):
        self.round1_tasks()
        ids = {t["review_id"] for t in self.tasks(1)}
        self.write_ai(1, {rid: "unrelated" for rid in ids})       # AI: unrelated for all
        self.build()
        checks = {rid: ("ok", None) for rid in ids}
        checks[self.cand("topical", "grp-a", 1)] = ("wrong", "related_no_answer")
        self.fill_check(1, checks)
        st = self.states()
        self.assertEqual(st["random:grp-a"], "accepted")       # unrelated fits random
        self.assertEqual(st["topical:grp-a"], "accepted")      # corrected by the human
        self.assertEqual(st["topical:grp-b"], "next_round")    # unrelated does not fit topical
        self.assertEqual(st["random:grp-b"], "accepted")

    def test_full_cycle_to_validated_condition_files(self):
        import validate_variants as vv
        self.round1_tasks()
        ai1 = {self.cand(lv, g, 1): rel for lv, rel in self.GOOD.items()
               for g in ("grp-a", "grp-b")}
        self.write_ai(1, ai1)
        self.build()
        checks = {rid: ("ok", None) for rid in ai1}
        checks[self.cand("topical", "grp-b", 1)] = ("wrong", "helps_answer")  # AI missed it
        self.fill_check(1, checks)
        self.assertEqual(self.build(), 1)                      # round 2 issued
        self.assertEqual([t["review_id"] for t in self.tasks(2)],
                         [self.cand("topical", "grp-b", 2)])
        self.write_ai(2, {self.cand("topical", "grp-b", 2): "related_no_answer"})
        self.build()
        self.fill_check(2, {self.cand("topical", "grp-b", 2): ("ok", None)})
        self.assertEqual(self.build(), 0, self.last_output)

        base_by_id = {r["answer_id"]: r for sp in ("dev", "test")
                      for r in read_jsonl(self.cfg["base"][sp])}
        for lv, rel in self.GOOD.items():
            for sp in ("dev", "test"):
                path = self.cfg["outputs"]["condition_files"][lv].format(split=sp)
                for r in read_jsonl(path):
                    p = r["perturbation"]
                    self.assertEqual(r["answer"], base_by_id[r["answer_id"]]["answer"])
                    self.assertEqual(p["review_relation"], rel)
                    self.assertEqual(p["ai_annotator"], "Codex (GPT-6.1 sol)")
                    self.assertEqual(p["review_status"], "ai_label_confirmed")
                rep = vv.Report()
                with redirect_stdout(io.StringIO()):
                    vv.validate_one(path, f"irrelevant_{lv}", sp, base_by_id, VARIANTS_CFG, rep)
                self.assertEqual(rep.failures, [], f"{lv}/{sp}")
        tp = read_jsonl(self.cfg["outputs"]["condition_files"]["topical"].format(split="test"))
        self.assertEqual(tp[0]["perturbation"]["candidate_rank"], 2)
        dev = read_jsonl(self.cfg["outputs"]["condition_files"]["random"].format(split="dev"))
        self.assertEqual(dev[0]["evidence"], dev[1]["evidence"])  # shared distractor

    def fill_manual(self, n, labels):
        """labels: {review_id: relation} into the manual sheet of round n."""
        from openpyxl import load_workbook
        from irrelevant_common import round_path
        path = round_path(self.rdir, n, "manual")
        wb = load_workbook(path)
        ws = wb["check"]
        head = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2):
            rid = row[head.index("review_id")].value
            if rid in labels:
                row[head.index("relation")].value = labels[rid]
                row[head.index("labeller")].value = "T"
        wb.save(path)

    def test_manual_round_finishes_open_items_without_ai(self):
        from irrelevant_common import read_workbook, round_path
        self.round1_tasks()
        ai1 = {self.cand(lv, g, 1): rel for lv, rel in self.GOOD.items()
               for g in ("grp-a", "grp-b")}
        ai1[self.cand("topical", "grp-b", 1)] = "helps_answer"    # rejected -> open
        self.write_ai(1, ai1)
        self.build()
        self.fill_check(1, {rid: ("ok", None) for rid in ai1})
        self.assertEqual(self.build("--manual-round"), 1)
        rows = read_workbook(round_path(self.rdir, 2, "manual"))
        self.assertEqual([r["review_id"] for r in rows],
                         [self.cand("topical", "grp-b", k) for k in (2, 3)])
        self.assertEqual(self.states()["topical:grp-b"], "awaiting_manual")
        # a person rejects rank 2 and accepts rank 3, no AI involved
        self.fill_manual(2, {self.cand("topical", "grp-b", 2): "unrelated",
                             self.cand("topical", "grp-b", 3): "related_no_answer"})
        self.assertEqual(self.build(), 0, self.last_output)
        rec = read_jsonl(self.cfg["outputs"]["condition_files"]["topical"].format(split="test"))[0]
        p = rec["perturbation"]
        self.assertEqual(p["candidate_rank"], 3)
        self.assertEqual(p["review_status"], "human_labelled")
        self.assertIsNone(p["ai_relation"])
        self.assertEqual(p["review_relation"], "related_no_answer")

    def test_manual_sheet_conflicting_with_check_sheet_is_a_problem(self):
        self.round1_tasks()
        ids = [t["review_id"] for t in self.tasks(1)]
        self.write_ai(1, {rid: "unrelated" for rid in ids})
        self.build()                                   # round-1 check sheet exists
        self.assertEqual(self.build("--manual-round"), 1)  # covers the unchecked items
        rid = self.cand("topical", "grp-a", 1)
        self.fill_check(1, {rid: ("ok", None)})        # check says unrelated ...
        self.fill_manual(2, {rid: "helps_answer"})     # ... manual sheet says otherwise
        self.assertEqual(self.build(), 2)
        self.assertIn("disagree", self.last_output)

    def test_all_rejected_is_exhausted(self):
        self.round1_tasks()
        rid1 = self.cand("random", "grp-a", 1)
        labels = {self.cand(lv, g, 1): rel for lv, rel in self.GOOD.items()
                  for g in ("grp-a", "grp-b")}
        labels[rid1] = "helps_answer"   # only random grp-a is rejected
        self.write_ai(1, labels)
        self.build()
        self.fill_check(1, {rid: ("ok", None) for rid in labels})
        for n, rank in ((2, 2), (3, 3)):
            self.build()                                       # issues round n
            self.write_ai(n, {self.cand("random", "grp-a", rank): "duplicate"})
            self.build()                                       # check sheet n
            self.fill_check(n, {self.cand("random", "grp-a", rank): ("ok", None)})
        self.assertEqual(self.states()["random:grp-a"], "exhausted")


@unittest.skipUnless(HAVE_XLSX, "openpyxl not installed")
class TestCustomWebPassages(TestAnnotationCycle):
    """Hand-picked web passages for open topical items (irrelevant_add_custom.py)."""

    def setUp(self):
        super().setUp()
        # answers that share no words with the custom passage below
        for sp in ("dev", "test"):
            path = self.cfg["base"][sp]
            rows = read_jsonl(path)
            for r in rows:
                r["answer"] = "Knead the dough and heat the oven to 220C for 30 minutes."
                r["answer_sha256"] = sha256_text(r["answer"])
                r["pair_sha256"] = sha256_json({"answer": r["answer"], "evidence": r["evidence"]})
            with open(path, "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in rows)

    def run_add(self, entries, *extra):
        import irrelevant_add_custom as ac
        import yaml
        cpath = os.path.join(self.d, "custom.jsonl")
        with open(cpath, "w") as fh:
            fh.writelines(json.dumps(e) + "\n" for e in entries)
        cfg_path = os.path.join(self.d, "cfg.yaml")
        with open(cfg_path, "w") as fh:
            yaml.safe_dump(self.cfg, fh)
        argv = sys.argv
        sys.argv = ["irrelevant_add_custom.py", "--config", cfg_path, "--passages", cpath, *extra]
        try:
            with redirect_stdout(io.StringIO()) as out:
                code = ac.main()
            self.last_output = out.getvalue()
            return code
        finally:
            sys.argv = argv

    def test_web_passage_inserted_labelled_and_built(self):
        import validate_variants as vv
        self.round1_tasks()
        ai1 = {self.cand(lv, g, 1): rel for lv, rel in self.GOOD.items()
               for g in ("grp-a", "grp-b")}
        ai1[self.cand("topical", "grp-a", 1)] = "helps_answer"     # open item
        self.write_ai(1, ai1)
        self.build()
        self.fill_check(1, {rid: ("ok", None) for rid in ai1})
        good = {"item_id": "topical:grp-a", "url": "https://example.org/bread-history",
                "page_title": "Bread history", "selected_by": "test",
                "passage": "Bread has been part of human diets for thousands of years."}
        too_long = dict(good, passage="Bread " * 60)
        self.assertEqual(self.run_add([good, too_long]), 1)        # one skipped
        self.assertIn("outside", self.last_output)
        item = [x for x in read_jsonl(self.cfg["outputs"]["candidates"])
                if x["item_id"] == "topical:grp-a"][0]
        self.assertEqual(item["candidates"][0]["review_id"], self.cand("topical", "grp-a", 1))
        self.assertEqual(item["candidates"][1]["extension"], "custom_web_v1")   # next in line
        self.assertEqual([c["rank"] for c in item["candidates"]], [1, 2, 3, 4])
        self.assertEqual(self.build("--manual-round"), 1)
        web_rid = item["candidates"][1]["review_id"]
        self.fill_manual(2, {web_rid: "related_no_answer"})
        self.assertEqual(self.build(), 0, self.last_output)
        path = self.cfg["outputs"]["condition_files"]["topical"].format(split="dev")
        recs = read_jsonl(path)
        self.assertTrue(all(r["perturbation"]["web_url"] == good["url"] for r in recs))
        self.assertTrue(all(r["perturbation"]["source_of_added_text"] == "web:" + good["url"]
                            for r in recs))
        base_by_id = {r["answer_id"]: r for sp in ("dev", "test")
                      for r in read_jsonl(self.cfg["base"][sp])}
        rep = vv.Report()
        with redirect_stdout(io.StringIO()):
            vv.validate_one(path, "irrelevant_topical", "dev", base_by_id, VARIANTS_CFG, rep)
        self.assertEqual(rep.failures, [])

    def test_refuses_while_a_manual_round_is_open(self):
        self.round1_tasks()
        ids = [t["review_id"] for t in self.tasks(1)]
        self.write_ai(1, {rid: "unrelated" for rid in ids})
        self.build()
        self.fill_check(1, {rid: ("ok", None) for rid in ids})
        self.build("--manual-round")                              # topical items open
        with self.assertRaises(SystemExit):
            self.run_add([{"item_id": "topical:grp-a", "url": "https://x.org", "passage": "x"}])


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
    def test_near_miss_is_not_a_condition(self):
        self.assertNotIn("irrelevant_nearmiss", VARIANTS_CFG["conditions"])
        self.assertNotIn("nearmiss", REAL_CFG["levels"])

    def test_two_levels_declared_with_accept_rules(self):
        for lv, acc in (("random", ["unrelated"]), ("topical", ["related_no_answer"])):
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
        self.assertEqual(len(self.items), 313 * 2)
        self.assertEqual({x["level"] for x in self.items}, {"random", "topical"})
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
                # an MS MARCO source id names one passage; a web URL can supply several
                # different excerpts, so web passages are identified by URL + text
                src = c["source_of_added_text"]
                key = (x["source_group_id"], src,
                       c["text"].strip() if src.startswith("web:") else "")
                self.assertNotIn(key, seen, f"{key[:2]} at {seen.get(key)} and {x['level']}")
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


@unittest.skipUnless(os.path.exists(REAL_CANDS), "candidates not generated")
class TestTopicalExtension(unittest.TestCase):
    """Candidates appended by src/irrelevant_extend_topical.py."""

    @classmethod
    def setUpClass(cls):
        cls.items = read_jsonl(REAL_CANDS)
        cls.ext = REAL_CFG["topical_extension"]

    def test_only_topical_items_are_extended(self):
        for x in self.items:
            if any(c.get("extension") for c in x["candidates"]):
                self.assertEqual(x["level"], "topical")

    def test_extension_candidates_meet_the_tighter_band(self):
        from irrelevant_common import content_words
        for x in self.items:
            nq = len(content_words(x["question"]))
            for c in x["candidates"]:
                tag = c.get("extension")
                if not tag or not tag.startswith("topical_wider_pool"):
                    continue  # web passages (custom_web_v1) follow the standard topical rule
                self.assertLessEqual(c["answer_coverage"], self.ext["max_answer_coverage"])
                need = (self.ext["relaxed"]["min_question_overlap_words"]
                        if tag.endswith("_relaxed") else self.ext["min_question_overlap_words"])
                self.assertGreaterEqual(c["question_overlap_words"], min(need, nq))

    def test_web_passages_meet_the_standard_topical_rule(self):
        tl = REAL_CFG["levels"]["topical"]
        for x in self.items:
            for c in x["candidates"]:
                if c.get("extension") == "custom_web_v1":
                    self.assertEqual(x["level"], "topical")
                    self.assertGreaterEqual(c["question_overlap_words"],
                                            tl["min_question_overlap_words"])
                    self.assertLessEqual(c["answer_coverage"], tl["max_answer_coverage"])
                    self.assertTrue(c["source_of_added_text"].startswith("web:http"))
                    self.assertTrue(c["web_url"])

    def test_ranks_are_consecutive_and_ids_unique(self):
        for x in self.items:
            self.assertEqual([c["rank"] for c in x["candidates"]],
                             list(range(1, len(x["candidates"]) + 1)))
            ids = [c["review_id"] for c in x["candidates"]]
            self.assertEqual(len(ids), len(set(ids)))

    def test_every_annotated_candidate_is_still_present(self):
        import glob as _glob
        ids = {c["review_id"] for x in self.items for c in x["candidates"]}
        lv = {c["review_id"]: x["level"] for x in self.items for c in x["candidates"]}
        for p in _glob.glob(os.path.join(ROOT, "data/review/irrelevant/round_*_tasks.jsonl")):
            for t in read_jsonl(p):
                # near-miss tasks from rounds 1-2 are intentionally gone from the candidates
                if t["review_id"] in lv or not t["review_id"]:
                    self.assertIn(t["review_id"], ids)
