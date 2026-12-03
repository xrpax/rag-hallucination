"""Score answers sentence by sentence with the official MiniCheck library.

Writes one JSON line per response: its claims (answer sentences with offsets) and the
MiniCheck support probability of each. Settings that do not need the model (aggregation,
threshold) are applied later by tune_minicheck.py / evaluate_minicheck.py, so this is the
only slow step. Output files are resumable: rerunning skips responses already scored.

    # fidelity check against the README example
    ./.venv/bin/python src/run_minicheck.py --readme-check
    # tuning set (RAGTruth QA official train, original evidence)
    ./.venv/bin/python src/run_minicheck.py --set tune
    # dev condition files (configs/detectors.yaml -> minicheck.evaluate.conditions)
    ./.venv/bin/python src/run_minicheck.py --set dev
    # chunking sensitivity (library default chunk size), dev only
    ./.venv/bin/python src/run_minicheck.py --set dev --chunk-size 500

The document is always the evidence passages; claims are the answer's sentences from the
shared splitter (src/detector_inputs.split_sentences).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Iterator, List, Tuple

os.environ.setdefault("TQDM_DISABLE", "1")          # the library prints a bar per pair
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from minicheck_common import (PROJECT_ROOT, SEGMENTATION, build_document, claims_of, ensure_nltk,
                       load_config, out_dir, read_jsonl, rpath, score_path)


# --------------------------------------------------------------------------------------
# Record sources
# --------------------------------------------------------------------------------------

def tuning_records(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """RAGTruth QA official-train responses, built exactly like the base dataset
    (same eligibility rules, same record builder), minus dev sources if configured."""
    from common import build_record, load_config as load_dp_config
    from prepare_base_data import build_pools, load_official

    dp = load_dp_config(os.path.join(PROJECT_ROOT, "configs", "data_prep.yaml"))
    responses, sources = load_official(dp)
    pools, qa_sources, stats = build_pools(dp, responses, sources)
    marker = dp["evidence"]["passage_marker_regex"]

    dev_sources = set()
    if cfg["tuning_set"]["exclude_dev_sources"]:
        for name in ("base_dev.jsonl",):
            for r in read_jsonl(os.path.join(PROJECT_ROOT, "data", "processed", name)):
                dev_sources.add(r["source_id"])

    recs, dropped = [], 0
    for r in pools["dev"]:  # project split "dev" == official train
        if r["source_id"] in dev_sources:
            dropped += 1
            continue
        recs.append(build_record(r, qa_sources[r["source_id"]], "tune", marker))
    recs.sort(key=lambda x: int(x["official_response_id"]))
    info = {
        "official_train_eligible": len(pools["dev"]),
        "excluded_dev_source_responses": dropped,
        "dev_sources_excluded": len(dev_sources),
        "tuning_responses": len(recs),
        "hallucinated": sum(r["official_has_hallucination"] for r in recs),
    }
    return recs, info


def record_sets(cfg: Dict[str, Any], which: str) -> Iterator[Tuple[str, List[Dict[str, Any]]]]:
    if which == "tune":
        recs, info = tuning_records(cfg)
        print(f"[tune] {json.dumps(info)}")
        yield "tune", recs
    elif which in ("dev", "test"):
        # The config lists the dev condition files. The test files sit beside them under
        # the shared naming scheme, so the split is swapped rather than configured twice
        # and the two splits cannot drift apart.
        for cond, path in cfg["evaluate"]["conditions"].items():
            if which == "test":
                path = path.replace("_dev.jsonl", "_test.jsonl")
            yield f"{which}_{cond}", read_jsonl(rpath(path))
    else:
        raise SystemExit(f"unknown --set {which}")


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------

def load_scorer(cfg: Dict[str, Any]):
    import torch
    from minicheck.minicheck import MiniCheck

    m = cfg["model"]
    scorer = MiniCheck(model_name=m["name"], max_model_len=m["max_model_len"],
                       batch_size=m["batch_size"], cache_dir=rpath(m["cache_dir"]))
    inner = scorer.model.model
    if inner.device.type == "cpu" and torch.backends.mps.is_available():
        # device_map="auto" leaves the model on CPU on Apple silicon; move it to the GPU.
        inner.to("mps")
    print(f"[model] {m['name']} on {inner.device}, dtype {inner.dtype}")
    return scorer


def library_chunks(doc: str, chunk_size: int) -> List[str]:
    """The library's flan-t5 document chunking (Inferencer.inference_per_example),
    copied line for line so the batched path sees the exact same chunk strings."""
    from minicheck.inference import sent_tokenize_with_newlines

    def chunks(lst, n):
        current_chunk, current_word_count = [], 0
        for sentence in lst:
            sentence_word_count = len(sentence.split())
            if current_word_count + sentence_word_count > n:
                yield " ".join(current_chunk)
                current_chunk, current_word_count = [sentence], sentence_word_count
            else:
                current_chunk.append(sentence)
                current_word_count += sentence_word_count
        if current_chunk:
            yield " ".join(current_chunk)

    doc_sents = sent_tokenize_with_newlines(doc) or [""]
    out = [c.replace(" \n ", "\n").strip() for c in chunks(doc_sents, chunk_size)]
    return [c for c in out if c != ""]


def batched_probs(scorer, pairs: List[Tuple[str, str]]) -> List[float]:
    """P(supported) for (chunk, claim) pairs, many pairs per forward pass.

    Uses the library's own batch_tokenize ('predict: ' + chunk + </s> + claim, truncation
    at max_model_len) and the same forward pass and label tokens (3 = unsupported,
    209 = supported). The library itself runs one (doc, claim) pair per call; batching
    across pairs only adds padding, which the attention mask hides. Equivalence with the
    library is checked by --verify-batched.
    """
    import torch
    inf = scorer.model
    assert inf.model_name == "flan-t5-large", "batched path implemented for flan-t5-large only"
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    docs = [pairs[i][0] for i in order]
    claims = [pairs[i][1] for i in order]
    batch_input, _, _ = inf.batch_tokenize(docs, claims)
    probs: List[float] = []
    dev = inf.model.device
    for mb in batch_input:
        mb = {k: v.to(dev) for k, v in mb.items()}
        with torch.no_grad():
            dec = torch.zeros((mb["input_ids"].size(0), 1), dtype=torch.long, device=dev)
            logits = inf.model(input_ids=mb["input_ids"], attention_mask=mb["attention_mask"],
                               decoder_input_ids=dec).logits.squeeze(1)
            lp = torch.softmax(logits[:, torch.tensor([3, 209])].cpu(), dim=-1)
        probs.extend(lp[:, 1].tolist())
    out = [0.0] * len(pairs)
    for pos, i in enumerate(order):
        out[i] = probs[pos]
    return out


def readme_check(cfg: Dict[str, Any]) -> None:
    """Reproduce the README example (flan-t5-large: 0.9806 / 0.0071)."""
    scorer = load_scorer(cfg)
    doc = "A group of students gather in the school library to study for their upcoming final exams."
    claims = ["The students are preparing for an examination.", "The students are on vacation."]
    labels, probs, _, _ = scorer.score(docs=[doc, doc], claims=claims)
    expected = [0.9805923700332642, 0.007121330592781305]
    print(f"[readme] labels {labels} probs {probs} expected {expected}")
    ok = labels == [1, 0] and all(abs(a - b) < 0.01 for a, b in zip(probs, expected))
    print("[readme] OK" if ok else "[readme] MISMATCH")
    if not ok:
        raise SystemExit(1)


# --------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------

def score_file(scorer, recs: List[Dict[str, Any]], out_path: str,
               chunk_size: int, require_single_chunk: bool, limit: int | None,
               engine: str = "batched") -> None:
    done = set()
    if os.path.exists(out_path):
        old = [json.loads(l) for l in open(out_path, encoding="utf-8") if l.strip()]
        if any(r.get("segmentation") != SEGMENTATION for r in old):
            raise SystemExit(f"{out_path} holds rows from another sentence splitter; move it away")
        done = {r["answer_id"] for r in old}
    todo = [r for r in recs if r["answer_id"] not in done]
    if limit is not None:
        todo = todo[: max(0, limit - len(done))]
    print(f"[score] {os.path.relpath(out_path, PROJECT_ROOT)}: {len(done)} done, {len(todo)} to go")
    if not todo:
        return

    t0, n_pairs, n_done = time.time(), 0, 0
    group = 25 if engine == "batched" else 1
    with open(out_path, "a", encoding="utf-8") as f:
        for g in range(0, len(todo), group):
            batch = todo[g:g + group]
            items = []
            for r in batch:
                claims = claims_of(r["answer"])
                if not claims:
                    raise SystemExit(f"{r['answer_id']}: answer has no sentences")
                assert all(r["answer"][c["start"]:c["end"]] == c["text"] for c in claims)
                items.append((r, library_chunks(build_document(r["evidence"]), chunk_size), claims))

            if engine == "batched":
                pairs = [(ch, c["text"]) for _, chunks, claims in items for c in claims for ch in chunks]
                flat = iter(batched_probs(scorer, pairs) if pairs else [])
                # max over chunks per claim, exactly as the library aggregates
                per_item = [[max(next(flat) for _ in chunks) for _ in claims] for _, chunks, claims in items]
            else:
                per_item = []
                for r, chunks, claims in items:
                    if not claims:
                        per_item.append([])
                        continue
                    doc = build_document(r["evidence"])
                    _, probs, used, _ = scorer.score(docs=[doc] * len(claims),
                                                     claims=[c["text"] for c in claims],
                                                     chunk_size=chunk_size)
                    assert all(u == chunks for u in used), "library chunking differs from library_chunks()"
                    per_item.append(list(probs))

            for (r, chunks, claims), probs in zip(items, per_item):
                if require_single_chunk and len(chunks) > 1:
                    raise SystemExit(f"{r['answer_id']}: document split into {len(chunks)} "
                                     f"chunks at chunk_size={chunk_size}; raise it in configs/detectors.yaml -> minicheck.fixed")
                out = {
                    "answer_id": r["answer_id"],
                    "pair_sha256": r["pair_sha256"],
                    "segmentation": SEGMENTATION,
                    "condition": r.get("condition", "original"),
                    "official_has_hallucination": bool(r["official_has_hallucination"]),
                    "n_chunks": len(chunks),
                    "claims": [dict(c, prob=float(p)) for c, p in zip(claims, probs)],
                }
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
                n_pairs += len(claims) * len(chunks)
            f.flush()
            n_done += len(batch)
            if n_done % 100 < group or n_done == len(todo):
                el = time.time() - t0
                print(f"  {n_done}/{len(todo)} responses, {n_pairs} pairs, {el:.0f}s "
                      f"({n_pairs / el:.1f} pairs/s, eta {el / n_done * (len(todo) - n_done) / 60:.1f} min)",
                      flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--set", choices=["tune", "dev", "test"])
    ap.add_argument("--chunk-size", type=int, default=None,
                    help="override chunk size in words (default: config fixed.chunk_size_words)")
    ap.add_argument("--limit", type=int, default=None, help="score at most N responses per file")
    ap.add_argument("--readme-check", action="store_true")
    ap.add_argument("--engine", choices=["batched", "library"], default="batched",
                    help="batched = many pairs per forward pass (default); library = the "
                         "library's own one-pair-per-call score(), slow, for verification")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ensure_nltk()  # the library's document chunking uses nltk punkt
    if args.readme_check:
        readme_check(cfg)
        return 0
    if not args.set:
        ap.error("--set is required")

    chunk = args.chunk_size or cfg["fixed"]["chunk_size_words"]
    fixed = chunk == cfg["fixed"]["chunk_size_words"]
    assert cfg["fixed"]["doc_format"] == "evidence", "only the evidence document is implemented"
    sets = list(record_sets(cfg, args.set))
    scorer = load_scorer(cfg)
    od = out_dir(cfg)
    os.makedirs(os.path.join(od, "scores"), exist_ok=True)
    for name, recs in sets:
        score_file(scorer, recs, score_path(od, name, chunk, args.tag), chunk,
                   require_single_chunk=fixed, limit=args.limit, engine=args.engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())
