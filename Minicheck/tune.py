"""Choose MiniCheck settings and threshold on the tuning set, then freeze them.

Reads outputs/scores/tune__<doc_format>__c<chunk>.jsonl (from score.py --set tune).
For every combination in config.yaml -> search, computes the response support score,
its AUROC and the balanced-accuracy-optimal threshold. The combination with the highest
AUROC wins (ties -> earlier in the config lists). Writes outputs/frozen.json, which
evaluate.py applies unchanged to every dev condition.

    ./.venv/bin/python Minicheck/tune.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import os
import sys

import numpy as np

from mc_common import (auroc, best_threshold, bootstrap_ci, confusion, fmt, load_config,
                       out_dir, read_jsonl, refusal_flags, response_support, write_json)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def supports(rows, patterns, aggregation, refusal_sentences):
    out = []
    for r in rows:
        texts = [c["text"] for c in r["claims"]]
        probs = [c["prob"] for c in r["claims"]]
        out.append(response_support(probs, refusal_flags(texts, patterns), aggregation, refusal_sentences))
    return np.asarray(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--allow-partial", action="store_true",
                    help="use whatever tuning scores exist (testing only; frozen.json is marked partial)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    od = out_dir(cfg)
    chunk = cfg["fixed"]["chunk_size_words"]
    s = cfg["search"]
    pats = cfg["refusal_patterns"]

    data, files = {}, {}
    for f_ in s["doc_format"]:
        p = os.path.join(od, "scores", f"tune__{f_}__c{chunk}.jsonl")
        if not os.path.exists(p):
            if args.allow_partial:
                continue
            raise SystemExit(f"missing {p}; run score.py --set tune first")
        data[f_] = read_jsonl(p)
        files[f_] = p

    # Every doc format must cover the same responses, or AUROCs are not comparable.
    ids = {f_: [r["answer_id"] for r in rows] for f_, rows in data.items()}
    ref_ids = sorted(next(iter(ids.values())))
    for f_, v in ids.items():
        if sorted(v) != ref_ids:
            if not args.allow_partial:
                raise SystemExit(f"tuning files cover different responses ({f_}); finish scoring first")
    if args.allow_partial and len(data) > 1:
        common = set.intersection(*(set(v) for v in ids.values()))
        data = {f_: sorted([r for r in rows if r["answer_id"] in common], key=lambda r: r["answer_id"])
                for f_, rows in data.items()}
    else:
        data = {f_: sorted(rows, key=lambda r: r["answer_id"]) for f_, rows in data.items()}

    grid = []
    order = 0
    for f_, agg, ref in itertools.product(s["doc_format"], s["aggregation"], s["refusal_sentences"]):
        if f_ not in data:
            continue
        rows = data[f_]
        y = np.array([int(r["official_has_hallucination"]) for r in rows])
        sup = supports(rows, pats, agg, ref)
        tau, ba = best_threshold(y, sup)
        grid.append({
            "order": order, "doc_format": f_, "aggregation": agg, "refusal_sentences": ref,
            "n": int(len(y)), "n_hallucinated": int(y.sum()),
            "auroc": auroc(y, 1 - sup),
            "tau": tau, "balanced_accuracy_at_tau": ba,
            "balanced_accuracy_at_0.5": confusion(y, sup, 0.5)["balanced_accuracy"],
        })
        order += 1

    best = max(grid, key=lambda g: (round(g["auroc"], 6), -g["order"]))
    rows = data[best["doc_format"]]
    y = np.array([int(r["official_has_hallucination"]) for r in rows])
    sup = supports(rows, pats, best["aggregation"], best["refusal_sentences"])
    ev = cfg["evaluate"]
    ci = bootstrap_ci(lambda idx: auroc(y[idx], 1 - sup[idx]), len(y), ev["bootstrap_samples"], ev["seed"])
    # How sensitive is the threshold itself? Re-pick it on bootstrap resamples.
    rng = np.random.default_rng(ev["seed"])
    taus = [best_threshold(y[idx], sup[idx])[0]
            for idx in (rng.integers(0, len(y), len(y)) for _ in range(200))]

    n_claims = [len(r["claims"]) for r in rows]
    frozen = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "partial": bool(args.allow_partial),
        "model": cfg["model"],
        "fixed": cfg["fixed"],
        "refusal_patterns": pats,
        "selected": {
            "doc_format": best["doc_format"],
            "aggregation": best["aggregation"],
            "refusal_sentences": best["refusal_sentences"],
            "tau": best["tau"],
            "rule": "flag as hallucinated iff response support score < tau",
        },
        "selection_rule": "highest tuning AUROC over the grid; threshold maximises tuning balanced accuracy",
        "tuning": {
            "n_responses": int(len(y)),
            "n_hallucinated": int(y.sum()),
            "prevalence": float(y.mean()),
            "exclude_dev_sources": cfg["tuning_set"]["exclude_dev_sources"],
            "claims_per_response_mean": float(np.mean(n_claims)),
            "responses_with_no_claims": int(sum(n == 0 for n in n_claims)),
            "auroc": best["auroc"], "auroc_95ci": ci,
            "at_tau": confusion(y, sup, best["tau"]),
            "at_0.5": confusion(y, sup, 0.5),
            "tau_bootstrap_p5_p50_p95": [float(np.percentile(taus, q)) for q in (5, 50, 95)],
        },
        "grid": grid,
        "score_files": {f_: {"path": os.path.relpath(p, os.path.dirname(od)), "sha256": file_sha256(p)}
                        for f_, p in files.items()},
    }
    write_json(os.path.join(od, "frozen.json"), frozen)

    print(f"tuning set: {len(y)} responses, {int(y.sum())} hallucinated ({y.mean():.1%})")
    print(f"{'doc_format':18} {'agg':5} {'refusal':7} {'AUROC':>6} {'tau':>6} {'BAcc@tau':>8} {'BAcc@.5':>7}")
    for g in grid:
        mark = " <- selected" if g is best else ""
        print(f"{g['doc_format']:18} {g['aggregation']:5} {g['refusal_sentences']:7} "
              f"{fmt(g['auroc'])} {fmt(g['tau'])} {fmt(g['balanced_accuracy_at_tau']):>8} "
              f"{fmt(g['balanced_accuracy_at_0.5']):>7}{mark}")
    print(f"AUROC 95% CI {fmt(ci[0])}-{fmt(ci[1])}; tau bootstrap 5/50/95%: "
          f"{', '.join(fmt(t) for t in frozen['tuning']['tau_bootstrap_p5_p50_p95'])}")
    print(f"wrote {os.path.join(od, 'frozen.json')}" + ("  (PARTIAL - testing only)" if args.allow_partial else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
