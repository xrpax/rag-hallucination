"""Choose MiniCheck's aggregation and threshold on the tuning set, then freeze them.

Reads outputs/minicheck/scores/tune__evidence__c<chunk>__<segmentation>.jsonl (from run_minicheck.py --set
tune). For each aggregation in configs/detectors.yaml -> minicheck.search.aggregation (min, mean) computes the
response support score, its AUROC and the balanced-accuracy-optimal threshold. The
aggregation with the highest AUROC wins (ties -> earlier in the list); its threshold is
frozen. Nothing else is tuned: the document (evidence only), the sentence splitter and
the chunk size are fixed in configs/detectors.yaml -> minicheck. Writes outputs/minicheck/frozen.json, which evaluate_minicheck.py
applies unchanged to every dev condition.

    ./.venv/bin/python src/tune_minicheck.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import sys

import numpy as np

from minicheck_common import (PROJECT_ROOT, SEGMENTATION, auroc, best_threshold, bootstrap_ci, check_segmentation,
                       confusion, fmt, load_config, out_dir, read_jsonl, response_support,
                       score_path, write_json)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def supports(rows, aggregation):
    return np.asarray([response_support([c["prob"] for c in r["claims"]], aggregation) for r in rows])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--allow-partial", action="store_true",
                    help="use whatever tuning scores exist (testing only; frozen.json is marked partial)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    od = out_dir(cfg)
    chunk = cfg["fixed"]["chunk_size_words"]
    aggs = cfg["search"]["aggregation"]

    path = score_path(od, "tune", chunk)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}; run src/run_minicheck.py --set tune first")
    rows = sorted(read_jsonl(path), key=lambda r: r["answer_id"])
    check_segmentation(rows, path)
    # The file must cover exactly the tuning set run_minicheck.py builds (resumable runs stop early).
    from run_minicheck import tuning_records
    expected = {r["answer_id"] for r in tuning_records(cfg)[0]}
    got = {r["answer_id"] for r in rows}
    if got != expected:
        msg = f"{path}: {len(got & expected)}/{len(expected)} tuning responses scored, {len(got - expected)} unexpected"
        if not args.allow_partial:
            raise SystemExit(msg + "; finish src/run_minicheck.py --set tune (or pass --allow-partial to test)")
        print("WARNING " + msg)
    y = np.array([int(r["official_has_hallucination"]) for r in rows])

    grid = []
    for order, agg in enumerate(aggs):
        sup = supports(rows, agg)
        tau, ba = best_threshold(y, sup)
        grid.append({
            "order": order, "aggregation": agg,
            "n": int(len(y)), "n_hallucinated": int(y.sum()),
            "auroc": auroc(y, 1 - sup),
            "tau": tau, "balanced_accuracy_at_tau": ba,
            "balanced_accuracy_at_0.5": confusion(y, sup, 0.5)["balanced_accuracy"],
        })

    best = max(grid, key=lambda g: (round(g["auroc"], 6), -g["order"]))
    sup = supports(rows, best["aggregation"])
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
        "segmentation_version": SEGMENTATION,
        "selected": {
            "doc_format": cfg["fixed"]["doc_format"],
            "aggregation": best["aggregation"],
            "tau": best["tau"],
            "tuned": ["aggregation", "tau"],
            "rule": "flag as hallucinated iff response support score < tau",
        },
        "selection_rule": "aggregation with the highest tuning AUROC (ties -> min); "
                          "threshold maximises tuning balanced accuracy",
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
        "score_file": {"path": os.path.relpath(path, PROJECT_ROOT), "sha256": file_sha256(path)},
    }
    write_json(os.path.join(od, "frozen.json"), frozen)

    print(f"tuning set: {len(y)} responses, {int(y.sum())} hallucinated ({y.mean():.1%})")
    print(f"{'agg':5} {'AUROC':>6} {'tau':>6} {'BAcc@tau':>8} {'BAcc@.5':>7}")
    for g in grid:
        mark = " <- selected" if g is best else ""
        print(f"{g['aggregation']:5} {fmt(g['auroc'])} {fmt(g['tau'])} {fmt(g['balanced_accuracy_at_tau']):>8} "
              f"{fmt(g['balanced_accuracy_at_0.5']):>7}{mark}")
    print(f"AUROC 95% CI {fmt(ci[0])}-{fmt(ci[1])}; tau bootstrap 5/50/95%: "
          f"{', '.join(fmt(t) for t in frozen['tuning']['tau_bootstrap_p5_p50_p95'])}")
    print(f"wrote {os.path.join(od, 'frozen.json')}" + ("  (PARTIAL - testing only)" if args.allow_partial else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
