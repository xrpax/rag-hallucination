"""Provisional dev summary of HHEM runs (member C). NOT the pre-registered analysis.

  ./.venv/bin/python scripts/hhem_dev_summary.py            # reads outputs/hhem/dev_s1, dev_s2

Labels: RAGTruth official_has_hallucination for original/irrelevant, 1 for contradictory
(provisional until the team fixes the ground-truth source). Threshold: max F1 on dev
original (in-sample, provisional). No confidence intervals.
"""
import json, sys
from statistics import mean, median
C=["original","irrelevant_random","irrelevant_topical","contradictory"]
def load(run):
    d={}
    for l in open(f"outputs/hhem/{run}/answers.jsonl"):
        r=json.loads(l); d[(r["condition"],r["answer_id"])]=r
    return d
def auroc(s,y):
    pos=[a for a,b in zip(s,y) if b]; neg=[a for a,b in zip(s,y) if not b]
    w=sum((p>n)+0.5*(p==n) for p in pos for n in neg); return w/(len(pos)*len(neg))
def f1(pred,y):
    tp=sum(p and t for p,t in zip(pred,y)); fp=sum(p and not t for p,t in zip(pred,y)); fn=sum(t and not p for p,t in zip(pred,y))
    return 2*tp/(2*tp+fp+fn) if tp else 0.0
for run in (sys.argv[1:] or ["dev_s1","dev_s2"]):
    d=load(run); ids=sorted({a for c,a in d if c=="original"})
    y={a:d[("original",a)]["official_has_hallucination"] for a in ids}
    so=[d[("original",a)]["answer_risk"] for a in ids]; yo=[y[a] for a in ids]
    # provisional threshold: max F1 on dev original
    cands=sorted(set(so)); best=max(cands,key=lambda t:(f1([s>=t for s in so],yo),-t)); t=best
    print(f"\n== {run}  AUROC(original, official labels)={auroc(so,yo):.3f}  provisional thr(maxF1)={t:.4f}  F1={f1([s>=t for s in so],yo):.3f}")
    print(f"{'condition':20s} {'mean risk':>9s} {'up':>4s} {'down':>4s} {'same':>4s}  {'F1':>5s}  G:0->1   U:1->0")
    for c in C:
        rs=[d[(c,a)]["answer_risk"] for a in ids]
        up=sum(r>o+1e-6 for r,o in zip(rs,so)); dn=sum(r<o-1e-6 for r,o in zip(rs,so))
        yc=[True]*len(ids) if c=="contradictory" else yo
        po=[s>=t for s in so]; pc=[r>=t for r in rs]
        G=[i for i,a in enumerate(ids) if not y[a] and not po[i]]
        U=[i for i,a in enumerate(ids) if y[a] and po[i]]
        g01=sum(pc[i] for i in G); u10=sum(not pc[i] for i in U)
        print(f"{c:20s} {mean(rs):9.4f} {up:4d} {dn:4d} {len(ids)-up-dn:4d}  {f1(pc,yc):5.3f}  {g01:3d}/{len(G):<3d}  {u10:3d}/{len(U)}")
    if run.endswith("s2"):
        # target-sentence risk change in contradictory
        tsr=[]
        for a in ids:
            r=d[("contradictory",a)]; o=d[("original",a)]
            tsr.append(max(x-y_ for x,y_ in zip(r["sentence_risks"],o["sentence_risks"])))
        print(f"contradictory: max per-answer sentence-risk increase: median={median(tsr):.4f}, >0.1: {sum(x>0.1 for x in tsr)}, >0.3: {sum(x>0.3 for x in tsr)} of {len(tsr)}")
