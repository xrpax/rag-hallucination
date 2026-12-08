import sys, os
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src')
import hhem_control_analysis as h
d = h.load('test'); tg = h.target_sentences(d); pr = d['pairs']['s1']
rows = []
for a, t in tg.items():
    s, slot = t['sentence'], t['slot']
    pc = pr[('contradictory', a, s, slot)]; pi = pr[('irrelevant_random', a, s, slot)]
    po = max(v for (c, aa, si, _), v in pr.items() if c == 'original' and aa == a and si == s)
    rows.append((a, t['type'], pc, pi, po, t['label']))
# contradicting passage is best support, short passages, prefer label 0
best = sorted([r for r in rows if r[2] > r[4] and r[2] > 0.9], key=lambda r: -r[2])
import collections
seen = collections.Counter()
for a, typ, pc, pi, po, lab in best:
    if seen[typ] >= 2: continue
    rec = d['recs']['contradictory'][a]; pt = rec['perturbation']
    ip = pt.get('added_text') or ''
    if not ip:
        print(sorted(pt.keys())); break
    if len(ip) > 600: continue
    seen[typ] += 1
    print(f"=== {a} type={typ} label={lab}  P(cons): contra={pc:.3f} irr={pi:.3f} best_orig={po:.3f}")
    print("Q:", rec['question']); print("CLAIM:", pt["target_claim"]); print("FACT:", pt.get("contradicted_fact")); print("CONTRA:", ip); print()
