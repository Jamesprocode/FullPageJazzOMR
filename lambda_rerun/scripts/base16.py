"""Why is the August-split baseline at 16.85 SER? Per-page breakdown of saved baseline predictions (CPU only, read-only)."""
import json, re, statistics as st
from jazzmus.dataset.eval_functions import compute_poliphony_metrics
DROPPED = ("!!pagebreak", "*I", "*F:", "!LO")
def canon(t):
    out = []
    for l in t.split("\n"):
        l = l.replace("X", "")
        if any(s in l for s in DROPPED): continue
        out.append(l)
    while out and out[-1].strip() == "": out.pop()
    if out and out[-1].startswith("*-"): out[-1] = "*-\t*-"
    return "\n".join(out)
def load(f, key="baseline"):
    return json.load(open(f"/home/ubuntu/work/eval_dump/{f}.json"))[key]
def table(d):
    rows = {}
    for p, r in d.items():
        P, G = canon(r["pred"]), canon(r["gt"])
        c, s, l = compute_poliphony_metrics([P], [G])
        rows[p] = dict(script=r["ser"], same=s, ler=l, chord=r["chord_ser"], gl=len(G.split("\n")), pl=len(P.split("\n")),
                       gsys=G.count("!!linebreak") + 1, psys=P.count("!!linebreak") + 1, P=P, G=G)
    return rows
def summ(name, rows):
    P = [r["P"] for r in rows.values()]; G = [r["G"] for r in rows.values()]
    c, s, l = compute_poliphony_metrics(P, G)
    sc = [r["script"] for r in rows.values()]; sm = [r["same"] for r in rows.values()]
    q = st.quantiles(sm, n=4)
    print(f"{name:44s} n={len(rows):2d} | script mean SER {st.mean(sc):6.2f} | same-GT mean {st.mean(sm):6.2f} median {st.median(sm):6.2f} quartiles {q[0]:5.1f}/{q[2]:5.1f} max {max(sm):5.1f} | pooled SER {s:6.2f} LER {l:6.2f} | pages over 20%: {sum(x > 20 for x in sm)} | staff-count mismatch pages: {sum(r['gsys'] != r['psys'] for r in rows.values())}")
A = table(load("aug_base_test")); AV = table(load("aug_base_val")); AV15 = {k: v for k, v in AV.items() if k != "img_71"}
C = table(load("clean_base_and_submitted")); CV = table(load("base_clean_val"))
V3 = table(load("v3_base_test"))
summ("August baseline, its 32 test pages", A); summ("August baseline, its 15 validation pages", AV15)
summ("paper-split corrected baseline, 32 test pages", C); summ("paper-split corrected baseline, 16 val pages", CV)
summ("single-copy (v3) baseline, its 32 test pages", V3)
print("\nAugust baseline, test pages sorted by SER (same ground truth):")
print("page      scriptSER sameSER   LER  chord  GTlines predlines  GTstaves predstaves")
for p, r in sorted(A.items(), key=lambda kv: -kv[1]["same"]):
    print(f"{p:9s} {r['script']:8.2f} {r['same']:7.2f} {r['ler']:6.1f} {r['chord']:6.1f} {r['gl']:7d} {r['pl']:8d} {r['gsys']:9d} {r['psys']:9d}" + ("   <-- staff count differs" if r["gsys"] != r["psys"] else ""))
sm = sorted((r["same"] for r in A.values()), reverse=True)
print("\nmean same-GT SER of the August test pages without the worst k pages:", {k: round(st.mean(sm[k:]), 2) for k in (0, 1, 2, 3, 5, 8)})
sm2 = sorted((r["same"] for r in C.values()), reverse=True)
print("same for the paper-split corrected baseline:                        ", {k: round(st.mean(sm2[k:]), 2) for k in (0, 1, 2, 3, 5, 8)})
both = sorted(set(A) & set(C), key=lambda s: int(s.split("_")[1]))
print("\npages that are test pages in BOTH splits:", both)
for p in both: print(f"  {p}: August baseline {A[p]['same']:6.2f} | paper-split corrected baseline {C[p]['same']:6.2f}   (script: {A[p]['script']:.2f} vs {C[p]['script']:.2f})")
if both: print(f"  mean over these {len(both)}: August {st.mean(A[p]['same'] for p in both):.2f} | paper-split corrected {st.mean(C[p]['same'] for p in both):.2f}")
bv = sorted((set(A) | set(AV15)) & (set(C) | set(CV)), key=lambda s: int(s.split("_")[1]))
AA = {**A, **AV15}; CC = {**C, **CV}
print(f"\npages held out (test or validation) in BOTH splits: {len(bv)}")
if bv: print(f"  mean same-GT SER on them: August baseline {st.mean(AA[p]['same'] for p in bv):.2f} | paper-split corrected baseline {st.mean(CC[p]['same'] for p in bv):.2f}")
