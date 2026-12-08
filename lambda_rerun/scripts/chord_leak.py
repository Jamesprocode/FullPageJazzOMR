"""Why did the submitted (leaked) model have better chord metrics? CPU only; reads saved test predictions on the
paper's split. Runs ON Lambda."""
import json, sys, collections, statistics as st
from pathlib import Path
sys.path.insert(0, "/home/ubuntu/work/FullPageJazzOMR")
from jazzmus.dataset.chord_metrics import extract_spines, extract_tokens_from_mxhm, _edit_distance_align, parse_chord
W = Path("/home/ubuntu/work"); DATA = W / "Jazzmuss_Data"

def chords(text):
    m = extract_spines(text).get("**mxhm", "")
    return [t for t in (extract_tokens_from_mxhm(m) if m else []) if t != "."]
def kern(text):
    return [l.split("\t")[0] for l in text.split("\n") if l.strip() and not l.startswith("!")]
def root(c):
    try: return parse_chord(c).root
    except Exception: return None
def kind(c):
    if "(" in c or "/" in c: return "with extension or slash bass"
    q = c.split(":")[1] if ":" in c else ""
    return "plain triad or 7th" if q in ("", "maj", "min", "7", "maj7", "min7") else "other quality"
def pages(split_file, base):
    out = {}
    for l in split_file.read_text().split("\n"):
        if l.strip():
            g = base / l.split()[1].replace("data/", "", 1)
            if g.exists(): out[g.stem] = g.read_text()
    return out
hw_train = pages(DATA / "jazzmus_fullpage/splits/train_0.txt", DATA)
freq = collections.Counter()
for t in hw_train.values(): freq.update(chords(t))
# synthetic pages that were in the submitted model's training
syn_dir = DATA / "jazzmus_synthetic"
print("synthetic dir:", sorted(p.name for p in syn_dir.iterdir())[:6], "| split files:", sorted(p.name for p in (syn_dir / "splits").iterdir())[:6])
syn = {p.stem: p.read_text() for p in (syn_dir / "gt").glob("*.txt")}
syn_chords = collections.defaultdict(list)
for k, t in syn.items(): syn_chords[tuple(chords(t))].append(k)
hw_chords = collections.defaultdict(list)
for k, t in hw_train.items(): hw_chords[tuple(chords(t))].append(k)
print(f"handwritten training pages {len(hw_train)}, chord occurrences {sum(freq.values())}, distinct labels {len(freq)}; synthetic pages on disk {len(syn)}")
def bucket(c):
    n = freq.get(c, 0)
    return "0 (never)" if n == 0 else "1-9" if n < 10 else "10-99" if n < 100 else "100+"

def analyse(d):
    T = collections.Counter(); per = {}; byb = collections.defaultdict(lambda: [0, 0]); byk = collections.defaultdict(lambda: [0, 0])
    for p, r in d.items():
        g = chords(r["gt"]); pr = chords(r["pred"]); a = _edit_distance_align(pr, g); pairs = a["aligned_pairs"]; ok = set()
        c = collections.Counter(n_gt=len(g), n_pred=len(pr))
        for pi, gi in pairs:
            if pr[pi] == g[gi]: c["match"] += 1; ok.add(gi)
            elif root(pr[pi]) == root(g[gi]): c["sub_same_root"] += 1
            else: c["sub_other_root"] += 1
        c["del"] = len(g) - len(pairs); c["ins"] = len(pr) - len(pairs)
        for i, x in enumerate(g):
            byb[bucket(x)][0] += 1; byb[bucket(x)][1] += i in ok; byk[kind(x)][0] += 1; byk[kind(x)][1] += i in ok
        per[p] = c; T.update(c)
    return T, per, byb, byk
def line(T):
    n = T["n_gt"]; e = T["sub_same_root"] + T["sub_other_root"] + T["del"] + T["ins"]
    return (f"chords {n}, errors {e} = {100*e/n:.1f}% | right root, wrong quality {100*T['sub_same_root']/n:.1f}% | wrong root {100*T['sub_other_root']/n:.1f}% | "
            f"missing {100*T['del']/n:.1f}% | extra {100*T['ins']/n:.1f}%")

d = json.load(open(W / "eval_dump/clean_base_and_submitted.json"))
sysd = {"SUBMITTED model (leaked)": d["r100"], "BASELINE, clean staff model": d["baseline"]}
ctrl = json.load(open(W / "eval_dump/base_staff_ctrl.json"))["baseline"]
res = {k: analyse(v) for k, v in sysd.items()}
print("\nthe paper's 32 test pages, all chords pooled")
for k, (T, per, byb, byk) in res.items(): print(f"  {k:30s} " + line(T))
print("\nshare of test chords read exactly right, by how often the label occurs in the 245 handwritten training pages")
for b in ["0 (never)", "1-9", "10-99", "100+"]:
    print(f"  {b:10s} " + " | ".join(f"{k.split(',')[0].split(' (')[0]}: {100*r[2][b][1]/max(r[2][b][0],1):.1f}% of {r[2][b][0]}" for k, r in res.items()))
print("by chord type")
for b in ["plain triad or 7th", "other quality", "with extension or slash bass"]:
    print(f"  {b:30s} " + " | ".join(f"{k.split(',')[0].split(' (')[0]}: {100*r[3][b][1]/max(r[3][b][0],1):.1f}% of {r[3][b][0]}" for k, r in res.items()))

# which test pages have their exact chord sequence on a synthetic page / a handwritten training page
gt = {p: r["gt"] for p, r in d["r100"].items()}
twin_syn = {p for p, t in gt.items() if tuple(chords(t)) in syn_chords}
twin_hw = {p for p, t in gt.items() if tuple(chords(t)) in hw_chords}
print(f"\ntest pages whose full chord sequence is identical to a synthetic page on disk: {len(twin_syn)} of {len(gt)}; to a handwritten training page: {len(twin_hw)}")
print("  without a synthetic twin:", sorted(set(gt) - twin_syn))
for name, grp in [("pages with a synthetic twin", twin_syn), ("pages without", set(gt) - twin_syn)]:
    if not grp: continue
    for k, (T, per, byb, byk) in res.items():
        S = collections.Counter()
        for p in grp: S.update(per[p])
        print(f"  {name:28s} {k:30s} " + line(S))
print("\npage-mean scores (paper's script) for reference")
for k, v in list(sysd.items()) + [("BASELINE, staff model with the same amount of data removed but the held-out songs kept", ctrl)]:
    print(f"  {k}: " + " ".join(f"{m}={st.mean(x[m] for x in v.values()):.2f}" for m in ["cer", "ser", "ler", "kern_ser", "root_ser", "chord_ser"]))
# melody (kern) errors of the submitted model vs baseline on the same pages, to show what the leak did not help
