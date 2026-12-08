"""Why is chord SER high? CPU only; reads saved test predictions. Runs ON Lambda.
usage: chord_why.py <run> <epoch> [<epoch> ...]"""
import json, sys, re, collections, statistics as st
from pathlib import Path
sys.path.insert(0, "/home/ubuntu/work/FullPageJazzOMR")
from jazzmus.dataset.chord_metrics import extract_spines, extract_tokens_from_mxhm, _edit_distance_align, parse_chord
W = Path("/home/ubuntu/work"); RUN = sys.argv[1]; EPOCHS = [int(x) for x in sys.argv[2:]]
DATA = W / "Jazzmuss_Data_v3"

def chords(text):
    m = extract_spines(text).get("**mxhm", "")
    return [t for t in (extract_tokens_from_mxhm(m) if m else []) if t != "."]
def nst(s): return s.count("linebreak") + 1
def root(c):
    try: return parse_chord(c).root
    except Exception: return None
def kind(c):
    if "(" in c or "/" in c: return "with extension or slash bass"
    q = c.split(":")[1] if ":" in c else ""
    return "plain triad or 7th" if q in ("", "maj", "min", "7", "maj7", "min7") else "other quality"

# chord label frequency in the training pages
freq = collections.Counter(); ntrain = 0
for l in (DATA / "jazzmus_fullpage/splits/train_0.txt").read_text().split("\n"):
    if not l.strip(): continue
    g = DATA / l.split()[1].replace("data/", "", 1)
    if g.exists(): freq.update(chords(g.read_text())); ntrain += 1
print(f"training pages read: {ntrain}; chord occurrences {sum(freq.values())}; distinct chord labels {len(freq)}")
def bucket(c):
    n = freq.get(c, 0)
    return "0 (never in training)" if n == 0 else "1-9" if n < 10 else "10-99" if n < 100 else "100+"

def analyse(d, wrong_pages=None):
    T = collections.Counter(); conf = collections.Counter(); per = {}; byb = collections.defaultdict(lambda: [0, 0]); byk = collections.defaultdict(lambda: [0, 0])
    for p, r in d.items():
        g = chords(r["gt"]); pr = chords(r["pred"]); a = _edit_distance_align(pr, g); pairs = a["aligned_pairs"]
        ok = set()
        c = collections.Counter(n_gt=len(g), n_pred=len(pr))
        for pi, gi in pairs:
            if pr[pi] == g[gi]: c["match"] += 1; ok.add(gi)
            elif root(pr[pi]) == root(g[gi]): c["sub_same_root"] += 1; conf[(g[gi], pr[pi])] += 1
            else: c["sub_other_root"] += 1
        c["del"] = len(g) - len(pairs); c["ins"] = len(pr) - len(pairs)
        assert c["sub_same_root"] + c["sub_other_root"] + c["del"] + c["ins"] == a["edit_distance"], (p, c, a["edit_distance"])
        for i, x in enumerate(g):
            byb[bucket(x)][0] += 1; byb[bucket(x)][1] += i in ok; byk[kind(x)][0] += 1; byk[kind(x)][1] += i in ok
        per[p] = c; T.update(c)
        grp = "all" if wrong_pages is None else ("wrong" if p in wrong_pages else "right")
    return T, per, conf, byb, byk
def line(T):
    n = T["n_gt"]; e = T["sub_same_root"] + T["sub_other_root"] + T["del"] + T["ins"]
    return (f"chords {n}, errors {e} = {100*e/n:.1f}% | right root, wrong quality {100*T['sub_same_root']/n:.1f}% | wrong root {100*T['sub_other_root']/n:.1f}% | "
            f"missing {100*T['del']/n:.1f}% | extra {100*T['ins']/n:.1f}% | predicted chords {T['n_pred']}")
def subset(per, pages):
    T = collections.Counter()
    for p in pages: T.update(per[p])
    return T

base = json.load(open(W / "eval_dump/v3_base_test.json"))["baseline"]
TB, perB, confB, bybB, bykB = analyse(base)
print("\nBASELINE, all 32 pages:  " + line(TB))
pool = collections.Counter(); poolbyb = collections.defaultdict(lambda: [0, 0]); poolbyk = collections.defaultdict(lambda: [0, 0]); poolconf = collections.Counter()
poolR = collections.Counter(); poolW = collections.Counter(); baseR = collections.Counter(); baseW = collections.Counter()
for e in EPOCHS:
    d = json.load(open(W / f"eval_dump/s9_{RUN}_e{e}.json")); d = d[list(d.keys())[0]]
    T, per, conf, byb, byk = analyse(d)
    wrong = [p for p in d if nst(d[p]["gt"]) != nst(d[p]["pred"])]; right = [p for p in d if p not in wrong]
    print(f"MODEL epoch {e}, all pages: " + line(T))
    pool.update(T); poolconf.update(conf); poolR.update(subset(per, right)); poolW.update(subset(per, wrong)); baseR.update(subset(perB, right)); baseW.update(subset(perB, wrong))
    for k, v in byb.items(): poolbyb[k][0] += v[0]; poolbyb[k][1] += v[1]
    for k, v in byk.items(): poolbyk[k][0] += v[0]; poolbyk[k][1] += v[1]
print(f"\nMODEL pooled over {len(EPOCHS)} checkpoints: " + line(pool))
print("  pages with the right staff count: MODEL    " + line(poolR)); print("                                    BASELINE " + line(baseR))
print("  pages with the wrong staff count: MODEL    " + line(poolW)); print("                                    BASELINE " + line(baseW))
print("\nshare of ground-truth chords read exactly right, by how often the chord label occurs in the training pages (model pooled | baseline)")
for k in ["0 (never in training)", "1-9", "10-99", "100+"]:
    m, b = poolbyb[k], bybB[k]
    if b[0]: print(f"  {k:24s} test chords {b[0]:5d} ({100*b[0]/TB['n_gt']:.0f}%) | model {100*m[1]/max(m[0],1):.1f}% | baseline {100*b[1]/b[0]:.1f}%")
print("by chord type")
for k in ["plain triad or 7th", "other quality", "with extension or slash bass"]:
    m, b = poolbyk[k], bykB[k]
    if b[0]: print(f"  {k:30s} test chords {b[0]:5d} ({100*b[0]/TB['n_gt']:.0f}%) | model {100*m[1]/max(m[0],1):.1f}% | baseline {100*b[1]/b[0]:.1f}%")
print("\nmost common right-root, wrong-quality confusions (ground truth -> predicted): MODEL pooled")
print("  " + "; ".join(f"{g}->{p} x{n}" for (g, p), n in poolconf.most_common(14)))
print("BASELINE"); print("  " + "; ".join(f"{g}->{p} x{n}" for (g, p), n in confB.most_common(14)))

# validation history from the progress bar
log = (W / f"logs/{RUN}.log").read_bytes().decode("utf-8", "replace").replace("\r", "\n")
seen = []; last = None
for m in re.finditer(r"curriculum/stage=(\d)\.000, val/loss=([0-9.]+), val/chord_ser=([0-9.]+), val/ser=([0-9.]+)(?:, train/loss_epoch=([0-9.e-]+))?", log):
    k = (int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
    if k != last: seen.append(k + (m.group(5),)); last = k
print("\nvalidation by stage (from the progress bar): checks, val loss first->last, chord SER min / median / last, SER min")
for s in range(1, 10):
    r = [x for x in seen if x[0] == s]
    if r: print(f"  stage {s}: {len(r):3d} checks | val loss {r[0][1]:.3f} -> {r[-1][1]:.3f} | chord SER min {min(x[2] for x in r):.1f}, median {st.median(x[2] for x in r):.1f}, last {r[-1][2]:.1f} | SER min {min(x[3] for x in r):.1f}")
r = [x for x in seen if x[0] == 9]
if len(r) > 40:
    q = len(r) // 4
    for i, name in enumerate(["first", "second", "third", "last"]):
        c = r[i*q:(i+1)*q] if i < 3 else r[3*q:]
        print(f"  stage 9, {name} quarter: val loss {st.mean(x[1] for x in c):.3f} | chord SER {st.mean(x[2] for x in c):.1f} | SER {st.mean(x[3] for x in c):.1f}")
tl = re.findall(r"train/loss_epoch=([0-9.e-]+)", log)
print("  training loss per check, last five distinct: " + " ".join(list(dict.fromkeys(tl))[-5:]))
bv = json.load(open(W / "eval_dump/v3_base_val.json")); bv = bv[list(bv.keys())[0]]
print(f"  baseline on the 16 validation pages: SER {st.mean(v['ser'] for v in bv.values()):.2f}, chord SER {st.mean(v['chord_ser'] for v in bv.values()):.2f}, root SER {st.mean(v['root_ser'] for v in bv.values()):.2f}")
print(f"  baseline on the 32 test pages: chord SER {st.mean(v['chord_ser'] for v in base.values()):.2f}, root SER {st.mean(v['root_ser'] for v in base.values()):.2f}")
