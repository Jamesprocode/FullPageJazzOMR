"""Run the paper's evaluation (eval_env.py = eval_for_significance.py with env paths) and also save, for every
page and system, the predicted text and the ground-truth text it was scored against. No evaluation logic is changed.
env: EV_DATA EV_YOLO EV_BASE_SMT EV_CKPTS (json) EV_OUT (json path) [EV_SPLIT=test|val] [EV_SKIP_BASELINE=1]"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
import eval_env as E

split = os.environ.get("EV_SPLIT", "test")
if split != "test":                                   # validation pages: used only to choose a checkpoint
    E.TEST_SPLIT_FILE = Path(os.environ["EV_DATA"]) / "jazzmus_fullpage" / "splits" / f"{split}_0.txt"
    _FPD = E.FullPageDataset
    E.FullPageDataset = lambda data_path, split, fold: _FPD(data_path=data_path, split=os.environ["EV_SPLIT"], fold=fold)

store, cur = {}, {"sys": None}
_orig = E.per_page_record
def _capture(pred_full, gt_full):
    rec = _orig(pred_full, gt_full)
    store[cur["sys"]].append({"pred": pred_full, "gt": gt_full})
    return rec
E.per_page_record = _capture

E._require_cuda()
out = {}
def run(name, fn):
    cur["sys"] = name; store[name] = []
    recs = fn()
    assert len(recs) == len(store[name]), (name, len(recs), len(store[name]))
    out[name] = {page: {**{k: v for k, v in r.items() if k != "page_name"}, **s} for (page, r), s in zip(recs.items(), store[name])}
    m = {k: sum(r[k] for r in recs.values()) / len(recs) for k in E.METRIC_KEYS}
    print(f"RESULT {name} [{split}, {len(recs)} pages] " + " ".join(f"{k}={v:.2f}" for k, v in m.items()), flush=True)
if os.environ.get("EV_SKIP_BASELINE") != "1":
    run("baseline", E.baseline_records)
for name, path in E.CHECKPOINTS.items():
    run(name, lambda p=path: E.fullpage_records(p, 4))
Path(os.environ["EV_OUT"]).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(os.environ["EV_OUT"], "w"))
print("wrote", os.environ["EV_OUT"], flush=True)
