import sys, zipfile, pickle, collections, io
class Stub:
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): pass
def stub_fn(*a, **k): return Stub()
class U(pickle.Unpickler):
    def find_class(self, m, n):
        if m == "collections" and n == "OrderedDict": return collections.OrderedDict
        return stub_fn
    def persistent_load(self, pid): return None
z = zipfile.ZipFile(sys.argv[1]); o = U(io.BytesIO(z.read([n for n in z.namelist() if n.endswith("data.pkl")][0]))).load()
hp = o.get("hyper_parameters", {})
print("epoch", o.get("epoch"), "global_step", o.get("global_step"), "pl", o.get("pytorch-lightning_version"))
print({k: v for k, v in hp.items() if k not in ("w2i", "i2w")}, "vocab", len(hp.get("w2i", {})))
fl = o.get("loops", {}).get("fit_loop", {})
def g(d, *ks):
    for k in ks:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return d
print("train batches/epoch:", g(fl, "epoch_loop.batch_progress", "current"), "| val batches:", g(fl, "epoch_loop.val_loop.batch_progress", "current") or g(fl, "epoch_loop.val_loop.state_dict"), "| epochs:", g(fl, "epoch_progress", "current"))
for s in o.get("lr_schedulers", []):
    print("lr sched:", {k: s[k] for k in ("last_epoch", "_last_lr", "base_lrs", "_step_count") if k in s})
for k, v in o.get("callbacks", {}).items():
    if isinstance(v, dict): print("cb:", k[:60], {kk: vv for kk, vv in v.items() if kk in ("monitor", "dirpath", "best_model_path")})
