"""Safely read non-tensor metadata of a Lightning checkpoint: tensors/storages are replaced by stubs
(no torch import, no arbitrary class construction)."""
import sys, zipfile, pickle, collections, json
class Stub:
    def __init__(self, *a, **k): self.a = a
    def __repr__(self): return "<tensor>"
    def __setstate__(self, s): pass
def stub_fn(*a, **k): return Stub()
class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict": return collections.OrderedDict
        if module == "builtins" and name in ("set", "frozenset", "slice", "tuple", "list", "dict"): return getattr(__builtins__, name) if not isinstance(__builtins__, dict) else __builtins__[name]
        return stub_fn
    def persistent_load(self, pid): return None
z = zipfile.ZipFile(sys.argv[1])
raw = z.read([n for n in z.namelist() if n.endswith('data.pkl')][0])
import io
obj = SafeUnpickler(io.BytesIO(raw)).load()
print("top-level keys:", list(obj.keys()))
print("epoch:", obj.get("epoch"), " global_step:", obj.get("global_step"), " pl version:", obj.get("pytorch-lightning_version"))
hp = obj.get("hyper_parameters", {})
for k, v in hp.items():
    if k in ("w2i", "i2w"):
        print(k, "size", len(v))
    else:
        print(k, "=", v)
cb = obj.get("callbacks", {})
for k, v in cb.items():
    print("callback:", k)
    if isinstance(v, dict):
        for kk, vv in v.items(): print("   ", kk, "=", vv)
sd = obj.get("state_dict", {})
print("state_dict entries:", len(sd))
