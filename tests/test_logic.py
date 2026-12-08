"""CPU-only checks of the corrected re-run's control logic. No model, no data, no GPU."""
import os, sys, types, tempfile, importlib.util, collections
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
torch.set_num_threads(1)
import gin
gin.enter_interactive_mode()      # the test loads two versions of train.py, which register the same names

def load(path, name):
    d = os.path.dirname(path); sys.path.insert(0, d); cwd = os.getcwd(); os.chdir(d)
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    os.chdir(cwd); sys.path.remove(d)
    for k in [k for k in sys.modules if k.startswith(("datasets", "jazzmus"))]: del sys.modules[k]
    return m
NEW = load("/home/ubuntu/work/FullPageJazzOMR_fix/train.py", "train_new")
OLD = load("/home/ubuntu/work/FullPageJazzOMR_ddp2/train.py", "train_old")
FAIL = []
def check(c, msg):
    print(("  PASS  " if c else "  FAIL  ") + msg)
    if not c: FAIL.append(msg)

class DS:
    def __init__(self): self.stage = 1
    def set_stage_direct(self, k): self.stage = k
    def __len__(self): return 475 * self.stage
class Mod:
    device = "cpu"
    def __init__(self): self.loaded = None
    def set_stage(self, k): self.k = k
    def set_stage_calculator(self, f): pass
    def load_state_dict(self, sd): self.loaded = sd
class Tr:
    def __init__(self):
        self.callback_metrics = {}; self.saved = []; self.should_stop = False; self.world_size = 1; self.is_global_zero = True
        self.current_epoch = 0; self.global_step = 0; self.optimizers = []; self.lr_scheduler_configs = []; self.sanity_checking = False
        self.strategy = types.SimpleNamespace(barrier=lambda name: None); self.fit_loop = types.SimpleNamespace(max_batches=0)
        self.train_dataloader = types.SimpleNamespace(batch_size=2)
    def save_checkpoint(self, p): self.saved.append((p, self.current_epoch)); torch.save({"state_dict": {"epoch": self.current_epoch}}, p)

def make(mod, d, **kw):
    cb = mod.DynamicCurriculumAdvancer(train_set=DS(), val_set=DS(), best_ckpt=types.SimpleNamespace(save_top_k=0), weights_dir=d, fold=0,
                                       num_cl_stages=9, ser_threshold=25.0, patience=5, final_patience=1000)
    for k, v in kw.items(): setattr(cb, k, v)
    return cb
def feed(cb, vals, hook="on_validation_end", lag=False):
    """lag=True imitates the old timing: the hook sees the previous validation's score."""
    tr, m = Tr(), Mod(); hist = []
    prev = None
    for e, v in enumerate(vals):
        tr.current_epoch = e; tr.global_step = (e + 1) * 100
        if lag:
            if prev is not None: tr.callback_metrics["val/ser"] = prev
        else:
            tr.callback_metrics["val/ser"] = v
        getattr(cb, hook)(tr, m); prev = v
        hist.append((cb._stage, tr.should_stop))
        if hasattr(cb, "_clear_ser") and cb._clear_ser: tr.callback_metrics.pop("val/ser", None); cb._clear_ser = False; prev = None if lag else prev
    return tr, m, hist

with tempfile.TemporaryDirectory() as d:
    # A. new rule: the stage ends 5 checks after (and including) the first check under 25; best check restored
    cb = make(NEW, d, advance_after_pass=5, decide_on_current_check=True, steps_per_check=1790)
    tr, m, hist = feed(cb, [30, 24, 26, 22, 31, 23, 40])
    check([h[0] for h in hist] == [1, 1, 1, 1, 1, 2, 2], f"A: advance exactly at the 5th check counted from the first one under 25 (stages {[h[0] for h in hist]})")
    check(m.loaded == {"epoch": 3}, f"A: weights restored are those of the best check (22, epoch 3), an earlier one: {m.loaded}")
    check(os.path.exists(os.path.join(d, "pagecrop_fold0_stage1.ckpt")) and not os.path.exists(os.path.join(d, "pagecrop_fold0_stage1_best.ckpt")), "A: stage checkpoint written, temporary best file removed")
    check(torch.load(os.path.join(d, "pagecrop_fold0_stage1.ckpt"))["state_dict"] is not None, "A: stage checkpoint readable")
with tempfile.TemporaryDirectory() as d:
    # A2. best check is before the first pass? (a check above the threshold can still be the stage best only if nothing passes; here best is the passing one)
    cb = make(NEW, d, advance_after_pass=5, decide_on_current_check=True, steps_per_check=1790)
    tr, m, hist = feed(cb, [20, 21, 22, 23, 24])
    check([h[0] for h in hist] == [1, 1, 1, 1, 2] and m.loaded == {"epoch": 0}, f"A2: first check passes -> stage ends at check 5, best = first check ({[h[0] for h in hist]}, {m.loaded})")
with tempfile.TemporaryDirectory() as d:
    # A3. the check that ends the stage is itself the best: no re-read of the file (in 4-GPU mode another process may
    # still be writing it); the stage checkpoint holds the current weights and the temporary file is removed
    cb = make(NEW, d, advance_after_pass=5, decide_on_current_check=True, steps_per_check=1000)
    tr, m, hist = feed(cb, [24, 23, 22, 21, 20, 30])
    check([h[0] for h in hist] == [1, 1, 1, 1, 2, 2] and m.loaded is None, f"A3: stage ends at check 5, nothing re-read ({[h[0] for h in hist]}, loaded={m.loaded})")
    check(torch.load(os.path.join(d, "pagecrop_fold0_stage1.ckpt"))["state_dict"] == {"epoch": 4} and not os.path.exists(os.path.join(d, "pagecrop_fold0_stage1_best.ckpt")), "A3: stage checkpoint = weights of the best (current) check; temporary file removed")
with tempfile.TemporaryDirectory() as d:
    # H1. author's rule: 3 checks in a row without a new best, counted once the best is under 25; a check above 25
    # does not restart the count; a new best does
    cb = make(NEW, d, advance_patience=3, advance_max_checks=15, decide_on_current_check=True, steps_per_check=1000)
    tr, m, hist = feed(cb, [40, 30, 26, 24, 25.5, 23, 22, 22.5, 26, 22.2, 50])
    check([h[0] for h in hist] == [1] * 9 + [2, 2] and m.loaded == {"epoch": 6}, f"H1: ends at the 3rd check without a new best (one of them above 25), best check (22, epoch 6) restored ({[h[0] for h in hist]}, {m.loaded})")
with tempfile.TemporaryDirectory() as d:
    # H2. still improving -> the stage keeps going; the ceiling ends it; the ending check is the best one (no re-read)
    cb = make(NEW, d, advance_patience=3, advance_max_checks=6, decide_on_current_check=True, steps_per_check=1000)
    tr, m, hist = feed(cb, [30, 24, 23, 22, 21, 20, 19, 18])
    check([h[0] for h in hist] == [1, 1, 1, 1, 1, 1, 2, 2] and m.loaded is None, f"H2: improving every check: not cut by the patience, ended by the ceiling of 6 checks after the first pass ({[h[0] for h in hist]})")
    check(torch.load(os.path.join(d, "pagecrop_fold0_stage1.ckpt"))["state_dict"] == {"epoch": 6}, "H2: stage checkpoint = weights of the last (best) check")
with tempfile.TemporaryDirectory() as d:
    # H3. best never under 25: no advance, however long it stalls; the 25% stop rule ends the run
    cb = make(NEW, d, advance_patience=3, advance_max_checks=15, decide_on_current_check=True, steps_per_check=1000)
    tr, m, hist = feed(cb, [30, 29] + [31] * 12)
    first_stop = [i for i, h in enumerate(hist) if h[1]][0]
    check(all(h[0] == 1 for h in hist) and first_stop == 11, f"H3: no advance while the best is at or above 25; stop rule fires at index {first_stop}")
with tempfile.TemporaryDirectory() as d:
    # H4. the one-GPU test's stage-2 curve, taken every 3rd check (about 1000 steps): the rule must not cut it early
    seq = [40.22, 26.85, 26.99, 24.37, 21.64, 24.95, 20.91, 16.32, 17.0, 16.9, 16.8]
    cb = make(NEW, d, advance_patience=3, advance_max_checks=15, decide_on_current_check=True, steps_per_check=1000)
    tr, m, hist = feed(cb, seq)
    check([h[0] for h in hist] == [1] * 10 + [2] and m.loaded == {"epoch": 7}, f"H4: stage runs through its improving phase and keeps the 16.32 check ({[h[0] for h in hist]}, {m.loaded})")
with tempfile.TemporaryDirectory() as d:
    # B. stop rule unchanged: the stage never gets under 25 -> stop after 10 checks without a new minimum
    cb = make(NEW, d, advance_after_pass=5, decide_on_current_check=True, steps_per_check=1790)
    tr, m, hist = feed(cb, [30, 29] + [31] * 12)
    first_stop = [i for i, h in enumerate(hist) if h[1]][0]
    check(first_stop == 11 and hist[first_stop][0] == 1, f"B: stop at the 10th check after the stage minimum when it never passes 25 (index {first_stop})")
with tempfile.TemporaryDirectory() as d:
    # C. sanity-check validation and the epoch-end hook do not decide in the new mode
    cb = make(NEW, d, advance_after_pass=5, decide_on_current_check=True, steps_per_check=1790)
    tr, m = Tr(), Mod(); tr.callback_metrics["val/ser"] = 10.0; tr.sanity_checking = True
    cb.on_validation_end(tr, m); tr.sanity_checking = False
    cb._check_replicas = lambda *a: None; cb.on_validation_epoch_end(tr, m)
    check(cb._epochs_below == 0 and not tr.saved, "C: no decision during the sanity check or in on_validation_epoch_end")
with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
    # D. with the extras off, the new file behaves exactly like the code in use (old timing: previous score)
    seq = [30, 24, 23, 26, 23.5, 24, 24.5, 23.2, 23.9, 24.1, 23.3, 23.8, 24.0, 23.9, 28, 22, 22.5, 23, 22.9, 22.8, 22.7, 25.5, 24, 23, 22.9, 22.95, 23.1, 23.3]
    a = make(NEW, d1); a._check_replicas = lambda *x: None
    b = make(OLD, d2); b._check_replicas = lambda *x: None
    ta, ma, ha = feed(a, seq, hook="on_validation_epoch_end", lag=True); tb, mb, hb = feed(b, seq, hook="on_validation_epoch_end", lag=True)
    check(ha == hb and [e for _, e in ta.saved] == [e for _, e in tb.saved], f"D: defaults reproduce the code in use on a 28-check sequence (stages {sorted(set(h[0] for h in ha))})")
with tempfile.TemporaryDirectory() as d:
    # E. final stage: every check writes final_epoch<E>.ckpt; the 25% rule stops after 10 checks without improvement at or above 25
    cb = make(NEW, d, advance_after_pass=5, decide_on_current_check=True, steps_per_check=1790); cb._stage = 9; cb._at_final = True
    tr, m, hist = feed(cb, [22, 21, 23, 24])
    check(sorted(os.listdir(d)) == [f"final_epoch{e:05d}.ckpt" for e in range(4)], f"E: one final_epoch file per check, starting with the first ({sorted(os.listdir(d))})")
    check(not tr.should_stop, "E: no stop while the best is under 25")
# F. sampler: fixed-size epochs made of successive shuffled passes, split across processes
ds = DS(); ds.stage = 1
S = NEW.DynamicDistributedSampler
per = [list(S(ds, num_replicas=4, rank=r, seed=42, epoch_samples=3580)) for r in range(4)]
allidx = [i for p in per for i in p]; cnt = collections.Counter(allidx)
check(all(len(p) == 3580 for p in per) and len(S(ds, 4, 0, epoch_samples=3580)) == 3580, "F: every process gets steps_per_check x batch samples")
check(set(cnt) == set(range(475)) and max(cnt.values()) - min(cnt.values()) <= 1, f"F: every sample of the stage list is drawn equally often (min {min(cnt.values())}, max {max(cnt.values())})")
s0 = S(ds, 4, 0, seed=42, epoch_samples=3580); e0 = list(s0); s0.set_epoch(1); e1 = list(s0)
check(e0 != e1, "F: a different order every epoch")
s1 = S(ds, 1, 0, seed=42, epoch_samples=2400); check(len(list(s1)) == 2400, "F: single-GPU mode (one process) works")
old = list(OLD.DynamicDistributedSampler(ds, num_replicas=4, rank=1, seed=42)); new = list(S(ds, num_replicas=4, rank=1, seed=42))
check(old == new, "F: with epoch_samples off the sampler is unchanged")
v_old = list(OLD.DynamicDistributedSampler(ds, 4, 2, shuffle=False)); v_new = list(S(ds, 4, 2, shuffle=False)); check(v_old == v_new, "F: validation split unchanged")
# G. learning-rate override
cb = make(NEW, tempfile.mkdtemp(), lr_override=2.5e-5)
opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=5e-5)
import transformers
sch = transformers.get_constant_schedule_with_warmup(opt, num_warmup_steps=150)
for _ in range(500): opt.step(); sch.step()
tr = Tr(); tr.optimizers = [opt]; tr.lr_scheduler_configs = [types.SimpleNamespace(scheduler=sch)]
cb.on_train_start(tr, Mod()); l0 = opt.param_groups[0]["lr"]; opt.step(); sch.step(); l1 = opt.param_groups[0]["lr"]
check(abs(l0 - 2.5e-5) < 1e-12 and abs(l1 - 2.5e-5) < 1e-12, f"G: learning rate is 2.5e-5 right after the override and after the next scheduler step ({l0:.2e}, {l1:.2e})")
# G2. learning-rate decay at the final stage: starts at the overridden rate, half-way is 55%, ends at 10% and stays;
#     a restart continues the same curve
d = tempfile.mkdtemp()
cb = make(NEW, d, lr_override=2.5e-5, lr_decay_steps=1000, lr_decay_floor=0.1)
opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=5e-5)
sch = transformers.get_constant_schedule_with_warmup(opt, num_warmup_steps=150)
for _ in range(500): opt.step(); sch.step()
tr = Tr(); tr.optimizers = [opt]; tr.lr_scheduler_configs = [types.SimpleNamespace(scheduler=sch)]; tr.global_step = 500
cb.on_train_start(tr, Mod()); lrs = [opt.param_groups[0]["lr"]]
for _ in range(1500): opt.step(); sch.step(); lrs.append(opt.param_groups[0]["lr"])
check(abs(lrs[0] - 2.5e-5) < 1e-12 and abs(lrs[500] - 0.55 * 2.5e-5) < 1e-9 and abs(lrs[1000] - 2.5e-6) < 1e-12 and abs(lrs[1500] - 2.5e-6) < 1e-12 and all(a >= b - 1e-15 for a, b in zip(lrs, lrs[1:])),
      f"G2: decay 2.5e-5 -> half-way {lrs[500]:.3e} -> end {lrs[1000]:.3e}, then constant {lrs[1500]:.3e}; never rises")
cb2 = make(NEW, d, lr_override=2.5e-5, lr_decay_steps=1000, lr_decay_floor=0.1)     # a restart at step 1100 (700 steps into the decay... here 600)
opt2 = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=5e-5); sch2 = transformers.get_constant_schedule_with_warmup(opt2, num_warmup_steps=150)
for _ in range(1100): opt2.step(); sch2.step()
tr2 = Tr(); tr2.optimizers = [opt2]; tr2.lr_scheduler_configs = [types.SimpleNamespace(scheduler=sch2)]; tr2.global_step = 1100
cb2.on_train_start(tr2, Mod())
check(abs(opt2.param_groups[0]["lr"] - lrs[600]) < 1e-12, f"G2: after a restart the rate continues the same curve ({opt2.param_groups[0]['lr']:.3e} = {lrs[600]:.3e})")
cb3 = make(NEW, tempfile.mkdtemp(), lr_override=None, lr_decay_steps=0)
opt3 = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=5e-5); sch3 = transformers.get_constant_schedule_with_warmup(opt3, num_warmup_steps=150)
for _ in range(300): opt3.step(); sch3.step()
tr3 = Tr(); tr3.optimizers = [opt3]; tr3.lr_scheduler_configs = [types.SimpleNamespace(scheduler=sch3)]
cb3.on_train_start(tr3, Mod()); opt3.step(); sch3.step()
check(abs(opt3.param_groups[0]["lr"] - 5e-5) < 1e-12, "G2: with the decay off nothing changes (stages 1-8)")
print("\nALL PASSED" if not FAIL else f"\n{len(FAIL)} FAILED: {FAIL}")
sys.exit(1 if FAIL else 0)
