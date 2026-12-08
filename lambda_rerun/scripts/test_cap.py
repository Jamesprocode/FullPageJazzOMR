import sys, types, os
sys.argv = ["x"]; os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "."); import importlib.util
spec = importlib.util.spec_from_file_location("train_mod", "train.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
class DS:
    def set_stage_direct(self, s): self.s = s
    def __len__(self): return 100
class CK: save_top_k = 0
class Tr:
    def __init__(self): self.callback_metrics = {}; self.world_size = 1; self.should_stop = False; self.current_epoch = 0; self.is_global_zero = True; self.saved = []
    def save_checkpoint(self, p): self.saved.append(p)
class PL:
    device = "cpu"
    def set_stage(self, s): pass
def run(seq, thr):
    cb = m.DynamicCurriculumAdvancer(train_set=DS(), val_set=DS(), best_ckpt=CK(), weights_dir="/tmp/capt", fold=0, num_cl_stages=9, ser_threshold=thr, patience=3, final_patience=10)
    tr = Tr()
    for i, v in enumerate(seq):
        tr.callback_metrics["val/ser"] = v; cb.on_validation_epoch_end(tr, PL())
        if tr.should_stop: return f"stopped after {i + 1} validations at stage {cb._stage}"
    return f"not stopped; stage {cb._stage}"
print("stuck above 25:", run([40, 30, 28, 27] + [28] * 12, 25.0))
print("same scores, threshold 100:", run([40, 30, 28, 27] + [28] * 12, 100.0))
