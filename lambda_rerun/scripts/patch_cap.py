"""Add a stop rule to the curriculum: if a stage's best validation SER is still at or above the threshold after
STALL_PATIENCE validations without a new best, stop the run. With the old threshold of 100 it never fires.
Run inside the code copy."""
from pathlib import Path
p = Path("train.py"); s = p.read_text()
def sub(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:60])
    s = s.replace(old, new)
sub("class DynamicCurriculumAdvancer(Callback):\n", "class DynamicCurriculumAdvancer(Callback):\n    STALL_PATIENCE = 10   # validations without a new stage best, while the best is still >= ser_threshold\n\n", ) if False else None
sub("        if val_ser < self.ser_threshold:\n            if val_ser < self._stage_best_ser:",
    "        # stop rule: the stage cannot get under the threshold\n"
    "        if val_ser < getattr(self, \"_stage_min\", float(\"inf\")):\n"
    "            self._stage_min, self._stage_stall = val_ser, 0\n"
    "        else:\n"
    "            self._stage_stall = getattr(self, \"_stage_stall\", 0) + 1\n"
    "        if self._stage_min >= self.ser_threshold and self._stage_stall >= 10:\n"
    "            print(f\"  ── STOP: stage {self._stage} best val/ser={self._stage_min:.2f} stayed at or above \"\n"
    "                  f\"{self.ser_threshold:.2f} for {self._stage_stall} validations without improving ──\")\n"
    "            trainer.should_stop = True\n"
    "            return\n"
    "        if val_ser < self.ser_threshold:\n            if val_ser < self._stage_best_ser:")
sub("            self._epochs_below = 0\n            self._stage_best_ser = float(\"inf\")\n            self._stage_best_ckpt = None\n",
    "            self._epochs_below = 0\n            self._stage_best_ser = float(\"inf\")\n            self._stage_best_ckpt = None\n"
    "            self._stage_min, self._stage_stall = float(\"inf\"), 0\n")
sub("                    trainer.should_stop = True\n            return\n",
    "                    trainer.should_stop = True\n"
    "            if self._best_ser >= self.ser_threshold and self._no_improve >= 10:\n"
    "                print(f\"  ── STOP: final-stage best val/ser={self._best_ser:.2f} stayed at or above \"\n"
    "                      f\"{self.ser_threshold:.2f} for {self._no_improve} validations without improving ──\")\n"
    "                trainer.should_stop = True\n"
    "            return\n")
p.write_text(s); print("stop rule added")
