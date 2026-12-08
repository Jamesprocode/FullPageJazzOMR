"""Make eval_env.py: the paper's eval_for_significance.py with its hard-coded paths read from the environment.
Nothing else in the evaluation code is changed."""
import re
src = open("eval_for_significance.py").read()
start = src.index("BASELINE_YOLO   = Path(")
end = src.index("FULLPAGE_FOLD")
new = '''import os as _os, json as _json
_D = Path(_os.environ["EV_DATA"])
BASELINE_YOLO   = Path(_os.environ["EV_YOLO"])
BASELINE_SMT    = Path(_os.environ["EV_BASE_SMT"])

TEST_SPLIT_FILE = _D / "jazzmus_fullpage" / "splits" / "test_0.txt"
DATA_BASE_DIR   = _D

CHECKPOINTS = {k: Path(v) for k, v in _json.loads(_os.environ["EV_CKPTS"]).items()}

FULLPAGE_DATA_PATH = str(_D / "jazzmus_fullpage")
'''
out = src[:start] + new + src[end:]
assert out.count("/home/hice1") == 0, "a hard-coded ICE path is left"
open("eval_env.py", "w").write(out)
print("eval_env.py written;", len(src.splitlines()), "->", len(out.splitlines()), "lines")
