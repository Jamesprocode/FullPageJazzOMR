#!/usr/bin/env python
"""CPU-only self-check for token_transfer.patch. Tensors only: no forward pass, no GPU, no data.

It takes the function `transfer_token_layers` out of the PATCHED train.py by its source text (the
training script itself is not imported or run), reproduces the state a fresh start leaves the token
layers in (the shape filter of CurriculumSMTTrainer.on_load_checkpoint), applies the function and
compares tensors with the staff checkpoint.

  python check_token_transfer.py --train_py train_patched.py --staff_ckpt weights/staff_aug.ckpt \
         --page_vocab FullPageJazzOMR_ddp2/vocab/vocab_clw2i.npy [--repo FullPageJazzOMR_ddp2]

--page_vocab: the full-page vocabulary, either the .npy file train.py reads or any full-page checkpoint.
--repo:       optional. Also build the real SMTModelForCausalLM (construction only) and compare all
              360 tensors with the staff checkpoint.
Exit code 0 = every check passed.
"""
import argparse, ast, os, sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True
import numpy as np
import torch

torch.set_num_threads(1)
FAILS = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def load_fn(train_py):
    tree = ast.parse(open(train_py).read())
    node = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "transfer_token_layers"]
    assert node, f"{train_py} has no transfer_token_layers(): is the patch applied?"
    ns = {"torch": torch}
    exec(compile(ast.Module(body=node, type_ignores=[]), train_py, "exec"), ns)
    called = "transfer_token_layers(model, checkpoint, w2i)" in open(train_py).read()
    return ns["transfer_token_layers"], called


def load_vocab(p):
    if p.endswith(".npy"):
        return np.load(p, allow_pickle=True).item()
    return torch.load(p, map_location="cpu", weights_only=False)["hyper_parameters"]["w2i"]


class _Dec(torch.nn.Module):
    def __init__(self, v, d):
        super().__init__()
        self.embedding = torch.nn.Embedding(v, d)           # same classes and shapes as
        self.out_layer = torch.nn.Conv1d(d, v, kernel_size=1)   # jazzmus/model/smt/modeling_smt.py Decoder


class _Stub:
    """Stands for CurriculumSMTTrainer: only .model.decoder.{embedding,out_layer} are touched by the patch."""

    def __init__(self, v, d, seed):
        torch.manual_seed(seed)
        self.model = torch.nn.Module()
        self.model.decoder = _Dec(v, d)


def fresh_start_filter(module, prefix, staff_sd):
    """What load_from_checkpoint does today: CurriculumSMTTrainer.on_load_checkpoint keeps a checkpoint
    tensor only if the model has a tensor of that name with the same shape; the rest stays as constructed."""
    own = {prefix + k: v for k, v in module.state_dict().items()}
    kept = {k: v for k, v in staff_sd.items() if k in own and v.shape == own[k].shape}
    skipped = [k for k in staff_sd if k.startswith(prefix) and k not in kept]
    module.load_state_dict({k[len(prefix):]: v for k, v in kept.items()}, strict=False)
    return kept, skipped


def rows_equal(model, w2i, old_w2i, sd, tokens):
    dec = model.model.decoder
    e = sum(bool(torch.equal(dec.embedding.weight[w2i[t]], sd["model.decoder.embedding.weight"][old_w2i[t]])) for t in tokens)
    w = sum(bool(torch.equal(dec.out_layer.weight[w2i[t]], sd["model.decoder.out_layer.weight"][old_w2i[t]])) for t in tokens)
    b = sum(bool(torch.equal(dec.out_layer.bias[w2i[t]], sd["model.decoder.out_layer.bias"][old_w2i[t]])) for t in tokens)
    return e, w, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_py", required=True)
    ap.add_argument("--staff_ckpt", required=True)
    ap.add_argument("--page_vocab", required=True)
    ap.add_argument("--repo", default=None)
    a = ap.parse_args()

    fn, called = load_fn(a.train_py)
    print(f"[0] patched script {a.train_py}")
    check(called, "train() calls transfer_token_layers(model, checkpoint, w2i)")
    src = open(a.train_py).read()
    check("if resume is None:\n        transfer_token_layers(" in src, "the call is made on a fresh start only (resume is None)")

    staff = torch.load(a.staff_ckpt, map_location="cpu", weights_only=False)
    sd, old_w2i = staff["state_dict"], staff["hyper_parameters"]["w2i"]
    w2i = load_vocab(a.page_vocab)
    V, d = len(w2i), sd["model.decoder.embedding.weight"].shape[1]
    shared = [t for t in w2i if t in old_w2i]
    new = [t for t in w2i if t not in old_w2i]
    dropped = [t for t in old_w2i if t not in w2i]
    used = torch.tensor(sorted(old_w2i.values()))
    print(f"[1] vocabularies: staff {len(old_w2i)} tokens (embedding table {tuple(sd['model.decoder.embedding.weight'].shape)}), "
          f"full-page {V} tokens; shared {len(shared)}, new {new}, staff-only {dropped}; "
          f"shared tokens at the same index in both: {sum(w2i[t] == old_w2i[t] for t in shared)}")

    # ---- A. stand-in token layers, state of a fresh start today ------------------------------------
    print("[A] stand-in token layers (nn.Embedding / nn.Conv1d of the model's shapes)")
    m = _Stub(V, d, seed=1)
    _, skipped = fresh_start_filter(m.model.decoder, "model.decoder.", {k: v for k, v in sd.items() if "embedding.weight" in k and "decoder" in k or "out_layer" in k})
    print(f"    fresh start today skips {skipped} and loads the output layer row for row")
    e0, w0, b0 = rows_equal(m, w2i, old_w2i, sd, shared)
    print(f"    BEFORE the patch: of {len(shared)} shared tokens, rows equal to the staff model's row of the SAME token: "
          f"embedding {e0}, output weight {w0}, output bias {b0}")
    check(e0 == 0 and w0 == sum(w2i[t] == old_w2i[t] for t in shared), "before: embedding 0 rows, output layer only the tokens that happen to share an index")
    sh, nw, dr = fn(m, a.staff_ckpt, w2i)
    e1, w1, b1 = rows_equal(m, w2i, old_w2i, sd, shared)
    print(f"    AFTER the patch : embedding {e1}, output weight {w1}, output bias {b1} of {len(shared)}")
    check(e1 == w1 == b1 == len(shared), "after: every shared token has exactly the staff model's embedding row, output row and bias")
    check(sorted(sh) == sorted(shared) and sorted(nw) == sorted(new) and sorted(dr) == sorted(dropped), "returned token lists are right")
    check(sorted([w2i[t] for t in shared] + [w2i[t] for t in new]) == list(range(V)), "every row of the full-page token layers is set exactly once")
    dec = m.model.decoder
    Wst, Bst, Est = sd["model.decoder.out_layer.weight"], sd["model.decoder.out_layer.bias"], sd["model.decoder.embedding.weight"]
    for t in new:
        j = w2i[t]
        check(torch.allclose(dec.out_layer.weight[j], Wst[used].mean(0), atol=1e-7) and torch.allclose(dec.out_layer.bias[j], Bst[used].mean(), atol=1e-7),
              f"new token {t!r}: output row and bias are the mean over the staff vocabulary (so its logit is the mean logit, never the largest)")
        n_new = float(dec.embedding.weight[j].norm()); lo, hi = float(Est[used].norm(dim=1).min()), float(Est[used].norm(dim=1).max())
        check(bool(torch.isfinite(dec.embedding.weight[j]).all()) and 0.8 * lo <= n_new <= 1.2 * hi,
              f"new token {t!r}: embedding row finite, norm {n_new:.2f} in the range of the staff rows ({lo:.2f}..{hi:.2f})")
    m2 = _Stub(V, d, seed=999)                                # another RNG state, as in another DDP process
    fresh_start_filter(m2.model.decoder, "model.decoder.", {k: v for k, v in sd.items() if "out_layer" in k})
    torch.manual_seed(12345); fn(m2, a.staff_ckpt, w2i)
    check(all(torch.equal(x, y) for x, y in zip(m.model.decoder.state_dict().values(), m2.model.decoder.state_dict().values())),
          "result does not depend on the random state (identical token layers from two differently seeded models)")
    # the test must be able to fail: undo one row and see the comparison notice
    with torch.no_grad():
        t0 = shared[len(shared) // 2]; dec.embedding.weight[w2i[t0]] += 1e-3
    check(rows_equal(m, w2i, old_w2i, sd, shared)[0] == len(shared) - 1, "sanity: a 0.001 change in one row is detected by the comparison")

    # ---- B. the real model class, all tensors ------------------------------------------------------
    if a.repo:
        print("[B] real SMTModelForCausalLM (constructed on CPU, never called)")
        sys.path.insert(0, a.repo)
        from jazzmus.model.smt.configuration_smt import SMTConfig
        from jazzmus.model.smt.modeling_smt import SMTModelForCausalLM
        hp = staff["hyper_parameters"]
        i2w = {i: t for t, i in w2i.items()}
        torch.manual_seed(42)
        smt = SMTModelForCausalLM(SMTConfig(maxh=32, maxw=32, maxlen=64, out_categories=V, padding_token=w2i["<pad>"], in_channels=1,
                                            w2i=w2i, i2w=i2w, d_model=hp["d_model"], dim_ff=hp["dim_ff"], attn_heads=4,
                                            num_dec_layers=hp["num_dec_layers"], use_flash_attn=True))
        holder = type("M", (), {})(); holder.model = smt
        kept, skipped = fresh_start_filter(smt, "model.", sd)
        print(f"    fresh start today: {len(kept)} of {len(sd)} checkpoint tensors loaded by shape; skipped: {skipped}")
        check(skipped == ["model.decoder.embedding.weight"], "the only tensor skipped today is the embedding table (as in the training log)")
        own = {"model." + k: v for k, v in smt.state_dict().items()}
        check(set(own) == set(sd), "model and staff checkpoint have the same tensor names")
        w_before = rows_equal(holder, w2i, old_w2i, sd, shared)
        fn(holder, a.staff_ckpt, w2i)
        own = {"model." + k: v for k, v in smt.state_dict().items()}
        token_keys = {"model.decoder.embedding.weight", "model.decoder.out_layer.weight", "model.decoder.out_layer.bias"}
        same = [k for k in sd if k not in token_keys and torch.equal(own[k], sd[k])]
        check(len(same) == len(sd) - 3, f"all {len(sd) - 3} non-token tensors (encoder, decoder layers) are bit-identical to the staff checkpoint ({len(same)} are)")
        e2, w2, b2 = rows_equal(holder, w2i, old_w2i, sd, shared)
        print(f"    shared-token rows equal to the staff model's: before {w_before} -> after ({e2}, {w2}, {b2}) of {len(shared)}")
        check(e2 == w2 == b2 == len(shared), "real model: every shared token's embedding row, output row and bias equal the staff model's")
        n_staff_used = sum(v.numel() for k, v in sd.items() if k not in token_keys) + (Est[used].numel() + Wst.numel() + Bst.numel())
        n_carried = sum(sd[k].numel() for k in same) + len(shared) * (d + d + 1)
        print(f"    staff parameters in use: {n_staff_used:,}; carried into the full-page model after the patch: {n_carried:,} "
              f"({100.0 * n_carried / n_staff_used:.3f}%); the rest is the staff-only token(s) {dropped}")

    print("\nRESULT:", "ALL CHECKS PASSED" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
