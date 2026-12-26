"""Checkpoint selection: what does each protocol pick, and does it matter?

Dirichlet FM early-stops on `val_fxd_generated_to_allseqs` -- pooled FBD between generated
sequences and the validation set, in the released classifier's embedding -- and with
--subset_train_as_val that "validation set" is a random subset of TRAIN. Our DFM checkpoints
were never selected on any distribution metric at all, so every published comparison has a
model-selection asymmetry on top of everything else.

This sweeps checkpoints and scores each one two ways:

  THEIR RULE   pooled over classes, reference = random subset of TRAIN, released classifier
  OUR RULE     per class, reference = VALID split, validated classifier, matched n

and then reports both selections on TEST, which is never used for selection. Selecting on a
split and reporting on the same split fits the number you report; keeping test clean is the
whole point of the split.

  python evaluation/ckpt_select.py --ckpt_glob 'checkpoints/cond_uniform_flybrain_epoch_*.pth' \
      --clf_released "$FBCLF" --clf_validated checkpoints/fb_oracle_val.ckpt \
      --out_dir output_samples/ckpt_sweep --out_csv ckpt_select.csv

Samples are cached in --out_dir, so re-running is cheap and you can add checkpoints later.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import csv
import glob
import os
import re
import time

import numpy as np
import torch

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver

from utils.dgm_utils import classifier_outputs, fbd_fixed, fbd_legacy, load_base_dfm, load_classifier, load_split


def epoch_of(path):
    m = re.search(r"epoch[_-]?(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def sample_ckpt(ckpt, a, dev, cache_dir):
    """Sample a.n_samples sequences per class at gamma=1. Cached per checkpoint."""
    from architectures.models import WrappedModel          # the same CFG wrapper used for every other sweep
    tag = f"ep{epoch_of(ckpt)}"
    out = {}
    missing = [c for c in a.classes
               if not os.path.exists(os.path.join(cache_dir, f"{tag}_class{c}.npy"))]
    if missing:
        vocab = 4 + (1 if a.source == "mask" else 0)
        base = load_base_dfm(ckpt, dev, vocab, a.base_hidden, a.base_stacks, a.num_classes)
        path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2))
        wrapped = WrappedModel(base)
        solver = MixtureDiscreteEulerSolver(model=wrapped, path=path, vocabulary_size=vocab)
        grid = torch.tensor([0.0, 1.0 - a.epsilon], device=dev)
        for c in missing:
            torch.manual_seed(a.seed)
            np.random.seed(a.seed)
            if a.source == "mask":
                x0 = torch.full((a.n_samples, a.seq_length), 4, dtype=torch.long, device=dev)
            else:
                x0 = torch.randint(0, 4, (a.n_samples, a.seq_length), device=dev)
            y = torch.full((a.n_samples,), c, dtype=torch.long, device=dev)
            t0 = time.time()
            with torch.no_grad():
                x = solver.sample(x_init=x0, step_size=1.0 / a.nfe, time_grid=grid,
                                  return_intermediates=False, verbose=False, label=y, cfg_scale=1.0)
            np.save(os.path.join(cache_dir, f"{tag}_class{c}.npy"), x.cpu().numpy())
            print(f"    {tag} class {c}: {time.time() - t0:.0f}s")
        del base, wrapped, solver
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    for c in a.classes:
        out[c] = torch.from_numpy(np.load(os.path.join(cache_dir, f"{tag}_class{c}.npy"))).long()
    return out


def pooled_fbd(gen_by_cls, ref_pool, clf, dev, rs):
    """THEIR RULE (class-restricted): generated classes pooled against a random reference subset
    of equal size, drawn from the SAME classes.

    Dirichlet FM pool against every validation sequence, i.e. all 81 topics, because they generate
    across all of them. Pooling a 5-class generated set against an 81-class reference would make the
    distance partly a measure of class coverage rather than sample quality, so the reference here is
    restricted to the classes being swept. This is a faithful reproduction of their comparison
    restricted to a class subset, not of their exact number; to reproduce that you would generate
    with labels drawn from the full training label distribution, which costs ~10k sequences per
    checkpoint instead of 5k.

    The paper's contrast -- train reference against held-out reference -- is unaffected either way,
    since both sides use the same class set."""
    gen = torch.cat([gen_by_cls[c] for c in sorted(gen_by_cls)])
    n = min(len(gen), len(ref_pool))
    gi = rs.permutation(len(gen))[:n]
    ri = rs.permutation(len(ref_pool))[:n]
    _, eg = classifier_outputs(clf, gen[gi], dev)
    _, er = classifier_outputs(clf, ref_pool[ri], dev)
    return fbd_fixed(er, eg), fbd_legacy(er, eg), n


def perclass_fbd(gen_by_cls, x_ref, y_ref, clf, dev, rs):
    """OUR RULE: per class, matched n, mean over classes."""
    fixed, legacy, ns = [], [], []
    for c in sorted(gen_by_cls):
        real = x_ref[y_ref == c - 1]
        g = gen_by_cls[c]
        n = min(len(real), len(g))
        if n < 2:
            continue
        _, er = classifier_outputs(clf, real[rs.permutation(len(real))[:n]], dev)
        _, eg = classifier_outputs(clf, g[rs.permutation(len(g))[:n]], dev)
        fixed.append(fbd_fixed(er, eg)); legacy.append(fbd_legacy(er, eg)); ns.append(n)
    return float(np.mean(fixed)), float(np.mean(legacy)), fixed, ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_glob", required=True)
    ap.add_argument("--epochs", type=int, nargs="+", default=None,
                    help="explicit epochs to sweep. With 10-epoch checkpointing you do NOT want all "
                         "of them: pick dense early and sparse late.")
    ap.add_argument("--every", type=int, default=None,
                    help="alternative to --epochs: keep every Nth checkpoint in epoch order.")
    ap.add_argument("--data_path", default="data/DeepFlyBrain_data.pkl")
    ap.add_argument("--clf_released", required=True, help="the released classifier (their rule)")
    ap.add_argument("--clf_validated", required=True, help="the early-stopped classifier (our rule)")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--stacks", type=int, default=1, help="stacks for BOTH classifiers")
    ap.add_argument("--num_classes", type=int, default=81)
    ap.add_argument("--base_hidden", type=int, default=128)
    ap.add_argument("--base_stacks", type=int, default=4)
    ap.add_argument("--classes", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--seq_length", type=int, default=500)
    ap.add_argument("--n_samples", type=int, default=1000,
                    help="per class. 500 halves the sweep cost; FBD is n-sensitive, so keep it "
                         "fixed across checkpoints whatever you choose.")
    ap.add_argument("--nfe", type=int, default=100)
    ap.add_argument("--source", choices=["uniform", "mask"], default="uniform",
                    help="must match the checkpoint's training source distribution")
    ap.add_argument("--epsilon", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True, help="sample cache")
    ap.add_argument("--out_csv", default="ckpt_select.csv")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    os.makedirs(a.out_dir, exist_ok=True)

    ckpts = sorted(glob.glob(a.ckpt_glob), key=epoch_of)
    assert ckpts, f"no checkpoints matched {a.ckpt_glob}"
    if a.epochs:
        want = set(a.epochs)
        missing = want - {epoch_of(c) for c in ckpts}
        assert not missing, f"no checkpoint for epochs {sorted(missing)}"
        ckpts = [c for c in ckpts if epoch_of(c) in want]
    elif a.every:
        ckpts = ckpts[:: a.every]
    print(f"{len(ckpts)} checkpoints to score: epochs {[epoch_of(c) for c in ckpts]}")
    print(f"~{len(ckpts) * len(a.classes) * a.n_samples / 1000 * 1.3:.0f} min of sampling "
          f"if nothing is cached\n", flush=True)

    # resume: a wall-clock kill then costs at most one checkpoint
    done = {}
    if os.path.exists(a.out_csv):
        with open(a.out_csv) as f:
            done = {int(float(r["epoch"])): r for r in csv.DictReader(f)}
        if done:
            print(f"resuming: {len(done)} epochs already scored -> {sorted(done)}", flush=True)

    clf_rel = load_classifier(a.clf_released, dev, a.hidden, a.stacks, a.num_classes)
    clf_val = load_classifier(a.clf_validated, dev, a.hidden, a.stacks, a.num_classes)
    x_tr, y_tr = load_split(a.data_path, "train")
    print(f"pooled reference: train sequences of classes {a.classes} only "
          f"(see pooled_fbd docstring for why)")
    x_va, y_va = load_split(a.data_path, "valid")
    x_te, y_te = load_split(a.data_path, "test")

    rows = []
    for ck in ckpts:
        ep = epoch_of(ck)
        if ep in done:
            rows.append(dict(done[ep]))
            continue
        print(f"\n[epoch {ep}] {ck}", flush=True)
        gen = sample_ckpt(ck, a, dev, a.out_dir)
        rs = np.random.RandomState(0)
        ref_mask = torch.zeros(len(y_tr), dtype=torch.bool)
        for c in a.classes:
            ref_mask |= (y_tr == c - 1)
        their_f, their_l, n_pool = pooled_fbd(gen, x_tr[ref_mask], clf_rel, dev, rs)
        rs = np.random.RandomState(0)
        our_f, our_l, per_cls, ns = perclass_fbd(gen, x_va, y_va, clf_val, dev, rs)
        rs = np.random.RandomState(0)
        test_f, test_l, test_per, _ = perclass_fbd(gen, x_te, y_te, clf_val, dev, rs)
        rows.append(dict(epoch=ep, ckpt=ck,
                         their_rule=their_f, their_rule_legacy=their_l, n_pooled=n_pool,
                         our_rule_valid=our_f, our_rule_valid_legacy=our_l,
                         test_report=test_f, test_report_legacy=test_l,
                         **{f"valid_c{c}": v for c, v in zip(sorted(gen), per_cls)},
                         **{f"test_c{c}": v for c, v in zip(sorted(gen), test_per)}))
        print(f"    their rule (pooled/train/released) {their_f:9.3f}"
              f" | our rule (per-class/valid/validated) {our_f:8.3f}"
              f" | test {test_f:8.3f}", flush=True)
        with open(a.out_csv, "w", newline="") as f:   # rewritten after every checkpoint
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: int(float(r["epoch"]))))
    print(f"\nwrote {a.out_csv} ({len(rows)} checkpoints)")

    for r in rows:                      # resumed rows arrive from csv as strings
        for k in ("epoch", "their_rule", "our_rule_valid", "test_report"):
            r[k] = float(r[k])
    rows.sort(key=lambda r: r["epoch"])
    best_their = min(rows, key=lambda r: r["their_rule"])
    best_our = min(rows, key=lambda r: r["our_rule_valid"])
    best_test = min(rows, key=lambda r: r["test_report"])
    print("\n" + "=" * 78)
    print(f"{'epoch':>7} {'their rule':>12} {'our rule (valid)':>18} {'TEST (report)':>15}")
    for r in rows:
        mark = ("  <- their pick" if r is best_their else "") + ("  <- our pick" if r is best_our else "")
        print(f"{int(r['epoch']):>7} {r['their_rule']:>12.3f} {r['our_rule_valid']:>18.3f} "
              f"{r['test_report']:>15.3f}{mark}")
    print("=" * 78)
    print(f"their rule selects epoch {int(best_their['epoch'])} -> test FBD {best_their['test_report']:.3f}")
    print(f"our rule   selects epoch {int(best_our['epoch'])} -> test FBD {best_our['test_report']:.3f}")
    print(f"oracle best on test is epoch {int(best_test['epoch'])} at {best_test['test_report']:.3f} "
          f"(not selectable; shows how much either rule leaves on the table)")
    if best_their["epoch"] != best_our["epoch"]:
        d = best_their["test_report"] - best_our["test_report"]
        print(f"\nThe two protocols disagree. Selecting their way costs {d:+.3f} test FBD "
              f"({d / best_our['test_report']:+.0%}).")
    else:
        print("\nBoth protocols select the same checkpoint: no selection effect on this sweep.")
    print("\nAll values are fbd_fixed (the standard estimator, matching scipy sqrtm as in "
          "Dirichlet FM's get_wasserstein_dist). Legacy values are in the CSV.")


if __name__ == "__main__":
    main()