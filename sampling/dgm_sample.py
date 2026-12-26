"""Step 2: sample class-conditional sequences with either classifier-free guidance (baseline) or exact guidance.

  # CFG baseline with your WrappedModel (same code path as your existing generation script)
  python sampling/dgm_sample.py --mode cfg --base_ckpt checkpoints/cond_uniform_flybrain_epoch_2000.pth \
      --cfg_scales 1 3 5 7 10 --seeds 0 1 2 --out_dir output_samples/dgm_exp

  # exact guidance (h trained with dgm_train_guidance.py at some gamma)
  python sampling/dgm_sample.py --mode dgm --base_ckpt ... --h_ckpt checkpoints/dgm_h_gamma3.pth --alphas 1 --seeds 0 1 2 \
      --out_dir output_samples/dgm_exp

Every run is appended to <out_dir>/manifest.csv, which dgm_eval.py reads.
Sampler settings match your generation script: Euler, 100 steps, t in [0, 1-1e-3]; --source selects the source distribution.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import csv
import os
import time

import numpy as np
import torch

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver

from utils.dgm_utils import GuidedModel, load_base_dfm, load_guidance_net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cfg", "dgm"], required=True)
    ap.add_argument("--base_ckpt", required=True)
    ap.add_argument("--base_hidden", type=int, default=128)
    ap.add_argument("--base_stacks", type=int, default=4)
    ap.add_argument("--num_classes", type=int, default=81)
    ap.add_argument("--seq_length", type=int, default=500)
    ap.add_argument("--h_ckpt", default=None)
    ap.add_argument("--classes", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="DFM labels (= 0-based class + 1)")
    ap.add_argument("--cfg_scales", type=float, nargs="+", default=[1, 3, 5, 7, 10])
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0])
    ap.add_argument("--n_samples", type=int, default=1000)
    ap.add_argument("--nfe", type=int, default=100)
    ap.add_argument("--epsilon", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--guidance_space", choices=["logit", "prob", "geom"], default="logit",
                    help="logit = current behaviour; prob = Eq.(9) of the manuscript")
    ap.add_argument("--renorm", action="store_true",
                    help="geom only: renormalise the geometric mixture. Provably "
                         "identical to --guidance_space logit; it is also the faithful "
                         "reading of their Eq. 12, since their Q is a normalised "
                         "distribution. Without it you get a diagnostic, not FlexFlow.")
    ap.add_argument("--source", choices=["uniform", "mask"], default="uniform",
                    help="must match the source distribution the checkpoint was trained with; "
                         "mask adds one token to the model vocabulary and starts from all-mask")
    ap.add_argument("--repair", choices=["clamp", "project"], default="clamp",
                    help="how to return to the simplex when gamma>1 pushes off it (prob space only)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    dev = a.device
    os.makedirs(a.out_dir, exist_ok=True)
    vocab = 4 + (1 if a.source == "mask" else 0)   # mask source adds the mask token
    base = load_base_dfm(a.base_ckpt, dev, vocab, a.base_hidden, a.base_stacks, a.num_classes)
    path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2))

    if a.mode == "cfg":
        from sampling.guidance import GuidedWrapper  # space="logit" == models.WrappedModel; "prob" == Eq.(9)
        # tag keeps prob-space samples from colliding with existing cfg<scale> files
        ptag = {"logit": "cfg",
                "prob": "cfgp" if a.repair == "clamp" else "cfgpproj",
                "geom": "cfgg" if not a.renorm else "cfggr"}[a.guidance_space]
        settings = [(f"{ptag}{s}",
                     dict(cfg_scale=s),
                     GuidedWrapper(base, space=a.guidance_space, repair=a.repair,
                                   renorm=a.renorm))
                    for s in a.cfg_scales]
    else:
        guide, ck = load_guidance_net(a.h_ckpt, dev)
        gamma_tag = f"g{ck['args']['gamma']:g}"
        trained = set(ck["args"]["classes"])
        missing = [c for c in a.classes if c not in trained]
        assert not missing, f"h was not trained for classes {missing}"
        settings = [(f"dgm{gamma_tag}_a{al:g}", {}, GuidedModel(base, guide, alpha=al)) for al in a.alphas]
        print(f"guidance net trained for gamma={ck['args']['gamma']}, {ck['epoch']} epochs")

    time_grid = torch.tensor([0.0, 1.0 - a.epsilon], device=dev)
    step_size = 1.0 / a.nfe
    manifest = os.path.join(a.out_dir, "manifest.csv")
    new = not os.path.exists(manifest)
    with open(manifest, "a", newline="") as mf:
        w = csv.writer(mf)
        if new:
            w.writerow(["file", "mode", "param", "cls", "seed", "n"])
        for c in a.classes:
            for param, extras, wrapped in settings:
                solver = MixtureDiscreteEulerSolver(model=wrapped, path=path, vocabulary_size=vocab)
                for seed in a.seeds:
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    if a.source == "mask":
                        x_init = torch.full((a.n_samples, a.seq_length), 4,
                                            dtype=torch.long, device=dev)
                    else:
                        x_init = torch.randint(0, 4, (a.n_samples, a.seq_length), device=dev)
                    y = torch.full((a.n_samples,), c, dtype=torch.long, device=dev)
                    t0 = time.time()
                    with torch.no_grad():
                        x = solver.sample(x_init=x_init, step_size=step_size, time_grid=time_grid,
                                          return_intermediates=False, verbose=False, label=y, **extras)
                    fn = os.path.join(a.out_dir, f"fbcnn{a.tag}_{param}_class{c}_seed{seed}_{a.n_samples}.npy")
                    np.save(fn, x.cpu().numpy())
                    w.writerow([fn, a.mode, param, c, seed, a.n_samples])
                    mf.flush()
                    if a.mode == "cfg":
                        print("  " + wrapped.report())
                        wrapped.left_simplex = wrapped.calls = 0  # per-run stats
                    print(f"class {c} {param} seed {seed}: {time.time() - t0:.0f}s -> {fn}")


if __name__ == "__main__":
    main()