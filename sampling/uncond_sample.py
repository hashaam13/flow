"""Unconditional sampling from a DFM enhancer checkpoint.

CLI version of sampling/dna_gen.py, whose checkpoint path, NFE, sample count
and output name were all hard-coded. One .npy per seed, so the unconditional
tables can be reported as mean +/- sd over seeds.

Example
-------
python sampling/uncond_sample.py \
  --ckpt checkpoints/deepmel2_cnn_mask_uncond_epoch_1000.pth \
  --source mask --nfe 100 --n_samples 10000 --seeds 0 1 2 3 4 \
  --out_prefix output_samples/mel_uncond_mask
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, os
import numpy as np
import torch

from architectures.dna_model import CNNModel
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper


class WrappedModel(ModelWrapper):
    def forward(self, x, t, **extras):
        return torch.softmax(self.model(x, t), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--source", choices=["uniform", "mask"], required=True,
                    help="must match the source distribution the model was trained with")
    ap.add_argument("--nfe", type=int, default=100)
    ap.add_argument("--n_samples", type=int, default=10000)
    ap.add_argument("--batch_size", type=int, default=1000)
    ap.add_argument("--seq_len", type=int, default=500)
    ap.add_argument("--vocab_size", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--stacks", type=int, default=4)
    ap.add_argument("--num_classes", type=int, default=47)
    ap.add_argument("--epsilon", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out_prefix", required=True)
    a = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    # Mask source adds one token to the model's vocabulary, as in training.
    added = 1 if a.source == "mask" else 0
    model = CNNModel(vocab_size=a.vocab_size + added, hidden_dim=a.hidden,
                     num_cnn_stacks=a.stacks, p_dropout=0,
                     num_classes=a.num_classes, cls_free_guidance=False).to(device)
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    print(f"loaded {a.ckpt} (epoch {ck.get('epoch', '?')})")

    path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
    solver = MixtureDiscreteEulerSolver(model=WrappedModel(model), path=path,
                                        vocabulary_size=a.vocab_size + added)

    os.makedirs(os.path.dirname(a.out_prefix) or ".", exist_ok=True)
    for seed in a.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        out = []
        for start in range(0, a.n_samples, a.batch_size):
            b = min(a.batch_size, a.n_samples - start)
            if a.source == "mask":
                x0 = torch.full((b, a.seq_len), a.vocab_size, dtype=torch.long, device=device)
            else:
                x0 = torch.randint(0, a.vocab_size, (b, a.seq_len), device=device)
            with torch.no_grad():
                sol = solver.sample(x_init=x0, step_size=1.0 / a.nfe,
                                    verbose=False,
                                    time_grid=torch.tensor([0.0, 1.0 - a.epsilon], device=device))
            out.append(sol.cpu().numpy())
            print(f"  seed {seed}: {start + b}/{a.n_samples}", flush=True)
        arr = np.concatenate(out, axis=0)
        fn = f"{a.out_prefix}_s{seed}.npy"
        np.save(fn, arr)
        print(f"saved {fn}  shape={arr.shape}")


if __name__ == "__main__":
    main()
