import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import os
import random
import time

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from architectures.dna_model_concat import CNNConcatModel

# flow_matching
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper


class ConditionalWrappedModel(ModelWrapper):
    """
    Wraps the concat-conditioned denoiser for the discrete Euler solver.
    The solver calls this at EVERY step with the same `label`; the model
    concatenates that class's embedding to the current x_t internally.
    Returns probabilities (softmax), with no CFG extrapolation.
    """

    def __init__(self, model, mask_token=None):
        super().__init__(model)
        self.mask_token = mask_token

    def forward(self, x, t, **extras):
        label = extras["label"]
        logits = self.model(x=x, t=t, cls=label)
        if self.mask_token is not None:
            logits[..., self.mask_token] = float("-inf")  # never predict the mask token
        return torch.softmax(logits.float(), dim=-1)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using {device}")

    seed = 2
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    scheduler = PolynomialConvexScheduler(n=2)
    path = MixtureDiscreteProbPath(scheduler=scheduler)

    if cfg.source_distribution == "uniform":
        added_token, mask_token = 0, None
    elif cfg.source_distribution == "mask":
        mask_token, added_token = cfg.model.vocab_size, 1
    else:
        raise NotImplementedError
    cfg.model.vocab_size += added_token
    seq_length = cfg.dataset.seq_length

    # ---------------- checkpoint (override with ckpt_path=... on the CLI) ----------------
    checkpoint_path = cfg.get(
        "ckpt_path", "checkpoints/concat_uniform_flybrain_epoch_3000.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location=torch.device(device), weights_only=False)

    # ---------------- model ----------------
    if cfg.model.name != "CNN":
        raise NotImplementedError("Concatenation conditioning is implemented for the CNN model only.")
    probability_denoiser = CNNConcatModel(
        vocab_size=cfg.model.vocab_size,
        hidden_dim=cfg.model.hidden_dim,
        num_cnn_stacks=cfg.model.num_cnn_stacks,
        p_dropout=0,
        num_classes=cfg.dataset.num_classes,
        seq_length=seq_length,
        cond_mode=cfg.model.get("cond_mode", "positional"),
        cond_dim=cfg.model.get("cond_dim_concat", 8),
        cond_channels=cfg.model.get("cond_channels", 1),
    ).to(device)

    # strip "module." prefix if the checkpoint was saved from DataParallel
    state_dict = {k.replace("module.", "", 1): v for k, v in checkpoint["model_state_dict"].items()}
    probability_denoiser.load_state_dict(state_dict)
    probability_denoiser.eval()

    wrapped = ConditionalWrappedModel(probability_denoiser, mask_token=mask_token)
    solver = MixtureDiscreteEulerSolver(
        model=wrapped, path=path, vocabulary_size=cfg.model.vocab_size
    )

    # ---------------- sampling params ----------------
    nfe = 100
    step_size = 1 / nfe
    epsilon = 1e-3
    n_samples = 1000                       # per class
    classes = [0, 1, 2, 3, 4]              # 0-indexed labels (old script's 1..5 -> 0..4)
    output_dir = "output_samples"
    os.makedirs(output_dir, exist_ok=True)

    # only the final state is kept
    time_grid = torch.tensor([0.0, 1 - epsilon], device=device)

    decode = {0: "A", 1: "C", 2: "G", 3: "T"}

    with torch.no_grad():
        for run_number, class_label in enumerate(classes, start=1):
            print(f"\nRun {run_number}/{len(classes)} | class = {class_label}")

            if cfg.source_distribution == "uniform":
                x_init = torch.randint(
                    size=(n_samples, seq_length), high=cfg.model.vocab_size, device=device
                )
            else:
                x_init = (torch.zeros(size=(n_samples, seq_length), device=device) + mask_token).long()

            y = torch.full((n_samples,), class_label, dtype=torch.long, device=device)

            start_time = time.time()
            sol = solver.sample(
                x_init=x_init,
                step_size=step_size,
                verbose=True,
                return_intermediates=True,
                time_grid=time_grid,
                label=y,  # concatenated to x_t inside the model at every step
            )
            print(f"Sampling finished in {(time.time() - start_time) / 60:.2f} minutes")

            final_seqs = sol[-1].cpu().numpy()
            output_path = os.path.join(
                output_dir, f"flybrain_{cfg.model.get('cond_mode', 'broadcast')}_class{class_label}_{n_samples}.npy"
            )
            np.save(output_path, final_seqs)
            print(f"Saved: {output_path}  shape={final_seqs.shape}")
            print("First sequence:", "".join(decode[int(i)] for i in final_seqs[0]))

            del sol, x_init, y
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\nALL GENERATION COMPLETE")


if __name__ == "__main__":
    main()