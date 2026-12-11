import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import torch
import random
import time
import os
import numpy as np

import hydra
from omegaconf import DictConfig

from architectures.models import MLP1, TransformerDenoiser, WrappedModel
from architectures.model import Transformer
from architectures.dna_model import CNNModel

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper


# =============================================================================
# Dynamic CFG WrappedModel
# =============================================================================

class WrappedModelDynamicCFG(ModelWrapper):
    """
    Extends WrappedModel with multiple dynamic CFG schedule options.

    Schedule options
    ----------------
    fixed       : constant gamma throughout (baseline, reproduces original)
    linear      : gamma grows linearly from 0 to s_max  (what you tried before)
    cosine      : smooth S-curve ramp via cosine
    trapezoid   : low -> high -> low  (avoids guidance at noisy start and
                  over-committed end)
    step        : zero guidance until t_start, then constant s_max
    """

    SCHEDULES = ["fixed", "linear", "cosine", "trapezoid", "step"]

    def __init__(self, model, schedule: str = "fixed",
                 t_start: float = 0.3, t_end: float = 0.8):
        """
        Parameters
        ----------
        model    : the underlying CNN / Transformer denoiser
        schedule : one of SCHEDULES
        t_start  : for trapezoid / step — time at which full guidance begins
        t_end    : for trapezoid — time at which guidance begins to taper off
        """
        super().__init__(model)
        assert schedule in self.SCHEDULES, \
            f"Unknown schedule '{schedule}'. Choose from {self.SCHEDULES}"
        self.schedule = schedule
        self.t_start  = t_start
        self.t_end    = t_end

    # ------------------------------------------------------------------
    # Schedule implementations  (t is a scalar tensor in [0, 1])
    # ------------------------------------------------------------------

    def _gamma(self, t: float, s_max: float) -> float:
        """Return the effective guidance scale at time t."""

        if self.schedule == "fixed":
            return s_max

        elif self.schedule == "linear":
            # 0 at t=0, s_max at t=1
            return s_max * t

        elif self.schedule == "cosine":
            # smooth S-curve: 0 at t=0, s_max at t=1
            return s_max * float(np.sin(np.pi * t / 2))

        elif self.schedule == "trapezoid":
            # ramp up from 0 to t_start
            # full guidance from t_start to t_end
            # ramp down from t_end to 1
            if t < self.t_start:
                return s_max * (t / self.t_start)
            elif t <= self.t_end:
                return s_max
            else:
                return s_max * (1.0 - t) / (1.0 - self.t_end)

        elif self.schedule == "step":
            # zero until t_start, then constant s_max
            return s_max if t >= self.t_start else 0.0

        else:
            raise ValueError(f"Unknown schedule: {self.schedule}")

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                label: torch.Tensor, cfg_scale: float):
        """
        cfg_scale here is s_max — the peak / reference guidance strength.
        The actual scale applied is _gamma(t, s_max).
        """
        t_val = float(t[0].item())
        effective_scale = self._gamma(t_val, cfg_scale)

        with torch.amp.autocast(device_type="cuda"), torch.no_grad():
            uncond_logits = self.model(x, t, cls=torch.zeros_like(label))
            cond_logits   = self.model(x, t, cls=label)

            logits = uncond_logits + effective_scale * (
                cond_logits - uncond_logits
            )

            return torch.softmax(logits, dim=-1)


# =============================================================================
# Generation script
# =============================================================================

@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):

    # ------------------------------------------------------------------ device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using: {device}")

    # ------------------------------------------------------------------ seed
    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    set_seed(2)

    # ------------------------------------------------------------------ path
    scheduler = PolynomialConvexScheduler(n=2)
    path      = MixtureDiscreteProbPath(scheduler=scheduler)

    # ------------------------------------------------------------------ source
    if cfg.source_distribution == "uniform":
        added_token = 0
    elif cfg.source_distribution == "mask":
        mask_token  = cfg.model.vocab_size
        added_token = 1
    else:
        raise NotImplementedError

    cfg.model.vocab_size += added_token
    seq_length = cfg.dataset.seq_length

    # ---------------------------------------------------------------- checkpoint
    checkpoint_path = (
        "checkpoints/"
        "cond_uniform_flybrain_epoch_3000.pth"
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location=torch.device(device),
        weights_only=False
    )

    # ------------------------------------------------------------------ model
    if cfg.model.name == "CNN":
        probability_denoiser = CNNModel(
            vocab_size=cfg.model.vocab_size,
            hidden_dim=cfg.model.hidden_dim,
            num_cnn_stacks=cfg.model.num_cnn_stacks,
            p_dropout=0,
            num_classes=cfg.dataset.num_classes,
            cls_free_guidance=cfg.train.classifier_free_guidance
        ).to(device)

    elif cfg.model.name == "Transformer":
        probability_denoiser = Transformer(
            vocab_size=cfg.model.vocab_size,
            hidden_size=cfg.model.hidden_dim,
            dropout=cfg.model.p_dropout,
            n_blocks=cfg.model.n_blocks,
            cond_dim=cfg.model.cond_dim,
            n_heads=cfg.model.n_heads
        ).to(device)

    else:
        raise ValueError(f"Unknown model name: {cfg.model.name}")

    probability_denoiser.load_state_dict(checkpoint["model_state_dict"])
    probability_denoiser.eval()

    # ---------------------------------------------------------------- sampling config

    nfe        = 100
    step_size  = 1 / nfe
    epsilon    = 1e-3
    n_samples  = 1000
    n_plots    = 9

    classes    = [1, 2, 3, 4, 5]

    # Peak guidance strengths to sweep
    cfg_scales = [1,1.5,2,2.5,3, 5, 7]

    # Schedule types to compare
    # - "fixed"      reproduces your original results (baseline)
    # - "linear"     what you tried before (commented out)
    # - "cosine"     smooth ramp — theoretically well motivated
    # - "trapezoid"  full control: low start, high middle, low end
    # - "step"       zero early, then constant — simplest discrete-aware option
    schedules  = ["fixed", "linear", "cosine", "trapezoid", "step"]

    output_dir = "output_dynamic_cfg"
    os.makedirs(output_dir, exist_ok=True)

    decode = {0: "A", 1: "C", 2: "G", 3: "T"}

    # ---------------------------------------------------------------- loop
    total_runs = len(classes) * len(cfg_scales) * len(schedules)
    run_number = 0

    print("\n" + "=" * 70)
    print(f"Generating {n_samples} sequences per combination")
    print(f"Classes   : {classes}")
    print(f"CFG scales: {cfg_scales}  (peak / s_max)")
    print(f"Schedules : {schedules}")
    print(f"Total runs: {total_runs}")
    print("=" * 70 + "\n")

    linspace_to_plot = torch.linspace(
        0, 1 - epsilon, n_plots, device=device
    )

    with torch.no_grad():

        for schedule in schedules:

            # Build a fresh wrapped model for each schedule type
            wrapped = WrappedModelDynamicCFG(
                model=probability_denoiser,
                schedule=schedule,
                t_start=0.3,   # guidance kicks in at t=0.3 for step/trapezoid
                t_end=0.8      # guidance tapers after t=0.8 for trapezoid
            )

            solver = MixtureDiscreteEulerSolver(
                model=wrapped,
                path=path,
                vocabulary_size=cfg.model.vocab_size
            )

            for class_label in classes:

                for s_max in cfg_scales:

                    run_number += 1

                    print(
                        f"\n[{run_number}/{total_runs}] "
                        f"schedule={schedule} | "
                        f"class={class_label} | "
                        f"s_max={s_max}"
                    )

                    # ----------------------------------------- init x
                    if cfg.source_distribution == "uniform":
                        x_init = torch.randint(
                            size=(n_samples, seq_length),
                            high=cfg.model.vocab_size,
                            device=device
                        )
                    elif cfg.source_distribution == "mask":
                        x_init = (
                            torch.zeros(
                                size=(n_samples, seq_length),
                                device=device
                            ) + mask_token
                        ).long()

                    y = torch.full(
                        (n_samples,),
                        class_label,
                        dtype=torch.long,
                        device=device
                    )

                    # ----------------------------------------- sample
                    start_time = time.time()

                    sol = solver.sample(
                        x_init=x_init,
                        step_size=step_size,
                        verbose=False,          # reduce log spam
                        return_intermediates=True,
                        time_grid=linspace_to_plot,
                        label=y,
                        cfg_scale=s_max         # passed as s_max to _gamma
                    )

                    elapsed = time.time() - start_time
                    print(f"  Done in {elapsed/60:.2f} min")

                    # ----------------------------------------- save
                    final_seqs  = sol[-1].cpu().numpy()
                    output_path = os.path.join(
                        output_dir,
                        f"flybrain_uniform_3000"
                        f"_sched{schedule}"
                        f"_class{class_label}"
                        f"_cfg{s_max}"
                        f"_{n_samples}.npy"
                    )
                    np.save(output_path, final_seqs)
                    print(f"  Saved: {output_path}")

                    # ----------------------------------------- preview
                    decoded = "".join(
                        decode[int(i)] for i in final_seqs[0]
                    )
                    print(f"  First seq: {decoded[:60]}...")

                    # ----------------------------------------- cleanup
                    del sol, x_init, y
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print(f"ALL DONE — {total_runs * n_samples} sequences generated")
    print(f"Output directory: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()