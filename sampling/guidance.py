"""
Rate-space (equivalently: probability-space) classifier-free guidance for
discrete flow matching, as a drop-in replacement for the logit-space wrapper.

WHY
---
Eq. (9) of the manuscript defines guidance on the velocity field:

    u_guided = u_uncond + gamma * (u_cond - u_uncond)                    (9)

The current implementation instead extrapolates the *logits* and then applies
a softmax:

    softmax( l_uncond + gamma * (l_cond - l_uncond) )                    (CODE)

These are different operators, and the difference is not cosmetic.

For a mixture discrete probability path, the solver converts the model's
posterior over the clean token into a rate with

    u_t(y, x) = c_t * [ p_{1|t}(y | x) - delta(y, x) ],
    c_t = kappa_dot_t / (1 - kappa_t) > 0.

The rate is therefore AFFINE in the posterior. Substituting into Eq. (9):

    u_uncond + gamma (u_cond - u_uncond)
      = c [p_u - d] + gamma * c * ( [p_c - d] - [p_u - d] )
      = c [p_u - d] + gamma * c * (p_c - p_u)
      = c [ p_u + gamma (p_c - p_u) - d ].

So Eq. (9) is implemented EXACTLY by returning the linear combination of the
two softmax OUTPUTS:

    p_guided = p_uncond + gamma * (p_cond - p_uncond)                    (THIS)

not by combining the logits underneath them. Logit-space extrapolation is a
nonlinear sharpening of the posterior; because the solver applies it once per
step and the mixture path commits tokens as it goes, its bias compounds with
the number of steps. That is the mechanism behind the observation that LOWER
NFE improves conditional FBD (melanoma: 18-26%) while leaving unconditional
FBD unchanged (3.95 train / 4.01 test at NFE=50). Probability-space guidance
has no such compounding: the per-step contribution is scaled by h, so the
total guidance dose is invariant to NFE by construction.

THE ONE SUBTLETY
----------------
Linear extrapolation with gamma > 1 can leave the simplex -- some entries go
negative. Logit-space CFG avoids this automatically, which is presumably why
it is the default everywhere; but it buys positivity at the cost of changing
the operator. We restore positivity explicitly, with two choices:

  "clamp"   clamp at zero, then renormalise. Simple, and what we use by
            default. Equivalent to zeroing tokens the guidance pushed below
            zero and redistributing mass proportionally over the rest.
  "project" Euclidean projection onto the probability simplex. The closest
            valid distribution to the extrapolated vector in L2. Slower,
            and the right thing to report if a reviewer asks whether the
            clamp is doing the work.

Both are reported in the paper; if they agree, the clamp is not an artifact.

PREDICTIONS THIS MAKES (both falsifiable with existing checkpoints)
-------------------------------------------------------------------
  1. Conditional FBD at NFE=100 under "prob" guidance should match or beat
     the NFE=50 logit-space numbers.
  2. The NFE dependence should largely disappear: sweeping NFE under "prob"
     guidance should be much flatter than under "logit".
If either fails, the compounding account is wrong and should be dropped.
"""

import torch
from flow_matching.utils import ModelWrapper


def _project_simplex(v: torch.Tensor) -> torch.Tensor:
    """Euclidean projection of each row of v onto the probability simplex."""
    n = v.shape[-1]
    mu, _ = torch.sort(v, dim=-1, descending=True)
    css = mu.cumsum(dim=-1) - 1.0
    ar = torch.arange(1, n + 1, device=v.device, dtype=v.dtype)
    cond = mu - css / ar > 0
    rho = cond.to(v.dtype).cumsum(dim=-1).argmax(dim=-1, keepdim=True)
    theta = css.gather(-1, rho) / (rho.to(v.dtype) + 1.0)
    return (v - theta).clamp_min(0.0)


class GuidedWrapper(ModelWrapper):
    """CFG wrapper with the guidance space selectable.

    space="logit"  reproduces the current behaviour exactly, for comparison.
    space="prob"   implements Eq. (9) of the manuscript (see module docstring).

    gamma == 1 must give identical output in both spaces -- that is the
    sanity check to run first, and it holds by construction:
      logit: softmax(l_u + 1*(l_c - l_u)) = softmax(l_c)
      prob:  p_u + 1*(p_c - p_u)          = p_c
    """

    def __init__(self, model, space="prob", repair="clamp"):
        super().__init__(model)
        assert space in ("prob", "logit")
        assert repair in ("clamp", "project")
        self.space = space
        self.repair = repair
        self.nfe_counter = 0
        self.left_simplex = 0      # position-steps where extrapolation went negative
        self.calls = 0

    def forward(self, x, t, label, cfg_scale):
        with torch.no_grad():
            self.nfe_counter += 1
            l_u = self.model(x, t, cls=torch.zeros_like(label))
            l_c = self.model(x, t, cls=label)

            if self.space == "logit":
                return torch.softmax(l_u + (l_c - l_u) * cfg_scale, dim=-1)

            p_u = torch.softmax(l_u, dim=-1)
            p_c = torch.softmax(l_c, dim=-1)
            p = p_u + (p_c - p_u) * cfg_scale

            # count per (sequence, position) row, not per call: with a batch of
            # 1000x500 rows, "any row negative" is true on essentially every call
            neg = (p < 0).any(dim=-1)
            self.calls += neg.numel()
            self.left_simplex += int(neg.sum())

            if self.repair == "project":
                p = _project_simplex(p)
            else:
                p = p.clamp_min(0.0)
            s = p.sum(dim=-1, keepdim=True)
            # a row can only sum to <=0 if every entry was clamped away, which
            # cannot happen for gamma>=0 since p_c and p_u are distributions;
            # guard anyway rather than emit NaNs into a 2-hour sampling run
            return torch.where(s > 0, p / s.clamp_min(1e-12), p_c)

    def report(self):
        if self.space == "prob" and self.calls:
            frac = 100.0 * self.left_simplex / self.calls
            return (f"guidance=prob repair={self.repair}  "
                    f"left the simplex in {frac:.1f}% of position-steps "
                    f"({self.left_simplex}/{self.calls})")
        return f"guidance={self.space}"