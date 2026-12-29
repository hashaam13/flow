"""Figures for the enhancer results: conditional FBD against guidance scale,
and the checkpoint-stability comparison between training recipes.

All values are read from results/*.csv; nothing is hard-coded except the
real-data floors, which dgm_eval.py prints but does not write to CSV.

    python figures/fig_enhancer_results.py --out_dir figures/final
"""
import sys, pathlib
_here = pathlib.Path(__file__).resolve().parent
sys.path[:] = [q for q in sys.path if q and pathlib.Path(q).resolve() != _here]
sys.path.insert(0, str(_here.parent))

import argparse, csv, os, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Real-data floors (fbd_fixed), printed by dgm_eval.py --floor at the same n
# as the generated rows. Melanoma: clsMELclean; Fly Brain: released 1-stack.
FLOORS = {"Melanoma":  {1: 2.48, 2: 3.54, 3: 8.13, 4: 1.06, 5: 2.40},
          "Fly Brain": {1: 3.28, 2: 2.29, 3: 4.14, 4: 2.21, 5: 4.27}}
GAMMAS = [1, 2, 3, 5, 7]


def rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def load_guided(path, logit_only=True):
    """-> {(cls, gamma): mean fbd_fixed}"""
    acc = defaultdict(list)
    for x in rows(path):
        p = x["param"]
        if logit_only and p.startswith("cfgp"):
            continue
        g = float(p.replace("cfgp", "").replace("cfg", ""))
        acc[(int(x["cls"]), g)].append(float(x["fbd_fixed"]))
    return {k: st.mean(v) for k, v in acc.items()}


def load_dirichlet(path):
    acc = defaultdict(list)
    for x in rows(path):
        acc[(int(x["cls"]), float(x["param"]))].append(float(x["fbd_fixed"]))
    return {k: st.mean(v) for k, v in acc.items()}


def fig_conditional(ds, mask_csv, uniform_csv, dir_csv, out):
    m, u, d = load_guided(mask_csv), load_guided(uniform_csv), load_dirichlet(dir_csv)
    classes = sorted({c for c, _ in m})
    ncol = 3
    nrow = -(-len(classes) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.5 * nrow),
                             sharex=False)
    flat = axes.ravel()
    for ax, c in zip(flat, classes):
        for data, lab, style in ((m, "DFM, masked", dict(color="#1f77b4", marker="o")),
                                 (u, "DFM, uniform", dict(color="#1f77b4", marker="s",
                                                          linestyle="--", alpha=.7)),
                                 (d, "Dirichlet FM", dict(color="#d62728", marker="^"))):
            xs = [g for g in GAMMAS if (c, g) in data]
            ax.plot(xs, [data[(c, g)] for g in xs], ms=6, lw=2, label=lab, **style)
        ax.axhline(FLOORS[ds][c], color="grey", lw=1.2, linestyle=":",
                   label="real-data floor")
        ax.set_yscale("log")
        ax.set_title(f"Class {c}", fontsize=13)
        ax.set_xlabel(r"guidance scale $\gamma$", fontsize=12)
        ax.set_xticks(GAMMAS)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=.25, which="both")
    for ax in axes[:, 0] if nrow > 1 else [flat[0]]:
        ax.set_ylabel("FBD", fontsize=12)
    # spare slots: one carries the legend, the rest are removed
    spare = list(flat[len(classes):])
    if spare:
        h, l = flat[0].get_legend_handles_labels()
        spare[0].axis("off")
        spare[0].legend(h, l, fontsize=12, frameon=False, loc="center")
        for ax in spare[1:]:
            ax.remove()
    else:
        flat[0].legend(fontsize=10, frameon=False)
    fig.suptitle(f"{ds}: conditional FBD against guidance scale", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"  saved {out}")
    plt.close(fig)


def fig_stability(old_csvs, new_csv, out):
    old = {}
    for p in old_csvs:
        for x in rows(p):
            old[int(x["epoch"])] = float(x["test_report"])
    new = {int(x["epoch"]): float(x["test_report"]) for x in rows(new_csv)}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for data, lab, style in ((old, "dropout 0.3, lr 2e-4, no EMA",
                              dict(color="#d62728", marker="o")),
                             (new, "no dropout, lr 5e-4, EMA",
                              dict(color="#1f77b4", marker="s"))):
        xs = sorted(data)
        ax.plot(xs, [data[e] for e in xs], ms=4, lw=1.4, label=lab, **style)
    ax.set_xlabel("training epoch")
    ax.set_ylabel("FBD (test split)")
    ax.set_title("Melanoma: checkpoint-to-checkpoint stability by training recipe", fontsize=11)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"  saved {out}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out_dir", default="figures/final")
    a = ap.parse_args()
    r = a.results
    os.makedirs(a.out_dir, exist_ok=True)

    fig_conditional("Melanoma",
                    f"{r}/mel_mask_ep1000_guidance.csv",
                    f"{r}/mel_ep900_guidance.csv",
                    f"{r}/mel_dirichlet.csv",
                    f"{a.out_dir}/fig_cond_melanoma.pdf")
    fig_conditional("Fly Brain",
                    f"{r}/fb_mask_ep900_guidance.csv",
                    f"{r}/fb_ep950_guidance_released.csv",
                    f"{r}/fb_dir_vt_matched.csv",
                    f"{a.out_dir}/fig_cond_flybrain.pdf")
    fig_stability([f"{r}/ckpt_select_mel.csv", f"{r}/ckpt_select_mel2.csv"],
                  f"{r}/ckpt_select_mel5.csv",
                  f"{a.out_dir}/fig_ckpt_stability.pdf")


if __name__ == "__main__":
    main()
