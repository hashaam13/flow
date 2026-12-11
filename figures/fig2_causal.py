"""Figure 2: the selection shift tracks the oracle's memorisation gap.

One point per (dataset, oracle, model): x is the evaluation classifier's mean
train-minus-held-out accuracy on REAL sequences, y is the mean absolute difference,
in grid steps, between the guidance scale the train reference selects and the scale
the held-out reference selects. Marker shape is the model, fill is the oracle, and
points from the same oracle are joined by a faint vertical line so the reader sees
each oracle as one condition.

This is the figure that carries the causal claim, so it only becomes conclusive once
the deliberately-overfit oracle is in it: that point shares architecture, data and
optimiser with the validated one and differs only in early stopping. Add it to
fig_config.ORACLES and ORACLE_ORDER and rerun.

  python figures/fig2_causal.py --csv_dir . --out fig2_causal
"""
import argparse
import os

import numpy as np

import fig_config as C

SHAPE = {"dfm": "o", "dir": "^", "lstm": "s"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_dir", default=".")
    ap.add_argument("--out", default="fig2_causal")
    ap.add_argument("--metric", default="fbd_legacy", choices=["fbd_legacy", "fbd_fixed"])
    ap.add_argument("--oracles", nargs="+", default=["all"],
                    help="which oracles to include; 'all' (default) is released, validated and the "
                         "duration ladder.")
    ap.add_argument("--annotate", action="store_true", help="label each oracle condition on the plot")
    ap.add_argument("--logx", action="store_true",
                    help="log x axis. With one high-gap oracle and three clustered near zero, a "
                         "linear axis hides three of the four conditions behind each other; log "
                         "spreads them without changing any value. Say which you used in the caption.")
    a = ap.parse_args()
    C.rc()
    import matplotlib.pyplot as plt

    want = C.ALL_ORACLES if a.oracles[0] == "all" else a.oracles
    pts = []
    for (ds, oracle) in C.ORACLES:
        if oracle not in want:
            continue
        gap = C.mem_gap(ds, oracle)
        for m in C.MODELS:
            tr = C.load(a.csv_dir, ds, oracle, m, "train", a.metric)
            vt = C.load(a.csv_dir, ds, oracle, m, "vt", a.metric)
            if not tr or not vt:
                continue
            dg, cs = C.mean_abs_shift(tr, vt)
            pts.append(dict(ds=ds, oracle=oracle, model=m, gap=gap, dg=dg, n=len(cs)))
    if not pts:
        raise SystemExit("no CSVs found in --csv_dir")

    fig, ax = plt.subplots(figsize=(3.9, 3.1))
    C.style_axes(ax)

    # faint vertical tie per oracle condition
    for (ds, oracle) in {(p["ds"], p["oracle"]) for p in pts}:
        ys = [p["dg"] for p in pts if p["ds"] == ds and p["oracle"] == oracle]
        x = next(p["gap"] for p in pts if p["ds"] == ds and p["oracle"] == oracle)
        ax.plot([x, x], [min(ys), max(ys)], color="#CCCCCC", lw=.8, zorder=1)

    # least-squares line through all points, reported in the caption not the panel
    X = np.array([p["gap"] for p in pts]); Y = np.array([p["dg"] for p in pts])
    if len(set(X)) >= 5 and not a.logx:
        b, c = np.polyfit(X, Y, 1)
        xs = np.linspace(0, X.max() * 1.08, 50)
        ax.plot(xs, b * xs + c, color="#888888", lw=.8, ls=(0, (4, 3)), zorder=1)
    else:
        b = c = float("nan")
    r = float(np.corrcoef(X, Y)[0, 1]) if len(set(X)) > 1 else float("nan")

    for p in pts:
        ax.plot([p["gap"]], [p["dg"]], marker=SHAPE[p["model"]], ms=6,
                mfc=C.color_of(p["oracle"]), mec="white", mew=.9, zorder=4)
    if a.annotate:
        conds = sorted({(p["ds"], p["oracle"]) for p in pts},
                       key=lambda k: next(q["gap"] for q in pts if (q["ds"], q["oracle"]) == k))
        pos = (lambda v: np.log10(v)) if a.logx else (lambda v: v)
        span = pos(max(X)) - pos(min(X)) or 1.0
        prev_x, tier = None, 0
        for ds, oracle in conds:
            x = next(p["gap"] for p in pts if p["ds"] == ds and p["oracle"] == oracle)
            y = max(p["dg"] for p in pts if p["ds"] == ds and p["oracle"] == oracle)
            # stack labels when two conditions sit close together on the drawn axis
            tier = tier + 1 if (prev_x is not None and (pos(x) - pos(prev_x)) < .22 * span) else 0
            prev_x = x
            ax.annotate(f"{ds}\n{oracle}", (x, y), textcoords="offset points",
                        xytext=(0, 9 + 17 * tier), ha="center", fontsize=6, color="#555555",
                        linespacing=.95)

    ax.set_xlabel("evaluation classifier memorisation gap\n(train $-$ held-out accuracy)")
    ax.set_ylabel(r"mean $|\Delta\gamma|$ between references" "\n(grid steps)")
    if a.logx:
        from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator
        ax.set_xscale("log")
        ax.set_xlim(min(X) * .62, max(X) * 1.7)
        ticks = sorted(set(round(v, 4) for v in X))
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{t:.3f}".rstrip("0") for t in ticks]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xlim(left=-0.02)
    ax.set_ylim(bottom=-0.15, top=max(Y) * 1.35 + .2)

    handles = [plt.Line2D([], [], marker=SHAPE[m], ls="none", ms=5.5, mfc="#555555",
                          mec="white", mew=.8, label=C.MODELS[m]) for m in C.MODELS]
    shown = [o for o in want if any(p["oracle"] == o for p in pts)]
    lad = [o for o in shown if o in C.LADDER]
    for o in [x for x in shown if x not in C.LADDER]:
        handles.append(plt.Line2D([], [], marker="o", ls="none", ms=5.5, mfc=C.color_of(o),
                                  mec="white", mew=.8, label=f"{o} oracle"))
    if lad:   # one entry for the whole ramp; light to dark is more training epochs
        eps = [o.replace("ep", "") for o in lad]
        handles.append(plt.Line2D([], [], marker="o", ls="none", ms=5.5, mfc=C.color_of(lad[-1]),
                                  mec="white", mew=.8,
                                  label=f"duration ladder ({eps[0]}\u2013{eps[-1]} ep)"))
    ax.legend(handles=handles, loc="upper left", frameon=False, handletextpad=.4,
              labelspacing=.3, borderpad=.2, ncol=1)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = f"{a.out}.{ext}"
        fig.savefig(p)
        print("wrote", os.path.abspath(p))
    print(f"\npoints: {len(pts)}   fit: slope {b:.2f}, intercept {c:.2f}, Pearson r {r:.3f}")
    nx = len({p["gap"] for p in pts})
    if nx < 5:
        print(f"NOTE: only {nx} distinct oracles. The fit is carried by the highest-gap point; "
              f"report r as descriptive and add the duration ladder before claiming a trend.")
    else:
        print(f"{nx} distinct oracles spanning gap {min(X):.3f} to {max(X):.3f}.")
    print("caption numbers, per oracle condition:")
    for (ds, oracle) in sorted({(p["ds"], p["oracle"]) for p in pts}):
        sel = [p for p in pts if p["ds"] == ds and p["oracle"] == oracle]
        print(f"  {ds:<10} {oracle:<10} gap {sel[0]['gap']:.3f}   "
              + "  ".join(f"{C.MODELS[p['model']]} {p['dg']:.1f}" for p in sel))


if __name__ == "__main__":
    main()