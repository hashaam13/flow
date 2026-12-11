"""Shared configuration for the figure and table scripts.

Everything here is a number dgm_eval.py PRINTED but did not write into its CSV: the
valid-vs-test FBD floor per class, and classifier accuracy on REAL sequences of each
class under each reference split. Copy them from the run logs; do not invent them.

To add the deliberately-overfit oracle, append an entry to ORACLES with its CSV prefix
and fill FLOOR / REAL_ACC from that run's output. Nothing else needs to change.
"""

# CSV naming: f"{prefix}_{model}_{ref}_matched.csv", ref in {"train", "vt"}
ORACLES = {
    ("fly brain", "released"):  "fb",
    ("fly brain", "validated"): "fb2",
    ("melanoma", "released"):   "mel",
    ("melanoma", "validated"):  "mel2",
    # duration ladder: same architecture, data, optimiser and regularisation as the
    # validated oracle; only the number of training epochs differs.
    ("fly brain", "ep5"):  "fbep5",
    ("fly brain", "ep15"): "fbep15",
    ("fly brain", "ep40"): "fbep40",
    ("fly brain", "ep80"): "fbep80",
}
LADDER = ["ep5", "ep15", "ep40", "ep80"]
MODELS = {"dfm": "DFM", "dir": "Dirichlet FM", "lstm": "LSTM"}
DATASETS = ["fly brain", "melanoma"]
# default display set. Figure 1 would be unreadable with the ladder (16 curves per panel), so it
# keeps these two; Figure 2 takes --oracles all. Both scripts accept --oracles to override.
ORACLE_ORDER = ["released", "validated"]
ALL_ORACLES = ORACLE_ORDER + LADDER
CLASSES = [1, 2, 3, 4, 5]

# valid-vs-test FBD floor, fbd_legacy, at matched n. Needed only by Figure 1 and Table 3, which
# normalise by it; Figure 2 uses selections and gaps alone, so the ladder can go in before these
# are filled. Copy each one from that checkpoint's dgm_eval floor block.
FLOOR = {
    ("fly brain", "released"):  {1: 5.18, 2: 2.81, 3: 5.55, 4: 3.55, 5: 7.12},
    ("fly brain", "validated"): {1: 2.80, 2: 2.88, 3: 4.18, 4: 3.31, 5: 3.90},
    ("melanoma", "released"):   {1: 3.17, 2: 4.60, 3: 9.38, 4: 1.59, 5: 3.17},
    ("melanoma", "validated"):  {1: 2.62, 2: 3.90, 3: 7.49, 4: 2.55, 5: 3.65},
    # ("fly brain", "ep5"):  {1: ?, 2: ?, 3: ?, 4: ?, 5: ?},
    # ("fly brain", "ep15"): {...},
    # ("fly brain", "ep40"): {...},
    # ("fly brain", "ep80"): {...},
}

# classifier accuracy on REAL sequences, per reference split
REAL_ACC = {
    ("fly brain", "released"):  {"train": {1: .75, 2: .90, 3: .91, 4: .40, 5: .91},
                                 "vt":    {1: .20, 2: .28, 3: .21, 4: .10, 5: .18}},
    ("fly brain", "validated"): {"train": {1: .29, 2: .26, 3: .63, 4: .05, 5: .64},
                                 "vt":    {1: .22, 2: .19, 3: .47, 4: .03, 5: .43}},
    ("melanoma", "released"):   {"train": {1: .29, 2: .23, 3: .00, 4: .07, 5: .19},
                                 "vt":    {1: .23, 2: .18, 3: .00, 4: .05, 5: .10}},
    ("melanoma", "validated"):  {"train": {1: .16, 2: .24, 3: .00, 4: .09, 5: .17},
                                 "vt":    {1: .13, 2: .21, 3: .00, 4: .07, 5: .12}},
    ("fly brain", "ep5"):  {"train": {1: 0.368, 2: 0.343, 3: 0.319, 4: 0.006, 5: 0.440},
                            "vt":    {1: 0.326, 2: 0.333, 3: 0.306, 4: 0.007, 5: 0.382}},
    ("fly brain", "ep15"): {"train": {1: 0.517, 2: 0.349, 3: 0.511, 4: 0.019, 5: 0.562},
                            "vt":    {1: 0.410, 2: 0.283, 3: 0.352, 4: 0.016, 5: 0.369}},
    ("fly brain", "ep40"): {"train": {1: 0.646, 2: 0.649, 3: 0.882, 4: 0.073, 5: 0.836},
                            "vt":    {1: 0.330, 2: 0.261, 3: 0.435, 4: 0.036, 5: 0.350}},
    ("fly brain", "ep80"): {"train": {1: 0.845, 2: 0.764, 3: 0.953, 4: 0.317, 5: 0.807},
                            "vt":    {1: 0.390, 2: 0.251, 3: 0.466, 4: 0.086, 5: 0.275}},
}

REF_LABEL = {"train": "train reference", "vt": "held-out reference"}

# colourblind-safe: oracle sets the hue, reference sets the line style. The ladder gets a
# sequential ramp so that "more training" reads as a direction rather than as four new categories.
COLOR = {"released": "#CC6677", "validated": "#4477AA"}
COLOR.update(dict(zip(LADDER, ["#CFE3B4", "#A0C96D", "#6A9A32", "#3B5E14"])))


def color_of(oracle):
    return COLOR.get(oracle, "#888888")
STYLE = {"train": (0, (5, 2)), "vt": "solid"}
MARKER = {"train": "s", "vt": "o"}


def gamma(param):
    """'cfg2.0' or '2' -> 2.0"""
    p = str(param)
    return float(p[3:] if p.startswith("cfg") else p)


def mem_gap(ds, oracle):
    """Mean over classes of (train accuracy - held-out accuracy) on REAL sequences."""
    a = REAL_ACC[(ds, oracle)]
    return sum(a["train"][c] - a["vt"][c] for c in CLASSES) / len(CLASSES)


def load(csv_dir, ds, oracle, model, ref, metric="fbd_legacy"):
    """-> {cls: {gamma: value}}, averaged over sampling seeds. None if the file is absent."""
    import csv as _csv
    import os
    from collections import defaultdict
    path = os.path.join(csv_dir, f"{ORACLES[(ds, oracle)]}_{model}_{ref}_matched.csv")
    if not os.path.exists(path):
        return None
    acc = defaultdict(lambda: defaultdict(list))
    with open(path) as f:
        for row in _csv.DictReader(f):
            acc[int(row["cls"])][gamma(row["param"])].append(float(row[metric]))
    return {c: {g: sum(v) / len(v) for g, v in gs.items()} for c, gs in acc.items()}


def selected(curve):
    """Per-class argmin -> {cls: gamma}."""
    return {c: min(gs, key=lambda g: gs[g]) for c, gs in curve.items()}


def mean_abs_shift(train_curve, vt_curve):
    s1, s2 = selected(train_curve), selected(vt_curve)
    cs = sorted(set(s1) & set(s2))
    return sum(abs(s1[c] - s2[c]) for c in cs) / len(cs), cs


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, labelsize=7)
    ax.grid(axis="y", lw=.4, color="#DDDDDD", zorder=0)
    ax.set_axisbelow(True)


def rc():
    import matplotlib
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": .7, "lines.linewidth": 1.3, "savefig.bbox": "tight",
        "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    })