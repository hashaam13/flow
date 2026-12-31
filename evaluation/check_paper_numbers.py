#!/usr/bin/env python3
"""Re-derive every machine-checkable number in the manuscript from results/*.csv
and check it appears in the LaTeX source, inside the right table.

    python evaluation/check_paper_numbers.py ../paper/cas-sc-template.tex

Exit status 0 if everything matches, 1 if anything does not. Values with no file
behind them (published baselines, numbers carried from the earlier manuscript)
are listed at the end as unchecked rather than silently passed.

Why this exists: the values in the paper are produced by one set of scripts and
typed into LaTeX by hand or by edit scripts. Nothing otherwise connects the two,
so a transcription error survives every proofread. Run this after any change to
results/ or to the manuscript.
"""
import argparse, csv, os, re, statistics as st, sys
from collections import defaultdict

OK, BAD, SKIP = [], [], []
TABLE_NS, COND_NS = {}, {}


def rows(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return list(csv.DictReader(fh))


def block(tex, label):
    """The \\begin{table}..\\end{table} (or figure) containing \\label{label}."""
    m = re.search(r"\\label\{%s\}" % re.escape(label), tex)
    if not m:
        return None
    start = max(tex.rfind(r"\begin{table}", 0, m.start()),
                tex.rfind(r"\begin{table*}", 0, m.start()))
    end = tex.find(r"\end{table", m.end())
    return tex[start:end] if start >= 0 and end > 0 else None


def want(tag, value, tex, label=None, row=None):
    """Assert `value` appears in the document, optionally inside table `label`
    and on a line matching `row`."""
    hay = tex
    if label:
        hay = block(tex, label)
        if hay is None:
            SKIP.append(f"{tag}: table {label} not found")
            return
    if row:
        # a LaTeX row may span several source lines, so split on row
        # terminators rather than newlines before matching
        chunks = [c for c in re.split(r"\\\\(?:\[[^\]]*\])?", hay) if re.search(row, c)]
        if not chunks:
            SKIP.append(f"{tag}: no row matching /{row}/ in {label}")
            return
        hay = "\n".join(chunks)
    (OK if value in hay else BAD).append(f"{tag}: {value}" + (f"  [{label}/{row}]" if label else ""))


def fbd(rs, split):
    v = [float(x["fbd_fixed"]) for x in rs if x["split"] == split]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), sorted({int(x["n"]) for x in rs if x["split"] == split})


def guided(rs):
    """(cls, gamma) -> mean fbd_fixed and mean accA, logit space only."""
    f, a = defaultdict(list), defaultdict(list)
    for x in rs:
        p = x["param"]
        if p.startswith("cfgp"):
            continue
        g = float(p.replace("cfg", ""))
        f[(int(x["cls"]), g)].append(float(x["fbd_fixed"]))
        if x.get("accA"):
            a[(int(x["cls"]), g)].append(float(x["accA"]))
    return f, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tex", help="path to the manuscript .tex")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    tex = open(args.tex, encoding="utf-8").read()
    R = args.results.rstrip("/") + "/"

    # ---- unconditional FBD ----------------------------------------------
    for lab, f, src in [("melanoma", "mel_uncond_mask.csv", "masked"),
                        ("melanoma", "mel_uncond_uniform.csv", "uniform"),
                        ("fly brain", "fb_uncond_mask_released.csv", "masked"),
                        ("fly brain", "fb_uncond_uniform_released.csv", "uniform")]:
        rs = rows(R + f)
        if rs is None:
            SKIP.append(f"uncond {lab} {src}: {f} missing"); continue
        for split, tbl in (("train", "tab:fbd_train"), ("test", "tab:fbd_test")):
            m, s, ns = fbd(rs, split)
            want(f"FBD {lab} {src} {split}", f"{m:.2f}$\\pm${s:.2f}", tex,
                 tbl, rf"{src} source")
            TABLE_NS.setdefault(tbl, set()).update(ns)

    # ---- sequence-level composition --------------------------------------
    for src, d in (("masked", "seq_analysis"), ("uniform", "seq_analysis_uniform")):
        rs = rows(f"{R}{d}/metrics/sequence_metrics_summary.csv")
        if rs is None:
            SKIP.append(f"seq metrics {src}: {d} missing"); continue
        for r in rs:
            if not r.get("gc_wasserstein"):
                continue
            ds = "Melanoma" if "Melanoma" in r["dataset"] else "Fly Brain"
            want(f"GC {src} {ds}", f"{float(r['gc_wasserstein']):.4f}", tex,
                 "tab:seq_metrics", rf"{src} \(ours\)")
            want(f"diversity {src} {ds}", f"{float(r['gen_diversity_mean']):.4f}", tex,
                 "tab:seq_metrics", rf"{src} \(ours\)")

    # ---- k-mer ------------------------------------------------------------
    for src, d in (("masked", "seq_analysis"), ("uniform", "seq_analysis_uniform")):
        rs = rows(f"{R}{d}/gc_kmer/kmer_statistics.csv")
        if rs is None:
            SKIP.append(f"k-mer {src}: {d} missing"); continue
        for r in rs:
            if int(r["k"]) < 3:
                continue
            want(f"JS {src} {r['dataset']} k={r['k']}",
                 f"{float(r['JS_divergence']) * 100:.2f}", tex, "tab:kmer", rf"{src} \(ours\)")
            want(f"r  {src} {r['dataset']} k={r['k']}",
                 f"{float(r['Pearson_r']):.4f}", tex, "tab:kmer", rf"{src} \(ours\)")

    # ---- motif ------------------------------------------------------------
    for lab, f in (("melanoma", "motif_summary_mel.csv"), ("fly brain", "motif_summary_fb.csv")):
        rs = rows(R + f)
        if rs is None:
            SKIP.append(f"motif {lab}: {f} missing"); continue
        for r in rs:
            for col in ("n_motifs_tested", "n_sig_gen", "n_enriched_gen",
                        "n_depleted_gen", "n_sig_random"):
                want(f"motif {lab} {col}", r[col], tex, "tab:motif")

    # ---- conditional ------------------------------------------------------
    cond = [("melanoma", "masked", "mel_mask_ep1000_guidance.csv"),
            ("melanoma", "uniform", "mel_ep900_guidance.csv"),
            ("melanoma", "dirichlet", "mel_dirichlet.csv"),
            ("fly brain", "masked", "fb_mask_ep900_guidance.csv"),
            ("fly brain", "uniform", "fb_ep950_guidance_released.csv"),
            ("fly brain", "dirichlet", "fb_dir_vt_matched.csv")]
    for lab, src, f in cond:
        rs = rows(R + f)
        if rs is None:
            SKIP.append(f"cond {lab} {src}: {f} missing"); continue
        fb_, acc = guided(rs)
        cls = sorted({c for c, _ in fb_})
        for x in rs:
            COND_NS[(lab, int(x["cls"]))] = int(x["n"])
        if src != "dirichlet":
            for g in (1, 2, 3, 5, 7):
                if all((c, float(g)) in fb_ for c in cls):
                    m = st.mean([st.mean(fb_[(c, float(g))]) for c in cls])
                    want(f"cond {lab} {src} g={g}", f"{m:.2f}", tex, "tab:cond", src.capitalize())
                    if all((c, float(g)) in acc for c in cls):
                        am = st.mean([st.mean(acc[(c, float(g))]) for c in cls])
                        want(f"acc  {lab} {src} g={g}", f"({am:.2f})", tex, "tab:cond", src.capitalize())
        rowpat = {"masked": r"masked", "uniform": r"uniform", "dirichlet": r"Dirichlet"}[src]
        for c in cls:
            best = min(st.mean(v) for (cc, g), v in fb_.items() if cc == c)
            want(f"best {lab} {src} cls{c}", f"{best:.2f}", tex, "tab:cond_class", rowpat)

    # ---- real-data floors -------------------------------------------------
    for lab, f, pat in (("melanoma", "mel_mask_ep1000_reference.csv", "floor"),
                        ("fly brain", "fb_mask_ep900_reference.csv", "floor")):
        rs = rows(R + f)
        if rs is None:
            SKIP.append(f"floors {lab}: {f} missing — run dgm_eval.py --floor --ref_csv"); continue
        for r in rs:
            want(f"floor {lab} cls{r['cls']}", f"{float(r['fbd_fixed_floor']):.2f}",
                 tex, "tab:cond_class", pat)

    # ---- checkpoint sweeps ------------------------------------------------
    # A reported sweep value must be the TEST FBD of the checkpoint chosen on
    # the VALIDATION split (column our_rule_valid), never the minimum of the
    # test column. Quoting the test minimum is selecting and reporting on the
    # same split, which is the error this block exists to catch.
    sweeps = {"old mel uniform": ["ckpt_select_mel.csv", "ckpt_select_mel2.csv"],
              "new mel uniform": ["ckpt_select_mel5.csv"],
              "new mel mask": ["ckpt_select_mask_cond_mel.csv"],
              "new fb mask": ["ckpt_select_mask_cond_fb.csv"],
              "new fb uniform": ["ckpt_select_fb3.csv"]}
    for lab, fs in sweeps.items():
        rs = []
        for f in fs:
            got = rows(R + f)
            if got:
                rs += got
        if not rs:
            SKIP.append(f"sweep {lab}: files missing"); continue
        if "our_rule_valid" not in rs[0]:
            SKIP.append(f"sweep {lab}: no our_rule_valid column, cannot check selection")
            continue
        sel = min(rs, key=lambda x: float(x["our_rule_valid"]))
        sel_test = float(sel["test_report"])
        test_min = min(float(x["test_report"]) for x in rs)
        want(f"sweep {lab} selected-on-valid test", f"{sel_test:.2f}", tex)
        # Only a problem if the correct value is absent: the test minimum can
        # legitimately appear as the end of a quoted spread, or coincide with
        # an unrelated per-class value elsewhere in the paper.
        if (abs(test_min - sel_test) > 5e-3
                and f"{sel_test:.2f}" not in tex
                and f"{test_min:.2f}" in tex):
            BAD.append(f"sweep {lab}: the test-split minimum {test_min:.2f} "
                       f"(epoch {min(rs, key=lambda x: float(x['test_report']))['epoch']}) appears in the "
                       f"manuscript; the validation-selected value is {sel_test:.2f} "
                       f"(epoch {sel['epoch']}) -- selecting on test")
        if lab == "old mel uniform":
            want("sweep old worst", f"{max(float(x['test_report']) for x in rs):.2f}", tex)

    # ---- sample sizes claimed in captions --------------------------------
    # A caption may only name an n that the table's own data actually uses.
    # Tables with no CSV behind them (the promoter MSE table) may name none:
    # a stray sample size there is how a caption edit lands on the wrong table.
    TABLE_NS.setdefault("tab:promoter_mse", set())
    for (c, g), v in COND_NS.items():
        TABLE_NS.setdefault("tab:cond", set()).add(v)
        TABLE_NS.setdefault("tab:cond_class", set()).add(v)
    for tbl, allowed in TABLE_NS.items():
        cap = block(tex, tbl)
        if cap is None:
            continue
        cap = cap[:cap.find(r"\\begin{tabular")] if r"\\begin{tabular" in cap else cap
        for claimed in re.findall(r"n *= *\$?([0-9]{1,3}(?:\{,\}|,)?[0-9]{3})", cap):
            n = int(claimed.replace("{,}", "").replace(",", ""))
            if n not in allowed:
                BAD.append(f"caption of {tbl} claims n={n}; its data uses "
                           + (str(sorted(allowed)) if allowed else "no CSV-backed n at all"))

    # ---- report -----------------------------------------------------------
    print(f"checked {len(OK) + len(BAD)} values from {args.results}/")
    if BAD:
        print(f"\n{len(BAD)} MISMATCH(ES) — not found where expected:")
        for b in BAD:
            print("  ", b)
    if SKIP:
        print(f"\n{len(SKIP)} skipped (no data file):")
        for s in SKIP:
            print("  ", s)
    print("""
Not checked by this script, because no file in this repo holds them:
  - published baselines (Random, Language Model, Linear FM, Dirichlet FM,
    Fisher FM, and the promoter MSE table) - from Stark et al. and Davis et al.
  - Dirichlet FM and random rows in the sequence-level and motif tables, and
    the promoter activity figures - carried from the earlier manuscript
  - dataset split sizes in the Datasets section""")
    print("\nOK" if not BAD else "\nFAILED")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())
