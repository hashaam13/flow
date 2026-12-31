# Generative models for regulatory DNA

Code for **"Generative models for Regulatory DNA"**, which benchmarks a parameter-matched LSTM against
Dirichlet diffusion, Dirichlet flow matching and discrete flow matching on enhancers, G-quadruplexes and
Z-DNA. The code exactly as submitted, in its original flat layout, is the tag
[`lstm-submission`](../../tree/lstm-submission); `main` has the same code reorganised into the directory
layout below, with no change to the models or the evaluation.

The repository also holds the shared data loaders, baselines and evaluation metrics used by two related
projects:

- **Discrete flow matching for regulatory DNA** — DFM on human promoters and on melanoma and fly-brain
  enhancers, with classifier-free guidance. The paper's own code, results and checkpoints now live in
  [dfm-regulatory-dna](https://github.com/hashaam13/dfm-regulatory-dna); the files here are what the LSTM
  benchmark calls as a baseline.
- **Evaluation-oracle study** — how the choice of evaluation classifier changes FBD, guidance-scale
  selection and model ranking.

## Layout
```
architectures/   all network definitions (CNN, transformer, LSTM) and the guidance-ready model wrapper
training/        every training script: LSTM, transformer promoter, DFM, concat conditioning, oracle
sampling/        every generation script
evaluation/      FBD, k-mer, GC, motif, SEI scoring, checkpoint selection, manifests
figures/         plotting scripts and the paper figures
utils/           shared helpers (SEI, promoter dataset, dgm_utils)
configs/         Hydra configs (dataset, model)
slurm/           example SLURM jobs
results/         final numbers cited in the papers
```
**Run every script from the repository root**, for example `python sampling/lstm_generate.py ...`. Each
script adds the root to `sys.path`, and data and checkpoint paths are relative to the root (`data/`,
`checkpoints/`, `output_samples/`). Data, checkpoints and samples are not in the repo (see `.gitignore`).
Datasets are the Zenodo records cited in the papers; `evaluation/motif_analysis.py` needs the JASPAR 2024
CORE vertebrate and insect meme files in the root.

## Files by paper
| | architectures | training | sampling | evaluation |
|---|---|---|---|---|
| **LSTM** | `lstm_model.py`, `lstm_model1.py`, `lstm_promoter_model.py`, `transformer_promoter_model.py` | `lstm_train1.py`, `lstm_promoter_train.py`, `transformer_promoter_train.py` | `lstm_generate*.py`, `lstm_flybrain_gen.py`, `lstm_promoter_generate.py`, `transformer_promoter_generate.py` | `lstm_promoter_eval.py`, `lstm_promoter_signal_ablation.py`; shared metrics below |
| **Shared evaluation** | | | | `metrics.py`, `evaluation.py`, `motif_analysis.py`, `gc_kmer_analysis.py`, `seq_metrics.py`, `dgm_eval.py`, `uncond_eval.py` |
| **DFM baseline** | `models.py`, `dna_model.py`, `dna_model_concat.py`, `promotor_model_trans.py`, `promoter_model.py`, `model/` | `train.py`, `train_concat.py`, `dna_flow.py`, `discrete_flow.py`, `promoter_flow.py` | `melanoma_gen*.py`, `flybrain_gen*.py`, `dna_gen.py`, `promoter_gen.py`, `promogen.py`, `generate_concat.py` | `melanoma_eval.py`, `mel_eval.py`, `flybrain_eval.py`, `fb_eval.py`, `dirichlet_*_eval.py`, `promo_evaluation.py`, `compare_models.py`, `compute_sei_scores.py` |
| **Oracle study** | | `train_oracle.py`, `dgm_crossfit_classifier.py` | | `ckpt_select.py`, `dgm_eval.py`, `make_manifest.py`, `dgm_diagnose.py`, `dgm_ceiling.py`, `dgm_token_sensitivity.py`; `figures/fig2_causal.py`, `slurm/run_ckpt_sweep.sh` |

`evaluation/promoter_mcmc.py`, `training/train_sei_proxy_jax.py` and `evaluation/promo_perplexity.py` are
SEI-based promoter scoring utilities. `training/dgm_train_guidance.py` and `sampling/dgm_sample.py` belong
to the DFM work and are kept here only so the `lstm-submission` tag remains self-contained.

## Sequence-level analysis

```bash
python evaluation/run_seq_analysis.py \
  --dataset "Melanoma Enhancer:data/DeepMEL2_data.pkl:output_samples/lstm_mel_s0.npy" \
  --out_dir results/seq_analysis --only metrics gc_kmer
```

GC-content Wasserstein distance, k-mer Jensen-Shannon divergence and Pearson correlation for k = 1..6,
diversity, uniqueness and memorization. The `motif` stage needs `fimo` from the MEME suite (a separate
conda environment in our setup) and the JASPAR 2024 CORE vertebrate and insect meme files in the
repository root.

## FBD

`utils/dgm_utils.py` provides two estimators. `fbd_fixed` computes Tr sqrt(S1 S2) as the sum of
square-rooted eigenvalues of S1^(1/2) S2 S1^(1/2) in float64, which is the same quantity as
`scipy.linalg.sqrtm(S1 @ S2)` used by Stark et al. and is the numerically stable form. **Use this one**; all
published values are comparable with it. `fbd_legacy` symmetrises `S1 @ S2` before the eigendecomposition,
which changes the eigenvalues and biases FBD upward. It is retained only to reproduce our earlier tables.

Embeddings are the 128-dimensional output of the first linear layer of the classifier head, after mean
pooling over sequence positions, matching the reference implementation exactly.

FBD is biased upward at small sample sizes, so always compare at matched n. Melanoma's test split holds
9,012 sequences; fly brain uses 10,000 throughout.

## Checkpoints

Model checkpoints are not in this repository: GitHub caps individual files at 100 MB and the sweeps run to
many epochs. They are archived on Zenodo alongside the datasets; see the data availability statement of the
relevant paper. The DFM enhancer checkpoints are at
[10.5281/zenodo.25842317](https://doi.org/10.5281/zenodo.25842317).
