# Generative models for regulatory DNA

Code for two papers that share data, baselines and evaluation, plus the evaluation-oracle study that
grew out of them.

1. **Discrete flow matching for regulatory DNA**: DFM on human promoters and on melanoma and fly-brain
   enhancers, compared with Dirichlet and Fisher flow matching; conditional generation with
   classifier-free guidance.
2. **Generative models for regulatory DNA**: a parameter-matched LSTM baseline against Dirichlet diffusion
   and flow matching and DFM (submitted to Briefings in Bioinformatics). The code as submitted, with the
   original flat layout, is the tag `lstm-submission`.
3. **Evaluation-oracle study**: how the evaluation classifier changes FBD, guidance-scale selection and model
   ranking.

## Layout
```
architectures/   all network definitions (CNN, transformer, LSTM) and the guidance-ready model wrapper
training/        every training script: DFM, concat conditioning, LSTM, transformer promoter, guidance net, oracle
sampling/        every generation script, and guidance.py (logit and probability-space CFG)
evaluation/      FBD, k-mer, GC, motif, SEI scoring, checkpoint selection, manifests
figures/         plotting scripts and the paper figures
utils/           shared helpers (SEI, promoter dataset, dgm_utils)
configs/         Hydra configs (dataset, model)
slurm/           example SLURM jobs
results/         final numbers cited in the papers
```
**Run every script from the repository root**, for example `python sampling/dgm_sample.py ...`. Each script adds
the root to `sys.path`, and data and checkpoint paths are relative to the root (`data/`, `checkpoints/`,
`output_samples/`). Data, checkpoints and samples are not in the repo (see `.gitignore`). Datasets are the Zenodo
records cited in the papers; `evaluation/motif_analysis.py` needs the JASPAR 2024 CORE vertebrate and insect
meme files in the root.

## Files by paper
| | architectures | training | sampling | evaluation |
|---|---|---|---|---|
| **DFM** | `models.py`, `dna_model.py`, `dna_model_concat.py`, `promotor_model_trans.py`, `promoter_model.py`, `model/` | `train.py`, `train_concat.py`, `dna_flow.py`, `discrete_flow.py`, `promoter_flow.py` | `melanoma_gen*.py`, `flybrain_gen*.py`, `dna_gen.py`, `promoter_gen.py`, `promogen.py`, `generate_concat.py` | `melanoma_eval.py`, `mel_eval.py`, `flybrain_eval.py`, `fb_eval.py`, `dirichlet_*_eval.py`, `promo_evaluation.py`, `compare_models.py`, `compute_sei_scores.py` |
| **LSTM** | `lstm_model.py`, `lstm_model1.py`, `lstm_promoter_model.py`, `transformer_promoter_model.py` | `lstm_train1.py`, `lstm_promoter_train.py`, `transformer_promoter_train.py` | `lstm_generate*.py`, `lstm_flybrain_gen.py`, `lstm_promoter_generate.py`, `transformer_promoter_generate.py` | `lstm_promoter_eval.py`, `lstm_promoter_signal_ablation.py`; shared metrics below |
| **Shared evaluation** | | | | `metrics.py`, `evaluation.py`, `motif_analysis.py`, `gc_kmer_analysis.py`, `seq_metrics.py` |
| **Oracle study** | | `train_oracle.py`, `dgm_crossfit_classifier.py` | | `ckpt_select.py`, `dgm_eval.py`, `make_manifest.py`, `dgm_diagnose.py`, `dgm_ceiling.py`, `dgm_token_sensitivity.py`; `figures/fig2_causal.py`, `slurm/run_ckpt_sweep.sh` |

`training/dgm_train_guidance.py` and `sampling/dgm_sample.py --mode dgm` test learned exact guidance (Wan et al.)
as an alternative to classifier-free guidance. `evaluation/promoter_mcmc.py`, `training/train_sei_proxy_jax.py`
and `evaluation/promo_perplexity.py` are SEI-based promoter scoring utilities.

## Reproducing the enhancer results

Every number in the DFM paper comes from the commands below. Data, checkpoints and generated samples are
not in the repo; datasets are the Zenodo records cited in the papers.

Throughout, `--stacks` is the **evaluation classifier's** stack count and `--base_stacks` the **generative
model's**. The released melanoma classifier has 4 stacks and 47 classes; the released fly-brain classifier
has 1 stack and 81 classes. Both generative models use 4 stacks (the 5-layer dilated block repeated four
times, hence the 20 convolutional layers described in the paper).

```bash
MELCLF='checkpoints/classifiers/clsMELclean_cnn_dropout02_2023-12-31_12-26-28/epoch=9-step=5540.ckpt'
FBCLF='checkpoints/classifiers/clsDNAclean_cnn_1stack_2023-12-30_15-01-30/epoch=15-step=10480.ckpt'
```

### 1. Train

The recipe below is the corrected one described in the paper: no dropout, peak lr 5e-4 with warmup and
cosine decay, and an exponential moving average of the weights. Earlier checkpoints used dropout 0.3 and a
constant lr of 2e-4 and are not comparable; see the training-recipe section of the paper.

```bash
# conditional, masked source
python training/dna_flow.py dataset=deepmel2 model=cnn source_distribution=mask \
  train.epochs=1000 train.batch_size=256 train.lr=5e-4 model.p_dropout=0.0 \
  train.classifier_free_guidance=true
# unconditional: classifier_free_guidance=false
# uniform source:  source_distribution=uniform
```

Checkpoints are written as `checkpoints/{dataset}_{model}_{source}_{cond|uncond}_epoch_{N}.pth`, with EMA
weights in `model_state_dict` and raw weights in `raw_state_dict`. `train.resume=<ckpt>` restores weights,
optimizer, scaler and epoch. See `slurm/train_*.sh` for the jobs as run.

### 2. Select a checkpoint

Selection is on the **validation** split (`our_rule_valid`) and reporting on the **test** split
(`test_report`), so the two never use the same data. Do not take the minimum of `test_report`.

```bash
python evaluation/ckpt_select.py \
  --ckpt_glob 'checkpoints/deepflybrain_cnn_mask_cond_epoch_*.pth' \
  --epochs 400 600 800 900 1000 --source mask \
  --data_path data/DeepFlyBrain_data.pkl \
  --clf_released "$FBCLF" --clf_validated checkpoints/fb_oracle_val.ckpt \
  --num_classes 81 --hidden 128 --stacks 1 --base_stacks 4 \
  --n_samples 1000 --out_csv results/ckpt_select_mask_cond_fb.csv
```

The checkpoints reported in the paper, all chosen this way:

| model | checkpoint | valid | test |
|---|---|---|---|
| melanoma, conditional, masked | `deepmel2_cnn_mask_cond_epoch_1000.pth` | 4.72 | 5.22 |
| melanoma, conditional, uniform | `deepmel2_cnn_uniform_epoch_900.pth` | 6.50 | 10.03 |
| fly brain, conditional, masked | `deepflybrain_cnn_mask_cond_epoch_900.pth` | 9.18 | 7.84 |
| fly brain, conditional, uniform | `deepflybrain_cnn_uniform_epoch_950.pth` | 11.31 | 8.53 |

### 3. Conditional generation and guidance sweep

```bash
python sampling/dgm_sample.py --mode cfg \
  --base_ckpt checkpoints/deepmel2_cnn_mask_cond_epoch_1000.pth --source mask \
  --num_classes 47 --base_hidden 128 --base_stacks 4 \
  --classes 1 2 3 4 5 --cfg_scales 1 2 3 5 7 --seeds 0 1 2 \
  --n_samples 1000 --nfe 100 --guidance_space logit \
  --out_dir output_samples/guid_mask_mel_ep1000

python evaluation/dgm_eval.py \
  --manifest output_samples/guid_mask_mel_ep1000/manifest.csv \
  --data_path data/DeepMEL2_data.pkl \
  --clfA "$MELCLF" --hiddenA 128 --stacksA 4 --num_classes 47 \
  --real_splits valid test --match_n --floor \
  --out_csv results/mel_mask_ep1000_guidance.csv
```

`--floor` additionally reports the **real-data floor**: the FBD between a class's validation and test
sequences at the same sample size, which is what a perfect generator would score. With `--out_csv` or
`--ref_csv` those floors and the real-sequence class accuracies are written to a `*_reference.csv`.

### 4. Unconditional generation

The unconditional models are reported at the final epoch (1000) with no checkpoint selection. This is
deliberate: taking the last checkpoint blind cannot be accused of tuning on the evaluation metric, and
the margin over the baselines is large enough that selection would not change the conclusion.

```bash
python sampling/uncond_sample.py \
  --ckpt checkpoints/deepmel2_cnn_mask_uncond_epoch_1000.pth \
  --source mask --nfe 100 --n_samples 10000 --seeds 0 1 2 3 4 \
  --hidden 128 --stacks 4 --out_prefix output_samples/mel_uncond_mask

python evaluation/uncond_eval.py \
  --gen output_samples/mel_uncond_mask_s*.npy \
  --data_path data/DeepMEL2_data.pkl --clf "$MELCLF" \
  --hidden 128 --stacks 4 --num_classes 47 \
  --splits train test --n 10000 --out_csv results/mel_uncond_mask.csv
```

Melanoma's test split holds 9,012 sequences, so `--n 10000` evaluates that split at 9,012; fly brain uses
10,000 throughout. FBD is biased upward at small n, so always compare at matched n.

### 5. Sequence-level analysis

```bash
python evaluation/run_seq_analysis.py \
  --dataset "Melanoma Enhancer:data/DeepMEL2_data.pkl:output_samples/mel_uncond_mask_s0.npy" \
  --out_dir results/seq_analysis --only metrics gc_kmer
```

GC-content Wasserstein distance, k-mer Jensen-Shannon divergence and Pearson correlation for k = 1..6,
diversity, uniqueness and memorization. The `motif` stage needs `fimo` from the MEME suite (a separate
conda environment in our setup) and the JASPAR 2024 CORE vertebrate and insect meme files in the
repository root.

### 6. Check the manuscript against the data

```bash
python evaluation/check_paper_numbers.py path/to/manuscript.tex
```

Re-derives every machine-checkable value from `results/*.csv` and verifies it appears in the right table of
the LaTeX source: FBD means and standard deviations, GC and k-mer statistics, motif counts, conditional
class means and per-class bests, the real-data floors, and the checkpoint sweeps. It also checks that a
sample size claimed in a caption is one the table's own data uses, and that a quoted sweep value is the
validation-selected checkpoint rather than the test-split minimum. Exit status 1 on any mismatch. It prints
what it cannot check — the published baselines and the values carried from the earlier manuscript.

## FBD

`utils/dgm_utils.py` provides two estimators. `fbd_fixed` computes Tr sqrt(S1 S2) as the sum of
square-rooted eigenvalues of S1^(1/2) S2 S1^(1/2) in float64, which is the same quantity as
`scipy.linalg.sqrtm(S1 @ S2)` used by Stark et al. and is the numerically stable form. **Use this one**; all
published values are comparable with it. `fbd_legacy` symmetrises `S1 @ S2` before the eigendecomposition,
which changes the eigenvalues and biases FBD upward. It is retained only to reproduce our earlier tables.

Embeddings are the 128-dimensional output of the first linear layer of the classifier head, after mean
pooling over sequence positions, matching the reference implementation exactly.

## Classifier-free guidance

`sampling/guidance.py` implements guidance for the mixture path. The default and the method reported in the
paper is `--guidance_space logit`: the conditional and unconditional logits are extrapolated before the
softmax, so guidance reweights which token a jump selects and leaves the jump timing, set by the
scheduler's exit rate, unchanged.

`--guidance_space prob` is an implemented alternative that mixes the two softmax outputs directly,
`p_u + gamma (p_c - p_u)`, repaired with `--repair clamp|project` when the result leaves the simplex, and
`--guidance_space geom` takes the geometric mean. Neither beats logit space at its best operating point and
neither is reported in the paper; the probability-space rows are the `cfgp*` entries in the guidance CSVs.
`training/dgm_train_guidance.py` with `sampling/dgm_sample.py --mode dgm` tests learned exact guidance
(Wan et al.) as a further alternative.

## Checkpoints

Model checkpoints are not in this repository: GitHub caps individual files at 100 MB and the sweeps run to
many epochs. They are archived on Zenodo alongside the datasets; see the data availability statement of the
relevant paper.
