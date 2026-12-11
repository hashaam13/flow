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

## Guidance in probability space
`sampling/guidance.py` implements Eq. (9) of the manuscript exactly for the mixture path. The solver's rate is
affine in the posterior, so guidance is a linear mix of the two softmax outputs, `p_u + gamma (p_c - p_u)`, in
expectation and to first order in the step size. For gamma > 1 the result can leave the simplex and is repaired
with `--repair clamp|project`. `--guidance_space logit` reproduces the original logit-space guidance.

```bash
python sampling/dgm_sample.py --mode cfg --guidance_space prob --cfg_scales 1 2 3 5 7 --nfe 100 \
  --base_ckpt checkpoints/cond_uniform_melanoma_epoch_2000.pth --num_classes 47 \
  --out_dir output_samples/p_prob_nfe100
python evaluation/dgm_eval.py ...   # scores everything listed in <out_dir>/manifest.csv
```
Each run prints the fraction of position-steps that left the simplex. Use a separate `--out_dir` per setting
and per NFE. Samples from other codebases (Dirichlet FM) enter the same protocol via `evaluation/make_manifest.py`.
