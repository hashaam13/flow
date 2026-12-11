# Generative models for regulatory DNA

Code for two papers that share data, baselines and evaluation, plus the evaluation-oracle study that
grew out of them.

1. **Discrete flow matching for regulatory DNA**: DFM on human promoters and on melanoma and fly-brain
   enhancers, compared with Dirichlet and Fisher flow matching; conditional generation with
   classifier-free guidance.
2. **Generative models for regulatory DNA**: a parameter-matched LSTM baseline against Dirichlet diffusion
   and flow matching and DFM (submitted to Briefings in Bioinformatics). Tagged `lstm-submission`.
3. **Evaluation-oracle study**: how the evaluation classifier changes FBD, guidance-scale selection and model
   ranking (`ckpt_select.py`, `train_oracle.py`, `seq_metrics.py`, `fig2_causal.py`).

Data, checkpoints and generated samples are not in the repo (see `.gitignore`). Datasets are the Zenodo
records cited in the papers. `motif_analysis.py` needs the JASPAR 2024 CORE vertebrate and insect meme files.
Many scripts still contain absolute paths (`/home/hmuhammad/flow/...`); edit them or run from that layout.

## DFM paper
| Area | Files |
|---|---|
| Model, path, solver | `models.py`, `dna_model.py`, `dna_model_concat.py`, `promotor_model_trans.py` (transformer backbone), `discrete_flow.py`, `dna_flow.py`, `model/`, `configs/`, `configs.py` |
| Training | `train.py`, `train_concat.py` (broadcast/positional conditioning), `promoter_flow.py`, `promo.py` |
| Generation | `melanoma_gen.py`, `melanoma_gen_dynamic.py`, `flybrain_gen.py`, `flybrain_gen_dynamic.py` (guidance schedules), `promoter_gen.py`, `promogen.py`, `generate_concat.py`, `dna_gen.py` |
| Guidance | `guidance.py`, flags in `dgm_sample.py` (see below) |
| Evaluation | `melanoma_eval.py`, `mel_eval.py`, `flybrain_eval.py`, `fb_eval.py`, `dirichlet_*_eval.py`, `promo_evaluation.py`, `compute_sei_scores.py`, `compare_models.py`, `evaluation.py`, `metrics.py`, `motif_analysis.py`, `gc_kmer_analysis.py`, `kmer_analysis` |
| Figures | `line_charts.py`, `line_fly.py`, `line_plots_sched.py`, `fig_config.py`, `figures/` |
| Final numbers | `results/` |

### Guidance in probability space
`guidance.py` implements Eq. (9) of the manuscript exactly for the mixture path. The solver's rate is affine
in the posterior, so guidance is a linear mix of the two softmax outputs, `p_u + gamma (p_c - p_u)`, in
expectation and to first order in the step size. For gamma > 1 the result can leave the simplex and is
repaired with `--repair clamp|project`. `--guidance_space logit` reproduces the original logit-space guidance.

```bash
python dgm_sample.py --mode cfg --guidance_space prob --cfg_scales 1 2 3 5 7 --nfe 100 \
  --base_ckpt checkpoints/cond_uniform_melanoma_epoch_2000.pth --num_classes 47 \
  --out_dir output_samples/p_prob_nfe100
python dgm_eval.py ...   # scores everything listed in <out_dir>/manifest.csv
```
Each run prints the fraction of position-steps that left the simplex. Use a separate `--out_dir` per
setting and per NFE. Samples from other codebases (Dirichlet FM) enter the same protocol via `make_manifest.py`.

### Discrete guidance matching experiments
`dgm_train_guidance.py`, `dgm_sample.py --mode dgm`, `dgm_crossfit_classifier.py`, `dgm_diagnose.py`,
`dgm_ceiling.py`, `dgm_token_sensitivity.py`, `dgm_utils.py` test learned exact guidance (Wan et al.) as an
alternative to classifier-free guidance, and diagnose why it has little leverage on these datasets.

## LSTM paper
| Area | Files |
|---|---|
| Model and training | `lstm_model.py`, `lstm_model1.py`, `lstm_train1.py`, `lstm_promoter_model.py`, `lstm_promoter_train.py` |
| Generation | `lstm_generate.py`, `lstm_generate1.py`, `lstm_flybrain_gen.py`, `lstm_promoter_generate.py` |
| Evaluation and ablation | `lstm_promoter_eval.py`, `lstm_promoter_signal_ablation.py`; shared metrics as above |
| Transformer promoter baseline | `transformer_promoter_model.py`, `transformer_promoter_train.py`, `transformer_promoter_generate.py` |

## Evaluation-oracle study
`train_oracle.py` trains a validated (early-stopped) oracle; `ckpt_select.py` compares checkpoint-selection
protocols; `seq_metrics.py` computes oracle-free k-mer and GC metrics against both references;
`dgm_eval.py` computes FBD and class accuracy per run; `fig2_causal.py` plots the selection shift against the
oracle's memorisation gap; `run_ckpt_sweep.sh` is the SLURM job for the sweep.

## Other
`promoter_mcmc.py`, `train_sei_proxy_jax.py`, `promo_perplexity.py`: SEI-based promoter scoring and proxy utilities.
`gpu_job.sh`: example SLURM job.
