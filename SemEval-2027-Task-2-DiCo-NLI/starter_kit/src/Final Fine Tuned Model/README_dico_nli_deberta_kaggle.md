# DiCo-NLI · DeBERTa-v3-large (Kaggle notebook v4)

A single Kaggle notebook that fine-tunes, compares and ensembles DeBERTa-v3-large cross-encoders for **SemEval-2027 Task 2, Track 1 (DiCo-NLI)**: classifying an ordered phrase pair `(text1, text2)` as

| Label | Meaning |
|---|---|
| `EQUIVALENCE` | the two phrases mean the same |
| `FORWARD_ENTAILMENT` | `text1` entails `text2` |
| `BACKWARD_ENTAILMENT` | `text2` entails `text1` |
| `NEGATIVE_OTHER` | none of the above |

File: `dico_nli_deberta_kaggle_v4.ipynb`

---

## Results snapshot (Dev, 4 seeds per member)

| System | Inference | wF1 | SoftCons | HardCons |
|---|---|---|---|---|
| v1 recipe (6 epochs), seed mean | plain | 0.8270 | 0.8682 | 0.8186 |
| v1 recipe (6 epochs), seed mean | sym | 0.8296 | 0.9161 | 0.8538 |
| e4 + FGM (best single config), seed mean | plain | 0.8489 | 0.9079 | 0.8655 |
| e4 + FGM (best single config), seed mean | sym | 0.8421 | 0.9404 | 0.8863 |
| **Final ensemble** (e4+FGM + cross-encoder/nli-deberta-v3-large) | plain | 0.8606 | 0.9061 | 0.8809 |
| **Final ensemble** | sym | **0.8652** | **0.9458** | **0.9097** |

Treat these as optimistic: the recipe and ensemble were chosen on the same Dev set (660 rows, seed std about 0.008 wF1, so gaps under about 0.01 are noise). See the project report for the full analysis.

---

## Quick start

1. Create a Kaggle notebook and import `dico_nli_deberta_kaggle_v4.ipynb`.
2. **Settings -> Accelerator -> GPU T4 x2**, **Internet -> On** (checkpoints are downloaded from Hugging Face).
3. Attach a dataset containing the official CSVs:
   - `dico_nli_train_track1_participant_labeled.csv`
   - `dico_nli_dev_track1_participant_labeled.csv`
   - `dico_nli_dev_track1_reference.csv`
4. Run all cells top to bottom. The notebook looks for the files in `/kaggle/input/datasets/lordmostafa199/dico-nli` first, then searches all of `/kaggle/input`. If your dataset lives elsewhere, edit `DATA_DIR` in the setup cell.

Rough cost with 4 seeds on 2xT4: Stage 1 about 50 min, Stage 2 about 65 min, Stage 3 about 15-20 min, Stage B about 30-60 min. For a faster, noisier pass use `SEEDS = [42, 43]`.

---

## How the notebook is organised

| # | Section | What happens |
|---|---|---|
| 1 | Setup | Installs `sentencepiece`, `protobuf`; locates data; writes `dico_eval.py` (loading + scoring) and `dico_train.py` (training worker) to `/kaggle/working` |
| 2 | Look at the data | Row counts, label distribution, train/dev `pair_id` overlap check |
| 3 | Configuration | `BASE_CFG`, seeds, inference mode, selection rule, stage definitions |
| - | Environment record | Writes `environment.json`, `requirements_recorded.txt`, `system_metadata.json` |
| 4 | Training machinery | One worker process per GPU, seed caching, evaluation helpers |
| 5 | **Stage 1** | Schedule length (`base` 6 ep, `e4`, `e3`) and NLI-aware head init |
| 6 | **Stage 2** | One regulariser on the Stage-1 winner: R-Drop, SAM or FGM |
| 7 | **Stage 3** | Second backbone as an ensemble member |
| 8 | Dev results | Ensemble metrics, per-class report, confusion matrix, reversible-pair analysis, dev submission zips |
| 8b | NEGATIVE_OTHER review | Exports every NEGATIVE_OTHER-related error for manual annotation, plus a summary cell |
| 9 | **Stage B** | Refit chosen members on Train+Dev and write test predictions (only when a test file is attached) |

### Selection logic
Configurations are ranked by the **mean over seeds** of `select_score = 0.5 * (weighted F1 + HardCons)`. A change is adopted only if it beats the previous best by at least `MIN_GAIN = 0.003`; otherwise the simpler recipe is kept. Ensemble members are chosen the same way.

---

## Training recipe

- **Model:** cross-encoder over `(text1, text2)` with a fresh 4-way head.
- **Optimisation:** AdamW (bias-corrected), cosine schedule with 10% warmup, base LR 1e-5, layer-wise LR decay 0.95, head LR x3, weight decay 0.01, gradient clip 1.0, batch 16, max length 96, fp16.
- **Regularisation:** label smoothing 0.05, EMA of weights (0.99).
- **Symmetry:** reversal augmentation plus a symmetric-KL loss tying `f(x)` to the label-swapped `f(x_rev)`, weight 0.5.
- **Optional extras (per-experiment switches):** `rdrop` (R-Drop), `sam_rho` (SAM), `fgm_eps` (FGM adversarial embeddings), `head_init="nli"` (build the 4-way head from the pretrained entail/neutral/contradiction rows), `cons_warmup` (ramp the consistency weight). `sam_rho` and `fgm_eps` cannot be combined.
- **Epochs:** the last epoch is always the one used; per-epoch Dev scores are monitoring only.

## Inference modes

| Mode | Prediction | Notes |
|---|---|---|
| `plain` | `p(x)` | Single-input prediction |
| `sym` | mean of `p(x)` and label-swapped `p(x_rev)` | Input-swap test-time augmentation; raises consistency (SoftCons/HardCons) much more than wF1 |

`INFERENCE` (default `"sym"` in the shipped notebook) picks the mode used for selection and the main submission. **Both modes are always evaluated and written**, so you can choose after checking the task rules. The task page had no rule on input-swap inference when last checked (12 Dec 2026) but says final rules may add restrictions; re-read it when the evaluation phase opens (10 Jan 2027) and state in your paper which mode you submitted.

---

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `PRIMARY_MODEL` | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Main backbone; use `microsoft/deberta-v3-large` for no external NLI data |
| `BASE_CFG` | the v1 recipe | Every experiment overrides this, so comparisons are paired |
| `SEEDS` | `[42, 43, 44, 45]` | Split across the available GPUs |
| `INFERENCE` | `"sym"` | `"plain"` or `"sym"` |
| `MIN_GAIN` | `0.003` | Minimum selection-score gain to adopt a change |
| `STAGE1` / `STAGE2_MODS` | see notebook | Experiments to run in each stage |
| `EXTRA_BACKBONES` | `xnli_deb3` | Stage-3 ensemble members (a plain-DeBERTa entry is included, commented out) |
| `RUN_STAGE2`, `RUN_STAGE3` | `True` | Skip stages to save time |

---

## Outputs (`/kaggle/working`)

| File | Content |
|---|---|
| `submission_dev.zip` | Dev predictions in the chosen inference mode (`predictions.csv` inside) |
| `submission_dev_<other>.zip` | Same, other inference mode |
| `negative_other_review.csv` | Every Dev error involving NEGATIVE_OTHER, with probabilities, overlap features, reversed-pair info and blank annotation columns |
| `environment.json`, `requirements_recorded.txt` | Package versions, GPUs, code hashes, model revisions |
| `system_metadata.json` | Track, models, external data, fine-tuning/ensembling flags for the system paper |
| `runs/<experiment>/` | Per-seed `seed<N>.npz` probabilities, `seed<N>_history.json`, `cfg.json`, `gpu<N>.log` |
| `submission_test.zip`, `submission_test_<other>.zip` | Test predictions (Stage B only) |

---

## Test phase (Stage B)

1. Attach the test-file dataset. The notebook auto-detects `*test*track1*.csv`; if yours is named differently, set `TEST_CSV` by hand in the setup cell.
2. Re-run the notebook (finished seeds are cached, so earlier stages return quickly). Stage B refits every ensemble member on **Train+Dev**, with the same epochs and settings, for each seed.
3. Dev scores for these models are in-sample and are not shown; use the Stage-A Dev numbers as the quality estimate.

Stage B is deliberately strict: if any seed of any member is missing, unreadable, mis-shaped or contains NaN/inf, it raises an error and **writes no submission**. After writing, it re-reads the file and checks columns, ids and labels, then prints label-free sanity checks (label distribution vs. train, plain/sym agreement, agreement between runs, reversal agreement of swapped test pairs).

## NEGATIVE_OTHER error review

68 of the 88 final Dev errors involve NEGATIVE_OTHER. Open `negative_other_review.csv`, fill in `error_type`, `label_ok` (Y/N) and `notes` (start with rows where `label_noise_candidate` is true), save the file as `negative_other_review_annotated.csv` next to it, and run the summary cell. This is analysis only; it never changes a prediction.

---

## Reproducibility and caching

- Finished seeds are kept in `runs/` and skipped on re-run.
- If an experiment's config changes (apart from `log_dev`), old results move to `runs/_stale/` instead of being silently reused.
- An experiment is never scored unless **all** seeds finished.
- Model checkpoints are recorded in `environment.json` but **not pinned**: training loads each checkpoint's current `main` revision.
- Recorded environment of the reported run: Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, tokenizers 0.23.3, 2x Tesla T4.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `FileNotFoundError ... check the dataset is attached` | Attach the dataset or edit `DATA_DIR` |
| Model download fails / `could not read model revisions` | Turn Internet on |
| `No GPU found` assertion | Set the accelerator to GPU T4 x2 |
| A GPU process fails or runs out of memory | The log tail is printed; fix the cause and re-run the cell. Finished seeds are kept, and the stage will not score with fewer seeds. `expandable_segments` is already set to reduce fragmentation |
| `Stage B stopped; no submission was written` | The error lists each problem seed; re-run the cell after fixing it |
| `TEST_CSV: not found` | Normal before the test phase; otherwise set it by hand |

## Rules and compliance checklist

- External models and data must be documented in the system paper; `system_metadata.json` lists them (MNLI, FEVER-NLI, ANLI, LingNLI, WANLI for the primary checkpoint; SNLI and MultiNLI for the second).
- Training on PhrasIS is forbidden and any exposure must be reported; this notebook does not use it.
- No test labels are used; the Dev reference file (reverse-pair ids) is used only after prediction for scoring and analysis.
- Decide between `plain` and `sym` against the final rules before submitting.

## Known limitations

- Dev is small (660 rows, 383 pairs), so selection is noisy and optimistic.
- The ensemble gain was measured once, on Dev.
- NEGATIVE_OTHER remains the weak class (F1 about 0.67 for the final ensemble).
- Code paths (SAM, FGM, R-Drop, head init, EMA, Train+Dev fit, test export) were unit-tested on CPU with tiny models; the GPU numbers come from the user's run.

## Related files

- `tfidf_logreg.py`: the starter-kit TF-IDF + logistic-regression baseline whose metric code this notebook ports. It was not run in this notebook.
