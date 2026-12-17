# DiCo-NLI: Directionally Consistent NLI with DeBERTa-v3 Ensembles

**SemEval-2027 Task 2 (DiCo-NLI), Track 1 (English)**
Team: **NLP - 02-24-03403 (mostafa_xmp)**, Faculty of Computers and Data Science, Alexandria University

**Authors:** Mostafa Mohamed Abdl El Hameed, Sohayl Islam, Adham Yousry

This repository holds the code, configurations, logs and dev-phase submissions behind our system description paper. The task asks for four-way phrase-pair inference (EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER) whose answers stay compatible when the two phrases are swapped.

---

## 1. Approach in one paragraph

We fine-tune two NLI-pretrained **DeBERTa-v3-large cross-encoders** on the Track 1 training data. Training uses **reversal augmentation** (every pair is also seen swapped, with the label permuted), a **symmetric-KL consistency loss**, **EMA** weight averaging and **FGM** adversarial embedding perturbation. Eight runs (2 backbones x 4 seeds) are averaged. At inference we use **symmetric ("sym") inference**: the prediction for (a, b) is averaged with the label-swapped prediction for (b, a). **Our official submission uses sym inference.**

## 2. Development-set results

Means over four seeds unless noted; W-F1 = Weighted F1, Soft = SoftCons, Hard = HardCons.

| System | Plain W-F1 | Plain Soft | Plain Hard | **Sym W-F1** | **Sym Soft** | **Sym Hard** |
|---|---|---|---|---|---|---|
| First recipe (6 epochs) | 0.8270 | 0.8682 | 0.8186 | 0.8296 | 0.9161 | 0.8538 |
| 4 epochs | 0.8311 | 0.8854 | 0.8330 | 0.8358 | 0.9305 | 0.8709 |
| 4 epochs + FGM (primary backbone) | 0.8489 | 0.9079 | 0.8655 | 0.8421 | 0.9404 | 0.8863 |
| Second backbone, same recipe | 0.8253 | 0.8682 | 0.8276 | 0.8294 | 0.9395 | 0.8755 |
| **Final: 8-run ensemble** | **0.8606** | **0.9061** | **0.8809** | **0.8652** | **0.9458** | **0.9097** |

Test-phase results: **TBD**. Dev scores are optimistic because the dev set was used for every selection step (see the paper's Limitations).

## 3. Repository layout

| Path | What it is |
|---|---|
| `dico_nli_deberta_kaggle_v4.ipynb` | Main entry point. Runs the whole pipeline on Kaggle (2x T4): setup, staged search, ensembling, error analysis, submission writing. |
| `dico_train.py` | Training worker. One process per GPU; fine-tunes one configuration for the given seeds and saves probabilities. |
| `dico_eval.py` | Data loading, validation, and the official-style metrics (Weighted F1, SoftCons, HardCons). |
| `e4+fgm/`, `xnli_deb3/` | Final-recipe run folders for the primary and second backbone: `cfg.json`, GPU logs, and `seed45.npz` / `seed45_history.json` as a sample seed (dev probabilities, plain and sym, plus per-epoch scores). |
| `submission_dev.csv`, `submission_dev.zip`, `submission_dev/track1_predictions.csv` | Dev-phase submission from the **sym** ensemble (official mode), in the organizers' format. |
| `submission_dev_plain.csv`, `.zip` | Same ensemble with plain inference, for comparison. |
| `negative_other_review.csv` | Export of the 68 development errors that involve NEGATIVE_OTHER, with confidences and a label-noise flag, for manual review. Analysis only; it never feeds back into predictions. |
| `system_metadata.json` | Task-required system description (open-weight, encoder-only, fine-tuned, ensembled, no prompting or retrieval). |
| `environment.json`, `requirements_recorded.txt` | Recorded environment, package versions, model revisions and code hashes. |

`submission_dev original.zip` is an additional archived copy of a dev submission kept from earlier work.

## 4. How the code works

**Labels and reversal (`dico_eval.py`).** `REV_IDX = [0, 2, 1, 3]` is the label permutation under swapping: EQUIVALENCE and NEGATIVE_OTHER stay, FORWARD and BACKWARD exchange. Everything else builds on it.

**Batching (`dico_train.py`).** The collate function builds `[text1+text2 ; text2+text1]` for each batch, so forward and swapped pairs share one forward pass.

**Loss.** `0.5 * [CE(f(x), y) + CE(f(x_rev), Rev(y))] + 0.5 * SymKL(f(x), Rev(f(x_rev)))`, with label smoothing 0.05.

**Optimisation.** AdamW, lr 1e-5 (3x for the new 4-way head), layer-wise decay 0.95, weight decay 0.01 (not on bias/LayerNorm), 10% warm-up then cosine to zero, fp16 with gradient scaling, gradient clipping at 1.0, EMA 0.99 used for evaluation. The final epoch is always used; there is no checkpoint selection.

**FGM.** After the first backward pass the word-embedding matrix is moved by L2 norm 1.0 along its gradient, a second loss is computed with gradients accumulated, and the embeddings are restored. SAM and R-Drop are also implemented and were compared.

**Inference.** `predict_probs` returns plain probabilities and the sym average. Ensembling averages class probabilities across runs.

**Staged search (notebook).** Stage 1 compares schedule length and head initialisation; Stage 2 adds one regulariser; Stage 3 adds the second backbone. Configurations are compared by the mean over four seeds on `0.5 * (Weighted F1 + HardCons)` under sym inference, and a change is adopted only if it wins by at least 0.003.

**Settings that were fixed, not tuned:** learning rate, layer-wise decay, consistency weight, FGM epsilon, label smoothing, EMA decay and sequence length (96 tokens, far more than the short phrases need).

## 5. Backbones

| Role | Checkpoint | NLI pretraining data |
|---|---|---|
| Primary | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | MNLI, FEVER-NLI, ANLI, LingNLI, WANLI |
| Second | `cross-encoder/nli-deberta-v3-large` | SNLI, MultiNLI |

Both are open-weight and encoder-only. Model revisions are recorded in `environment.json` but **not pinned**: training loads each checkpoint's current `main` revision.

## 6. Reproducing the results

**Recommended (Kaggle, 2x T4):**

1. Upload the task's Track 1 train, dev and dev-reference CSVs as a Kaggle dataset.
2. Open `dico_nli_deberta_kaggle_v4.ipynb`, point the path variables in the configuration cell to your dataset, and run top to bottom. The notebook writes `dico_eval.py` and `dico_train.py` itself.
3. Finished seeds are skipped on re-run, so an interrupted session can be resumed.

**Command line (one configuration):**

```bash
pip install -r requirements_recorded.txt
python dico_train.py --cfg e4+fgm/cfg\ \(1\).json --seeds 42 43 44 45
```

The provided `cfg.json` files contain **Kaggle paths** (`/kaggle/input/...`, `/kaggle/working/...`). Edit `train_csv`, `dev_csv`, `ref_csv` and `out_dir` for your machine. Each seed produces `seed<S>.npz` (`raw` and `sym` dev probabilities, plus `test_raw` / `test_sym` if `test_csv` is set) and `seed<S>_history.json`.

**Test predictions:** set `"fit_on": "train+dev"` and `"test_csv"` in the config to refit on Train+Dev with the same number of epochs. Dev scores are then in-sample and not printed.

**Environment:** Python 3.13, torch 2.11.0+cu130, transformers 5.20.2, tokenizers 0.23.3, numpy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, sentencepiece 0.2.2, protobuf 7.36.2, 2 x Tesla T4. One four-epoch seed takes about 8 minutes. Runs use fixed seeds but are not guaranteed to be bit-for-bit deterministic across hardware.

**Submission format:** a zip containing `submission_dev/track1_predictions.csv` (or the track's expected folder name) with columns `instance_id,label`.

## 7. Known limitations

- Small dev set (660 rows, 383 source pairs) used for every selection step; seed standard deviations are 0.002 to 0.012, so differences under about 0.01 are noise.
- Sym inference mirrors the two directions by construction, so its SoftCons gain is largely mechanical. Both modes are reported.
- 68 of 88 dev errors involve NEGATIVE_OTHER; the error review is not yet manually annotated.
- Both backbones use external public NLI data; there is no baseline without it.
- English only, and no LLM baseline.

## 8. Team contributions

| Work area | Contributor |
|---|---|
| Task study, data inspection, pair-structure checks (pair_id overlap, reversible vs NEGATIVE_OTHER pairs) | Mostafa Mohamed |
| Training worker (`dico_train.py`): batching, reversal loss, optimisation | Mostafa Mohamed |
| Regularisers (FGM / SAM / R-Drop) and EMA | Mostafa Mohamed |
| Running experiments on Kaggle (seeds, stages, logs) | Mostafa Mohamed |
| Evaluation and metrics (`dico_eval.py`: Weighted F1, SoftCons, HardCons) | Sohayl Islam |
| Error analysis (`negative_other_review.csv`, Section 6 of the paper) | Sohayl Islam |
| Backbone selection and checkpoint research | Adham Yousry |
| Ensembling and symmetric inference | Adham Yousry |

**AI assistance.** Claude (Anthropic) was used to help write and debug code, plan experiments, and draft and edit the paper and this README. The authors ran all experiments, checked the reported numbers against the run logs, and are responsible for the code, results and text.

## 9. Citation

```bibtex
@inproceedings{dico2027mostafa_xmp,
  title     = {NLP - 02-24-03403 (mostafa_xmp) at SemEval-2027 Task 2: Reversal-Augmented DeBERTa-v3 Ensembles with Symmetric Inference for Directionally Consistent NLI},
  author    = {Abdl El Hameed, Mostafa Mohamed and Islam, Sohayl and Yousry, Adham},
  booktitle = {Proceedings of the 21st International Workshop on Semantic Evaluation (SemEval-2027)},
  year      = {2027},
  note      = {TBD: final venue details}
}
```

## 10. Acknowledgements

We thank the task organizers for the data, scorer and starter kit, and the authors of the two NLI checkpoints we build on (Laurer et al., 2024; the Sentence-Transformers cross-encoder project).
