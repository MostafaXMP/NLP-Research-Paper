# DiCo-NLI DeBERTa-v3-large Notebook (v4)

`dico_nli_deberta_kaggle_v4.ipynb` is a Kaggle notebook for **SemEval-2027 Task 2, Track 1 (DiCo-NLI)**. It fine-tunes DeBERTa-v3-large cross-encoders to classify ordered phrase pairs into four labels:

`EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`, `NEGATIVE_OTHER`

## Requirements
- Kaggle notebook with **GPU T4 x2** and **Internet = On** (models are downloaded from Hugging Face).
- A Kaggle dataset containing:
  - `dico_nli_train_track1_participant_labeled.csv`
  - `dico_nli_dev_track1_participant_labeled.csv`
  - `dico_nli_dev_track1_reference.csv`
  - (later) the Track 1 test file
- Packages: `sentencepiece`, `protobuf` (installed in cell 1); torch, transformers, pandas, scikit-learn come with Kaggle.
- Recorded environment of the reported run: Python 3.13.16, torch 2.11.0, transformers 5.20.2, 2x Tesla T4.

## What the notebook does
1. **Setup**: locates the data files and writes two helper modules to `/kaggle/working`:
   - `dico_eval.py`: data loading and official-style scoring (weighted F1, SoftCons, HardCons).
   - `dico_train.py`: the training worker (one process per GPU, seeds split across GPUs).
2. **Environment record**: writes `environment.json`, `requirements_recorded.txt`, `system_metadata.json`.
3. **Stage 1**: schedule length (`base` 6 ep, `e4`, `e3`) and NLI-aware head init (`e4_nlihead`).
4. **Stage 2**: one regulariser on the Stage-1 winner: R-Drop, SAM or FGM.
5. **Stage 3**: second backbone (`cross-encoder/nli-deberta-v3-large`) for an ensemble.
6. **Evaluation**: dev metrics, confusion matrix, error analysis, dev submission zips.
7. **NEGATIVE_OTHER review**: `negative_other_review.csv` for manual annotation, plus a summary cell.
8. **Stage B**: refit chosen members on Train+Dev and predict the test file (only runs when a test file is attached).

## Key configuration (cell "Configuration")
| Setting | Meaning |
|---|---|
| `PRIMARY_MODEL` | Default `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` |
| `SEEDS` | `[42, 43, 44, 45]`, split across the GPUs |
| `INFERENCE` | `"plain"` (single input) or `"sym"` (input-swap test-time augmentation) |
| `MIN_GAIN` | A change must beat the previous best by 0.003 (mean over seeds) to be adopted |
| `select_score` | `0.5 * (weighted F1 + HardCons)` |

**Check the rules before submitting with `sym`.** The notebook always reports and writes both modes. State in your paper which one you submitted. Re-read the task rules when the evaluation phase opens.

## Running
Run cells top to bottom. Finished seeds are cached under `/kaggle/working/runs/<experiment>/seed<N>.npz` and skipped on re-run; if an experiment's config changes, the old results are moved to `runs/_stale/`.

## Outputs
- `submission_dev.zip` (chosen inference mode) and `submission_dev_<other>.zip`
- `negative_other_review.csv`
- `environment.json`, `requirements_recorded.txt`, `system_metadata.json`
- After a test file is attached: `submission_test.zip` and `submission_test_<other>.zip`

## Caveats
- Dev is small (660 rows, 383 pairs); seed-to-seed std is about 0.008 wF1, so differences under about 0.01 are noise.
- Model and config selection used Dev, so reported Dev numbers are optimistic.
- Model revisions are recorded but not pinned.
- Do not train on PhrasIS; document all external models and datasets in the system paper.
