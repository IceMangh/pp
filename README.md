# pp — real vs. synthetic training-data mix experiment (SFT)

Measures how test/validation quality changes as the share of synthetic
training examples grows from 0% to 100%, using a fixed pretrained causal
language model fine-tuned with supervised fine-tuning (SFT) and a paired-seed
design. The earlier linear classifier (`run_experiment.py`) is kept
unchanged as the cheap pilot/baseline.

## Data format

`--data` points to a JSON file:

```json
{
  "real_train":      [{"text": "...", "label": 0}, ...],
  "synthetic_train": [{"text": "...", "label": 1}, ...],
  "validation":      [{"text": "...", "label": 0}, ...],
  "test":            [{"text": "...", "label": 1}, ...],
  "metadata":        {"...": "free-form, copied into summary.json"}
}
```

`label` must be `0` or `1`. All four arrays are required; `metadata` is
optional and is echoed into `summary.json`.

## SFT methodology (`run_sft.py`)

- **Model**: `roneneldan/TinyStories-1M`, a pretrained GPT-Neo causal LM
  (8 layers, 16 heads, hidden 64; 3,745,984 parameters — "1M" is the
  project name, not the parameter count), pinned to commit revision
  `77f1b168e219585646439073245fe87e56b3023e`. Every run loads identical
  pretrained weights fresh (verified by a sha256 fingerprint over all
  parameters) plus a fresh optimizer; a post-training fingerprint check
  confirms the weights actually changed.
- **Conditions**: synthetic share of the training set ∈ {0, 25, 50, 75, 100}%.
- **Training size**: `N = 160` by default (`--n`), exactly balanced —
  `N/2` examples per class. `N` must be a multiple of 8 so every percentage
  quota is an integer. At `p%` synthetic, each class contributes exactly
  `p·(N/2)/100` synthetic and `N/2 − p·(N/2)/100` real examples.
- **Paired seeds**: five fixed seeds `{101, 202, 303, 404, 505}` are reused
  for every percentage, so conditions are paired and differences vs. the
  0% baseline are computed per seed (`--seeds` can override).
- **Nested sampling**: identical to the linear baseline — one independent
  seeded permutation per (source, class) pool per seed; each condition takes
  a prefix, so samples nest across percentage levels and endpoints share
  prefixes. Sampling is without replacement; quotas are exact.
- **Fail-fast data validation**: the run aborts before training if a pool is
  smaller than its maximum required quota, if any pool contains normalized
  duplicates, or if training, validation and test splits share normalized
  texts. Per-sample audits are written to `leakage.json`.
- **Format**: instruction prompt `Classify the sentiment of this movie
  review as positive or negative.\nReview: {text}\nSentiment:` followed by
  a single-token answer — ` negative` (label 0) or ` positive` (label 1).
  Both answer strings must tokenize to exactly one GPT-2 BPE token
  (ids 4633 / 3967); the script verifies this, including at the prompt tail.
- **Loss**: full-vocab cross-entropy applied ONLY at the answer position —
  the LM head is applied to the last non-pad hidden states only, so no
  per-token `[B, L, V]` logits are materialized.
- **Training**: fixed 3 epochs, batch size 32, AdamW lr = 1e-4,
  weight_decay = 0, right padding to a fixed max length of 64 tokens,
  `torch.manual_seed(seed)` per run. No early stopping, no tuning on
  held-out data.
- **Metrics**: `val_loss` / `train_loss` = mean answer-token CE on the
  shared real validation / on each run's training sample;
  `test_accuracy` = share of correct predictions on the shared real test
  set, where the prediction is argmax over the probabilities of the two
  answer token ids. Per condition: mean and std across the 5 seeds, and
  paired differences vs. the 0% baseline (mean/std of per-seed diffs).
- **Outputs** (`--out`, default `./sft_results`):
  - `results.csv` — one row per (percentage, seed)
  - `summary.json` — config, pinned model revision + weight fingerprint,
    hyperparameters, versions, per-condition stats, paired diffs
  - `results.png` — static plot of metrics vs. synthetic share
  - `leakage.json` — duplicate/leakage audit

## Relation to Self-Instruct

This experiment borrows the *output-first* idea from Self-Instruct-style
synthetic data pipelines: synthetic examples are generated to match a fixed
target task (here a fixed binary classification with labels 0/1), not to
expand task diversity. The **teacher** that produces `synthetic_train` is a
different, typically much larger model and is not the model being evaluated;
the evaluated student is the small pretrained TinyStories-1M SFT'd above.
Teacher and student are deliberately distinct, so results measure the value
of synthetic supervision for a cheap student, not self-training.

## Data preparation

`prepare_data.py` builds the `--data` JSON contract from the official GLUE
SST-2 archive plus a frozen synthetic pool (no LLM inference here):

```bash
python3 prepare_data.py --synthetic data/synthetic_train.json \
    --sst2-dir /path/to/SST-2 --output data.json
```

- Real data: `train.tsv` -> stratified holdout (`--holdout-size`, default
  2000, seed 42) becomes `validation`, the remainder is `real_train`;
  `dev.tsv` (official labeled dev) becomes `test`.
- `--sst2-dir` must contain `train.tsv`/`dev.tsv`; the official zip is
  downloaded automatically only if a file is missing.
- `--synthetic` accepts `{"synthetic_train": [...], "metadata": {...}}` or a
  bare list of `{"text", "label"}` objects; labels must be 0/1.
- Few-shot seed texts are read from the synthetic file's metadata
  (`fewshot_examples`/`seed_examples`/... or
  `few_shot_provenance.examples[*].sentence`) and removed from all real
  pools so demonstrations cannot leak into evaluation.
- Output keys: `real_train`, `synthetic_train`, `validation`, `test`,
  `metadata` (full provenance and filter statistics).

## Usage

Everything below runs from the repository root. Torch is installed from the
official PyTorch CPU wheel index; `transformers` then downloads the pinned
`roneneldan/TinyStories-1M` checkpoint from the Hugging Face hub on first
use (`--revision` is fixed in `run_sft.py`, so the download is
reproducible).

```bash
# 1. environment
python3.13 -m venv .venv
.venv/bin/python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/python -m pip install -r requirements-sft.txt

# 2. data: official SST-2 zip is downloaded into .cache/SST-2 if absent
#    (only train.tsv/dev.tsv are extracted)
.venv/bin/python prepare_data.py --synthetic data/synthetic_train.json \
    --sst2-dir .cache/SST-2 --output data.json

# 3. full SFT run: 25 runs (5 shares x 5 paired seeds), CPU
.venv/bin/python run_sft.py --device cpu --data data.json --out sft_results

# smaller/faster subset
.venv/bin/python run_sft.py --device cpu --data data.json \
    --synthetic-percentages 0,100 --seeds 101 --out sft_smoke
```

Offline option: pass `--model /path/to/checkpoint` together with the same
`--revision` to load a local snapshot instead of the hub id
(`roneneldan/TinyStories-1M` @ `77f1b168e219585646439073245fe87e56b3023e`).

Linear pilot baseline (unchanged, sklearn only):

```bash
python3 -m venv .venv-linear && .venv-linear/bin/pip install -r requirements.txt
.venv-linear/bin/python run_experiment.py --data data.json --out results_linear
```

Verified environment for the SFT run: Python 3.13.5, torch 2.15.0 (CPU
wheel), transformers 5.27.0, numpy 2.4.4, scikit-learn 1.8.0,
matplotlib 3.10.8, huggingface_hub 2.7.0, tokenizers 0.23.3
(see `requirements-sft.txt` for minimum versions; no extra package manager
is required).

## Results (executed run, N=160, 5 shares x 5 paired seeds)

Real run on CPU, all 25 configurations completed; weights fingerprint
`707899fd…e505ac` identical at every run start, parameters changed every run,
zero train/val/test text overlap (`leakage.json`).

| synthetic share | val_loss | test_accuracy | train_loss |
|-----------------|----------|---------------|------------|
| 0%   | 0.8117 ± 0.025 | 0.5234 ± 0.023 | 0.7990 ± 0.019 |
| 25%  | 0.8142 ± 0.027 | 0.5172 ± 0.011 | 0.7987 ± 0.025 |
| 50%  | 0.8227 ± 0.015 | 0.5138 ± 0.009 | 0.8048 ± 0.012 |
| 75%  | 0.8234 ± 0.022 | 0.5163 ± 0.010 | 0.8061 ± 0.019 |
| 100% | 0.8433 ± 0.041 | 0.5096 ± 0.006 | 0.8237 ± 0.035 |

Interpretation is limited: the 4M-parameter TinyStories student stays near
chance on SST-2 (majority-class baseline is 444/872 = 50.9%; the SFT 0%
baseline reaches 52.3%), accuracy is non-monotonic in the synthetic share,
and 5 seeds do not support wide conclusions. The clearest signal is a mild
rise in validation answer-token CE and train loss as the synthetic share
grows to 100%. The earlier linear pilot (`run_experiment.py`, Hashing-
Vectorizer + SGDClassifier) is retained for comparison; its numbers are a
pilot result on a different model class, not part of this SFT measurement.

## Smoke test

`python3 -m unittest discover -s tests -v` — 23 tests covering data
validation, argument parsing, prompt/token contract and the linear
pipeline; all pass. An end-to-end SFT smoke (`--n 8 --synthetic-percentages
0,100 --seeds 101`) was executed against the pinned checkpoint and produced
all four output artifacts; smoke numbers carry no scientific meaning.
