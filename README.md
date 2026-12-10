# pp — real vs. synthetic training-data mix experiment

Measures how test/validation quality changes as the share of synthetic
training examples grows from 0% to 100%, using a fixed, cheap linear
baseline model and a paired-seed design.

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

## Methodology

- **Conditions**: synthetic share of the training set ∈ {0, 25, 50, 75, 100}%.
- **Training size**: `N = 160` by default (`--n`), exactly balanced —
  `N/2` examples per class. `N` must be a multiple of 8 so every percentage
  quota is an integer (the script verifies `(p · N/2) % 100 == 0` and fails
  otherwise). At `p%` synthetic, each class contributes exactly
  `p·(N/2)/100` synthetic and `N/2 − p·(N/2)/100` real examples.
- **Paired seeds**: five fixed seeds `{101, 202, 303, 404, 505}` are reused
  for every percentage, so conditions are paired and differences vs. the
  0% baseline are computed per seed.
- **Nested sampling**: for each seed, one independent seeded permutation is
  precomputed per (source, class) pool — real/synthetic × label 0/1 — even
  when a quota is zero. Each condition takes a prefix of those permutations,
  so samples nest across percentage levels: the 25% synthetic set is a
  subset of the 50% set, and the 0%/100% endpoints share the same prefixes.
  Sampling is without replacement; quotas are exact.
- **Fail-fast data validation**: the run aborts before training if a pool is
  smaller than its maximum required quota, if any pool contains normalized
  duplicates (lowercased, whitespace-collapsed), or if training,
  validation and test splits share normalized texts. Per-sample audits are
  still written to `leakage.json`.
- **Model** (fixed, never tuned on held-out data):
  `HashingVectorizer(analyzer="word", ngram_range=(1,2), n_features=2**18,
  lowercase=True)` + `SGDClassifier(loss="log_loss", penalty="l2",
  alpha=1e-5, learning_rate="optimal", max_iter=20, tol=None)`.
  `tol=None` disables early stopping, so every run performs exactly 20
  epochs over the training sample. `random_state` equals the run seed.
- **Metrics**: validation log loss, test accuracy (plus test log loss and
  macro-F1), train log loss for the train–validation gap. Per condition:
  mean and std across the 5 seeds, and paired differences vs. the 0%
  baseline (mean/std of per-seed diffs).
- **Outputs** (`--out`, default `./results`):
  - `results.csv` — one row per (percentage, seed)
  - `summary.json` — config, data sizes, per-condition stats, paired diffs
  - `results.png` — static plot of metrics vs. synthetic share
  - `leakage.json` — duplicate/leakage audit

## Relation to Self-Instruct

This experiment borrows the *output-first* idea from Self-Instruct-style
synthetic data pipelines: synthetic examples are generated to match a fixed
target task (here a fixed binary classification with labels 0/1), not to
expand task diversity. The **teacher** that produces `synthetic_train` is a
different, typically much larger model and is not the model being evaluated;
the evaluated model is always the small fixed SGDClassifier above. Teacher
and student are deliberately distinct, so results measure the value of
synthetic supervision for a cheap student, not self-training.

## Data preparation

`prepare_data.py` builds the `--data` JSON contract from the official GLUE
SST-2 archive plus a frozen synthetic pool (no LLM inference here):

```bash
python3 prepare_data.py --synthetic data/synthetic_train.json \
    --output data.json
```

- Real data: `train.tsv` -> stratified holdout (`--holdout-size`, default
  2000, seed 42) becomes `validation`, the remainder is `real_train`;
  `dev.tsv` (official labeled dev) becomes `test`.
- `--synthetic` accepts `{"synthetic_train": [...], "metadata": {...}}` or a
  bare list of `{"text", "label"}` objects; labels must be 0/1.
- Few-shot seed texts are read from the synthetic file's metadata
  (`fewshot_examples`/`seed_examples`/... or
  `few_shot_provenance.examples[*].sentence`) and removed from all real
  pools so demonstrations cannot leak into evaluation.
- Output keys: `real_train`, `synthetic_train`, `validation`, `test`,
  `metadata` (full provenance and filter statistics).

## Usage

```bash
pip install -r requirements.txt

# prepare data (SST-2 zip is downloaded automatically if absent;
# only train.tsv/dev.tsv are extracted into --sst2-dir)
python3 prepare_data.py --synthetic data/synthetic_train.json \
    --output data.json

# full run: N=160 is the default -> 25 runs (5 shares x 5 paired seeds)
python3 run_experiment.py --data data.json --out results

# smaller training size
python3 run_experiment.py --data data.json --n 80 \
    --synthetic-percentages 0,50,100 --out results_n80
```

Verified environment: Python 3.13.5, numpy 2.4.4,
scikit-learn 1.8.0, matplotlib 3.10.8 (see `requirements.txt` for
minimum versions; no extra package manager is required).

## Smoke test

The script was verified on small temporary fixtures (not scientific data):
the full pipeline — sampling, training, metrics, CSV/JSON/PNG outputs and
the leakage audit — ran end-to-end and produced consistent quotas and
paired diffs. Smoke numbers carry no scientific meaning.
