#!/usr/bin/env python3
"""Paired experiment: real vs. mixed real+synthetic training data.

Trains a fixed HashingVectorizer + SGDClassifier pipeline on stratified
subsamples of the training pool where the share of synthetic examples is
varied (default 0/25/50/75/100%). Five fixed paired seeds are used for every
condition, so differences between conditions are paired. Validation and test
sets are the same real data for all conditions.

Input JSON (--data) must contain:
    real_train, synthetic_train, validation, test
each an array of {"text": str, "label": 0|1}, plus optional "metadata".

Outputs (in --out dir):
    results.csv      one row per (synthetic_pct, seed)
    summary.json     per-condition mean/std and paired diffs vs 0% baseline
    results.png      static plot of metrics vs synthetic share
    leakage.json     repeat/leakage audit of sampled training sets
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss

# Five fixed seeds shared by every synthetic-percentage condition (paired).
SEEDS = [101, 202, 303, 404, 505]

N_DEFAULT = 160
PCTS_DEFAULT = [0, 25, 50, 75, 100]
SOURCES = ("real", "synth")
CLASSES = (0, 1)

# Fixed model hyperparameters -- never tuned on held-out data.
N_FEATURES = 2**18
NGRAM_RANGE = (1, 2)
MAX_ITER = 20          # epochs over the training sample
ALPHA = 1e-5
PENALTY = "l2"
LEARNING_RATE = "optimal"


def normalize(text):
    return " ".join(str(text).lower().split())


def parse_label(raw, where):
    """Strict label parsing: only integer 0/1 (or "0"/"1" strings).

    Rejects non-integral floats (0.5 must not silently become 0),
    booleans, and non-numeric strings with a clear error.
    """
    if isinstance(raw, bool):
        raise SystemExit(f"{where}.label must be 0 or 1, got {raw!r}")
    if isinstance(raw, int):
        label = raw
    elif isinstance(raw, float):
        if not raw.is_integer():
            raise SystemExit(f"{where}.label must be an integer 0 or 1, got {raw!r}")
        label = int(raw)
    elif isinstance(raw, str):
        s = raw.strip()
        if s not in ("0", "1"):
            raise SystemExit(f"{where}.label must be 0 or 1, got {raw!r}")
        label = int(s)
    else:
        raise SystemExit(f"{where}.label must be 0 or 1, got {raw!r}")
    if label not in (0, 1):
        raise SystemExit(f"{where}.label must be 0 or 1, got {raw!r}")
    return label


def load_examples(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for key in ("real_train", "synthetic_train", "validation", "test"):
        if key not in data:
            raise SystemExit(f"missing key '{key}' in {path}")
        rows = data[key]
        texts, labels = [], []
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or "text" not in row or "label" not in row:
                raise SystemExit(f"{key}[{i}] must be an object with 'text' and 'label'")
            if not isinstance(row["text"], str) or not row["text"].strip():
                raise SystemExit(f"{key}[{i}].text must be a non-empty string")
            texts.append(row["text"])
            labels.append(parse_label(row["label"], f"{key}[{i}]"))
        out[key] = {"text": texts, "label": np.asarray(labels, dtype=int)}
    out["metadata"] = data.get("metadata", {})
    return out


def split_by_class(examples):
    """{class -> list of texts} for one split."""
    return {
        c: [t for t, y in zip(examples["text"], examples["label"]) if y == c]
        for c in CLASSES
    }


def validate_pool(name, examples):
    """Fail fast on empty texts, normalized duplicates or conflicting labels.

    Checks the whole pool across classes: the same normalized text must
    not appear twice, and never with different labels.
    """
    seen = {}
    for t, y in zip(examples["text"], examples["label"]):
        n = normalize(t)
        if not n:
            raise SystemExit(f"pool '{name}': empty normalized text {t!r}")
        if n in seen:
            if seen[n] != int(y):
                raise SystemExit(
                    f"pool '{name}': conflicting labels for text {t!r}"
                )
            raise SystemExit(
                f"pool '{name}': duplicate text {t!r}"
            )
        seen[n] = int(y)


def check_disjoint(name_a, texts_a, name_b, texts_b):
    """Fail fast on normalized cross-split overlap."""
    a = {normalize(t) for t in texts_a}
    b = {normalize(t) for t in texts_b}
    overlap = a & b
    if overlap:
        raise SystemExit(
            f"leakage: {len(overlap)} normalized text(s) shared between "
            f"'{name_a}' and '{name_b}'"
        )


def precompute_permutations(pools, seed):
    """One independent seeded permutation per (source, class) pool.

    All four permutations are drawn even when a quota is zero, so every
    percentage level -- including the 0%/100% endpoints -- shares the same
    nested prefixes.
    """
    rng = np.random.default_rng(seed)
    perms = {}
    for source in SOURCES:
        for c in CLASSES:
            perms[(source, c)] = rng.permutation(len(pools[source][c]))
    return perms


def build_training_set(pools, perms, n_per_class, synth_per_class):
    """Exact quotas: n_per_class per label; synth_per_class synthetic.

    Each class/source takes a prefix of its precomputed permutation, so
    samples nest across percentage levels and endpoints share prefixes.
    """
    texts, labels = [], []
    for c in CLASSES:
        n_real = n_per_class - synth_per_class
        for source, take in (("real", n_real), ("synth", synth_per_class)):
            pool = pools[source][c]
            if take > len(pool):
                raise SystemExit(
                    f"insufficient pool: {source} label={c} has {len(pool)} "
                    f"examples, need {take}"
                )
            for i in perms[(source, c)][:take]:
                texts.append(pool[i])
                labels.append(c)
    return texts, np.asarray(labels, dtype=int)


def fit_predict(texts, labels, val, test, seed):
    vec = HashingVectorizer(
        analyzer="word",
        ngram_range=NGRAM_RANGE,
        n_features=N_FEATURES,
        lowercase=True,
        norm="l2",
        alternate_sign=False,
    )
    clf = SGDClassifier(
        loss="log_loss",
        penalty=PENALTY,
        alpha=ALPHA,
        learning_rate=LEARNING_RATE,
        max_iter=MAX_ITER,
        tol=None,               # no early stopping: fixed number of epochs
        shuffle=True,
        random_state=seed,
        average=False,
    )
    X = vec.transform(texts)
    clf.fit(X, labels)

    def logloss(xs, ys):
        p = clf.predict_proba(vec.transform(xs))
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return float(-np.mean(ys * np.log(p[:, 1]) + (1 - ys) * np.log(1 - p[:, 1])))

    test_pred = clf.predict(vec.transform(test["text"]))
    return {
        "train_logloss": logloss(texts, labels),
        "val_logloss": logloss(val["text"], val["label"]),
        "test_accuracy": float(accuracy_score(test["label"], test_pred)),
        "test_logloss": logloss(test["text"], test["label"]),
        "test_macro_f1": float(f1_score(test["label"], test_pred, average="macro")),
    }


def leakage_audit(train_texts, val_texts, test_texts):
    val_set = {normalize(t) for t in val_texts}
    test_set = {normalize(t) for t in test_texts}
    train_norms = [normalize(t) for t in train_texts]
    return {
        "n_train": len(train_texts),
        "n_duplicate_texts": len(train_norms) - len(set(train_norms)),
        "train_val_exact_overlap": len({normalize(t) for t in train_texts} & val_set),
        "train_test_exact_overlap": len({normalize(t) for t in train_texts} & test_set),
        "val_test_exact_overlap": len(val_set & test_set),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to input JSON")
    ap.add_argument("--out", default="./results", help="output directory")
    ap.add_argument("--n", type=int, default=N_DEFAULT,
                    help="total train size; must be divisible by 8 (default 160 -> 80 per class)")
    ap.add_argument("--synthetic-percentages", default=",".join(map(str, PCTS_DEFAULT)),
                    help="comma-separated synthetic shares, e.g. 0,25,50,75,100")
    args = ap.parse_args()

    if args.n % 8 != 0 or args.n < 8:
        raise SystemExit("--n must be a multiple of 8 and >= 8")
    try:
        pcts = [int(x) for x in args.synthetic_percentages.split(",") if x.strip() != ""]
    except ValueError:
        raise SystemExit("--synthetic-percentages must be comma-separated integers")
    if not pcts or any(p < 0 or p > 100 for p in pcts):
        raise SystemExit("--synthetic-percentages must be integers in [0, 100]")
    pcts = sorted(set(pcts))  # unique percentages only
    if 0 not in pcts:
        pcts = sorted([0] + pcts)  # baseline required for paired diffs
        print("note: added 0% baseline for paired differences", file=sys.stderr)

    n_per_class = args.n // 2
    for p in pcts:
        if (p * n_per_class) % 100 != 0:
            raise SystemExit(
                f"synthetic share {p}% does not give an integer per-class quota "
                f"for N={args.n}; choose N so all quotas are exact"
            )
    synth_quotas = {p: (p * n_per_class) // 100 for p in pcts}
    max_synth = max(synth_quotas.values())
    min_synth = min(synth_quotas.values())
    max_real = n_per_class - min_synth

    data = load_examples(args.data)

    pools = {
        "real": split_by_class(data["real_train"]),
        "synth": split_by_class(data["synthetic_train"]),
    }
    val = data["validation"]
    test = data["test"]

    # Fail-fast data validation: whole-pool duplicates/conflicts, sizes,
    # label-independent cross-pool overlap.
    for key in ("real_train", "synthetic_train", "validation", "test"):
        validate_pool(key, data[key])
    for source in SOURCES:
        for c in CLASSES:
            name = f"{source}_train label={c}"
            need = max_real if source == "real" else max_synth
            pool = pools[source][c]
            if len(pool) < need:
                raise SystemExit(
                    f"insufficient pool '{name}': {len(pool)} examples, need {need}"
                )
    check_disjoint("real_train", data["real_train"]["text"],
                   "synthetic_train", data["synthetic_train"]["text"])
    train_texts_all = (data["real_train"]["text"] + data["synthetic_train"]["text"])
    check_disjoint("train pools", train_texts_all, "validation", val["text"])
    check_disjoint("train pools", train_texts_all, "test", test["text"])
    check_disjoint("validation", val["text"], "test", test["text"])
    if min(np.bincount(val["label"], minlength=2)) == 0 or min(np.bincount(test["label"], minlength=2)) == 0:
        raise SystemExit("validation and test must contain both classes")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    perms_by_seed = {seed: precompute_permutations(pools, seed) for seed in SEEDS}

    rows = []
    audits = []
    for pct in pcts:
        synth_per_class = synth_quotas[pct]
        for seed in SEEDS:
            texts, labels = build_training_set(
                pools, perms_by_seed[seed], n_per_class, synth_per_class
            )
            leak = leakage_audit(texts, val["text"], test["text"])
            audits.append({"synthetic_pct": pct, "seed": seed,
                           "n_synth": synth_per_class * 2, **leak})
            metrics = fit_predict(texts, labels, val, test, seed)
            rows.append({"synthetic_pct": pct, "seed": seed,
                         "n_train": len(texts), "n_synth": synth_per_class * 2,
                         **metrics})
            print(f"pct={pct:>3}% seed={seed}: val_ll={metrics['val_logloss']:.4f} "
                  f"test_acc={metrics['test_accuracy']:.4f} train_ll={metrics['train_logloss']:.4f}")

    # CSV: one row per (pct, seed)
    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # JSON summary: per-condition stats + paired diffs vs 0% baseline
    by_pct = {}
    for r in rows:
        by_pct.setdefault(r["synthetic_pct"], []).append(r)
    metric_names = ["train_logloss", "val_logloss", "test_accuracy", "test_logloss", "test_macro_f1"]
    baseline = {r["seed"]: r for r in by_pct.get(0, [])}
    summary = {
        "config": {
            "n": args.n,
            "n_per_class": n_per_class,
            "synthetic_percentages": pcts,
            "synthetic_quotas_per_class": {str(p): synth_quotas[p] for p in pcts},
            "seeds": SEEDS,
            "max_iter_epochs": MAX_ITER,
            "vectorizer": {"analyzer": "word", "ngram_range": list(NGRAM_RANGE),
                           "n_features": N_FEATURES, "lowercase": True, "norm": "l2"},
            "classifier": {"loss": "log_loss", "penalty": PENALTY, "alpha": ALPHA,
                           "learning_rate": LEARNING_RATE, "tol": None,
                           "early_stopping": False},
            "paired_design": "same seeds and nested samples across all percentages; "
                             "identical real validation/test for every condition; "
                             "one independent permutation per (source, class) pool per seed",
        },
        "data": {
            "n_real_train": len(data["real_train"]["text"]),
            "n_synth_train": len(data["synthetic_train"]["text"]),
            "n_validation": len(val["text"]),
            "n_test": len(test["text"]),
            "input_metadata": data["metadata"],
        },
        "conditions": {},
    }
    for pct in sorted(by_pct):
        cond_rows = by_pct[pct]
        entry = {"n_seeds": len(cond_rows), "metrics": {}}
        for m in metric_names:
            vals = np.array([r[m] for r in cond_rows])
            entry["metrics"][m] = {"mean": float(vals.mean()),
                                   "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
        if pct != 0 and baseline:
            diffs = {}
            for m in metric_names:
                pairs = [(r[m], baseline[r["seed"]][m]) for r in cond_rows if r["seed"] in baseline]
                if pairs:
                    d = np.array([a - b for a, b in pairs])
                    diffs[m] = {"mean_diff": float(d.mean()),
                                "std_diff": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                                "per_seed_diff": {str(r["seed"]): float(r[m] - baseline[r["seed"]][m])
                                                  for r in cond_rows if r["seed"] in baseline}}
            entry["paired_diff_vs_0pct"] = diffs
        summary["conditions"][str(pct)] = entry

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(out_dir / "leakage.json", "w", encoding="utf-8") as f:
        json.dump({"per_condition_seed": audits,
                   "max_train_val_overlap": max(a["train_val_exact_overlap"] for a in audits),
                   "max_train_test_overlap": max(a["train_test_exact_overlap"] for a in audits),
                   "max_val_test_overlap": max(a["val_test_exact_overlap"] for a in audits),
                   "max_duplicate_texts": max(a["n_duplicate_texts"] for a in audits)},
                  f, indent=2, ensure_ascii=False)

    plot(summary, out_dir / "results.png")
    print(f"\nwrote {csv_path}, {out_dir/'summary.json'}, {out_dir/'results.png'}, {out_dir/'leakage.json'}")


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pcts = sorted(int(k) for k in summary["conditions"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, title in [
        (axes[0], "test_accuracy", "Test accuracy"),
        (axes[1], "val_logloss", "Validation log loss"),
        (axes[2], "test_logloss", "Test log loss"),
    ]:
        xs, means, stds = [], [], []
        for p in pcts:
            mm = summary["conditions"][str(p)]["metrics"][metric]
            xs.append(p); means.append(mm["mean"]); stds.append(mm["std"])
        ax.errorbar(xs, means, yerr=stds, marker="o", capsize=4)
        ax.set_xlabel("synthetic share (%)")
        ax.set_title(title)
        ax.set_xticks(xs)
    fig.suptitle("Real vs. synthetic training mix (mean +/- std over 5 paired seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
