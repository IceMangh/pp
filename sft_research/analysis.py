"""Paired-seed statistics, prediction slices and research figures."""
import argparse
import csv
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from .experiment import split_hash
from .model import Config
from .training import lr_multiplier, updates_and_warmup, write_json

PRIMARY = "test_accuracy"
METRICS = (
    PRIMARY, "test_macro_f1", "test_macro_precision", "test_macro_recall",
    "test_balanced_accuracy", "test_roc_auc", "validation_lm_loss",
    "train_lm_loss", "test_lm_loss", "test_classification_log_loss",
    "training_seconds", "optimizer_steps", "input_tokens", "padded_positions",
    "target_tokens", "trainable_parameters",
)


def describe(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else None
    radius = float(t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if sd is not None else None
    return {
        "n": n, "mean": mean, "sd": sd,
        "ci95": [mean - radius, mean + radius] if radius is not None else None,
    }


def paired_stats(differences):
    values = np.asarray(list(differences.values()), dtype=float)
    stats = describe(values)
    n = len(values)
    observed = abs(float(values.sum()))
    if n <= 20:
        signed = np.zeros(1)
        for effect in values:
            signed = np.concatenate((signed + effect, signed - effect))
        p = float(np.mean(np.abs(signed) >= observed - 1e-12))
        method = "exact sign-flip under a symmetric paired null"
    else:
        rng = np.random.default_rng(64512)
        trials = 100_000
        signed = rng.choice([-1, 1], size=(trials, n)) @ values
        p = float((1 + np.count_nonzero(np.abs(signed) >= observed - 1e-12)) / (trials + 1))
        method = "Monte Carlo sign-flip under a symmetric paired null (100000 draws)"
    return {**stats, "p_value": p if n >= 2 else None, "p_method": method,
            "cohen_dz": stats["mean"] / stats["sd"] if stats["sd"] else None,
            "positive_tie_negative": [int((values > 0).sum()), int((values == 0).sum()),
                                      int((values < 0).sum())],
            "per_seed": differences}


def holm(results):
    ranked = sorted((row for row in results if row["p_value"] is not None),
                    key=lambda row: row["p_value"])
    adjusted = 0.0
    for index, row in enumerate(ranked):
        adjusted = max(adjusted, min(1.0, row["p_value"] * (len(ranked) - index)))
        row["p_holm"] = adjusted


def jsonlines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def flatten(row):
    result = {key: row[key] for key in ("n", "share", "seed", "training_seconds",
             "optimizer_steps", "input_tokens", "padded_positions", "target_tokens", "trainable_parameters")}
    for split in ("train", "validation", "test"):
        for metric, value in row[split].items():
            if isinstance(value, (int, float)):
                result[f"{split}_{metric}"] = value
    result.update(row["memory"])
    return result


def series_stats(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["share"]][row["seed"]] = row
    baseline = groups[0]
    output = {}
    for share, group in sorted(groups.items()):
        metric_keys = [metric for metric in METRICS if all(metric in row for row in group.values())]
        output[share] = {
            "absolute": {metric: describe([row[metric] for row in group.values()]) for metric in metric_keys},
            "paired": {
                metric: paired_stats({seed: row[metric] - baseline[seed][metric]
                                      for seed, row in group.items() if seed in baseline})
                for metric in metric_keys if share and set(baseline) & set(group)
                and all(metric in row for row in baseline.values())
            },
        }
    for metric in METRICS:
        family = [item["paired"][metric] for item in output.values() if metric in item["paired"]]
        holm(family)
    return output


def read_series(root, allow_partial):
    request = json.loads((root / "request.json").read_text())
    if request["phase"] != "study":
        raise ValueError(f"{root} does not contain a study")
    expected = {(share, seed) for share in request["shares"] for seed in request["seeds"]}
    runs = {}
    for path in sorted(root.glob("*/result.json")):
        row = json.loads(path.read_text())
        key = (row["share"], row["seed"])
        if key in runs or key not in expected or row["n"] != request["n"]:
            raise ValueError(f"invalid or duplicate study cell at {path}")
        if any(row[field] != request[field] for field in ("config", "test_hash", "validation_hash")):
            raise ValueError(f"run differs from study manifest at {path}")
        runs[key] = (row, path.parent)
    if runs.keys() != expected and not allow_partial:
        raise ValueError(f"{root} is missing study cells {sorted(expected - runs.keys())}")
    if not runs or not any(share == 0 for share, _ in runs):
        raise ValueError(f"{root} is missing the zero-synthetic reference")
    invariants = {(r["base_hash"], r["optimizer_steps"], r["padded_positions"], r["target_tokens"])
                  for r, _ in runs.values()}
    # Multi-token labels still have fixed total target tokens under exact class balance.
    if len(invariants) != 1:
        raise ValueError(f"{root} has inconsistent checkpoint or budgets")
    return request, runs


def verify_cells(request, runs):
    """Recompute budgets, applied LR, source of predictions and pairing."""
    config = Config(**request["config"])
    planned, warmup = updates_and_warmup(request["n"], config)
    starts = {}
    records = []
    for (share, seed), (row, directory) in runs.items():
        sample = json.loads((directory / "sample.json").read_text())
        steps = jsonlines(directory / "steps.jsonl")
        val = jsonlines(directory / "validation.jsonl")
        predictions = jsonlines(directory / "test_predictions.jsonl.gz")
        if starts.setdefault(seed, row["trainable_hash_before"]) != row["trainable_hash_before"]:
            raise ValueError(f"initial adapter hash differs in {directory}")
        if row["trainable_hash_before"] == row["trainable_hash_after"]:
            raise ValueError(f"unchanged trainable weights in {directory}")
        if (row["planned_optimizer_steps"], row["scheduler_steps"], len(steps), val[-1]["step"]) != (planned,) * 4:
            raise ValueError(f"optimizer, scheduler or validation trace mismatch in {directory}")
        for index, step in enumerate(steps):
            expected_lr = config.lr * lr_multiplier(index, planned, warmup, config.scheduler)
            if (step["step"] != index + 1 or not math.isclose(step["learning_rate"], expected_lr)
                    or not math.isfinite(step["train_lm_loss"])
                    or not math.isfinite(step["gradient_norm_before_clip"])):
                raise ValueError(f"invalid optimizer trace at step {index + 1} in {directory}")
        for token_type in ("input_tokens", "padded_positions", "target_tokens"):
            if row[token_type] != sum(step[token_type] for step in steps):
                raise ValueError(f"{token_type} mismatch in {directory}")
        accuracy = sum(r["label"] == r["prediction"] for r in predictions) / len(predictions)
        fingerprint = split_hash({key: [p[key] for p in predictions] for key in ("text", "label")})
        if row["test"]["accuracy"] != accuracy or fingerprint != request["test_hash"]:
            raise ValueError(f"test predictions differ from recorded data or accuracy in {directory}")
        if (sample["n_synthetic"] != request["n"] * share // 100
                or sample["n_real"] + sample["n_synthetic"] != request["n"]
                or 2 * sample["per_class"] != request["n"]
                or any(sample[key] for key in ("n_duplicate_texts", "train_val_exact_overlap",
                                              "train_test_exact_overlap", "val_test_exact_overlap"))):
            raise ValueError(f"quota or leakage check failed in {directory}")
        records.append({
            "seed": seed, "share": share, "training_sample_hash": sample["sample_hash"],
            "optimizer_steps": planned, "warmup_steps": warmup, "test_predictions": len(predictions),
            "padded_positions": row["padded_positions"], "input_tokens": row["input_tokens"],
            "target_tokens": row["target_tokens"], "trainable_hash_changed": True,
        })
    return {"base_hash": next(iter(runs.values()))[0]["base_hash"],
            "trainable_start_hash_by_seed": starts, "cells": records}



def finish_plot(fig, out):
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def errorbar(ax, x, stats, label=None):
    means = [item["mean"] for item in stats]
    radius = [item["ci95"][1] - item["mean"] if item["ci95"] else 0 for item in stats]
    ax.errorbar(x, means, yerr=radius, marker="o", capsize=4, label=label)


def metrics_figures(series, out):
    for metric, title in [
        ("test_accuracy", "Test accuracy"),
        ("test_macro_f1", "Test macro F1"),
        ("validation_lm_loss", "Validation answer LM loss (nats/token)"),
    ]:
        fig, ax = plt.subplots(figsize=(7.4, 4.1), layout="constrained")
        for n, result in series.items():
            stats = result["stats"]
            errorbar(ax, list(stats), [v["absolute"][metric] for v in stats.values()], f"N={n}")
        ax.set(xlabel="Synthetic share (%)", ylabel=title, xticks=[0, 25, 50, 75, 100])
        ax.grid(alpha=.22)
        ax.legend()
        finish_plot(fig, out / f"{metric}.png")


def paired_figures(series, out):
    fig, axes = plt.subplots(1, len(series), squeeze=False, figsize=(6 * len(series), 4),
                             sharey=True, layout="constrained")
    for ax, (n, result) in zip(axes[0], series.items()):
        groups = {pct: value["paired"][PRIMARY] for pct, value in result["stats"].items() if pct}
        for seed in sorted({s for group in groups.values() for s in group["per_seed"]}):
            shares = [p for p, group in groups.items() if seed in group["per_seed"]]
            ax.plot([0, *shares], [0, *[100 * groups[p]["per_seed"][seed] for p in shares]],
                    marker=".", alpha=.55, label=str(seed))
        ax.axhline(0, color="black", lw=.8)
        ax.set(title=f"N={n}", xlabel="Synthetic share (%)", xticks=[0, 25, 50, 75, 100])
    axes[0, 0].set_ylabel("Paired test accuracy difference (pp)")
    axes[0, -1].legend(title="Seed", fontsize=8, loc="best")
    finish_plot(fig, out / "paired_accuracy_by_seed.png")
    if len(series) < 2:
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.1), layout="constrained")
    for n, result in series.items():
        groups = {pct: value["paired"][PRIMARY] for pct, value in result["stats"].items() if pct}
        errorbar(ax, list(groups), list(groups.values()), f"N={n}")
    ax.axhline(0, color="black", lw=.8)
    ax.set(xlabel="Synthetic share (%)", ylabel="Paired test accuracy difference", xticks=[25, 50, 75, 100])
    ax.legend()
    finish_plot(fig, out / "size_by_synthetic_share.png")


def curves(runs, out, n):
    metrics = [
        ("steps.jsonl", "train_lm_loss", "Train answer LM loss (nats/token)"),
        ("validation.jsonl", "lm_loss", "Validation answer LM loss (nats/token)"),
        ("steps.jsonl", "learning_rate", "AdamW learning rate applied"),
        ("steps.jsonl", "gradient_norm_before_clip", "Gradient norm before clipping"),
    ]
    for file, key, label in metrics:
        fig, ax = plt.subplots(figsize=(8.1, 4.4), layout="constrained")
        by_share = defaultdict(lambda: defaultdict(list))
        for (share, _), (_, directory) in runs.items():
            for row in jsonlines(directory / file):
                by_share[share][row["step"]].append(row[key])
        for share, steps in sorted(by_share.items()):
            x = sorted(steps)
            stats = [describe(steps[step]) for step in x]
            line, = ax.plot(x, [r["mean"] for r in stats], marker="." if file == "validation.jsonl" else None,
                            label=f"{share}%")
            if key != "learning_rate" and all(row["ci95"] for row in stats):
                ci = np.array([row["ci95"] for row in stats])
                ax.fill_between(x, ci[:, 0], ci[:, 1], alpha=.10, color=line.get_color())
        ax.set(xlabel="Optimizer step", ylabel=label, title=f"N={n}")
        ax.legend(title="Synthetic share", ncol=min(len(by_share), 5))
        ax.grid(alpha=.2)
        finish_plot(fig, out / f"n{n}-{key}.png")


def confusion_figures(runs, out, n):
    shares = sorted({share for share, _ in runs})
    fig, axes = plt.subplots(1, len(shares), squeeze=False, figsize=(3 * len(shares), 3.3),
                             layout="constrained")
    matrices = {}
    for ax, share in zip(axes[0], shares):
        raw = np.array([row["test"]["confusion_matrix"] for key, (row, _) in runs.items() if key[0] == share])
        rate = raw / raw.sum(axis=2, keepdims=True)
        average = rate.mean(axis=0)
        matrices[share] = {"by_seed_sum": raw.sum(axis=0).tolist(), "mean_row_proportions": average.tolist()}
        ax.imshow(average, vmin=0, vmax=1, cmap="Blues")
        for i, j in np.ndindex(2, 2):
            ax.text(j, i, f"{average[i, j]:.0%}", ha="center", va="center",
                    color="white" if average[i, j] > .55 else "black")
        ax.set(title=f"{share}% synthetic", xticks=[0, 1], yticks=[0, 1],
               xticklabels=["neg", "pos"], yticklabels=["neg", "pos"], xlabel="Predicted")
    axes[0, 0].set_ylabel("True label")
    finish_plot(fig, out / f"n{n}-confusion.png")
    return matrices


def error_slices(runs):
    per_share = defaultdict(list)
    for (share, seed), (_, directory) in runs.items():
        predictions = jsonlines(directory / "test_predictions.jsonl.gz")
        slices = {
            "all": lambda r: True,
            "negation": lambda r: bool(re.search(r"\b(no|not|never|neither|without)\b|n't", r["text"], re.I)),
            "contrast": lambda r: bool(re.search(r"\b(but|yet|although|though|despite)\b", r["text"], re.I)),
            "short_le_7_words": lambda r: len(r["text"].split()) <= 7,
            "negative": lambda r: r["label"] == 0,
            "positive": lambda r: r["label"] == 1,
        }
        errors = [r for r in predictions if r["label"] != r["prediction"]]
        per_share[share].append({
            "seed": seed,
            "slices": {name: {"n": len(rows), "errors": sum(r["label"] != r["prediction"] for r in rows)}
                       for name, predicate in slices.items()
                       for rows in [[r for r in predictions if predicate(r)]]},
            "confident_errors": sorted(errors, key=lambda r: abs(r["positive_probability"] - .5),
                                       reverse=True)[:3],
        })
    return dict(per_share)


def model_comparison(study, baselines, out):
    if not baselines:
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
    labels = ["Qwen2.5 Base + LoRA"]
    values = [study["stats"][0]["absolute"][PRIMARY]]
    for name, path in baselines:
        with Path(path).open(newline="") as handle:
            records = list(csv.DictReader(handle))
        labels.append(name)
        values.append(describe([float(row["test_accuracy"]) for row in records
                                if int(row["synthetic_pct"]) == 0]))
    means = [v["mean"] for v in values]
    radii = [v["ci95"][1] - v["mean"] if v["ci95"] else 0 for v in values]
    ax.errorbar(means, range(len(values)), xerr=radii, fmt="o", capsize=5)
    ax.set(xlabel="Test accuracy", yticks=range(len(labels)), yticklabels=labels,
           title="Real-only baselines (N=160, same labeled SST-2 dev split)")
    ax.axvline(444 / 872, color="0.5", linestyle=":", label="Majority baseline (50.9%)")
    ax.legend()
    ax.grid(alpha=.2, axis="x")
    finish_plot(fig, out / "model_comparison.png")


def linear_size_comparison(files, out):
    """Supplement the SFT series with three cheap classical control series."""
    fig, ax = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
    results = {}
    for n, filename in sorted(files, key=lambda item: int(item[0])):
        with Path(filename).open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        grouped = defaultdict(dict)
        for row in rows:
            if int(row["n_train"]) != int(n):
                raise ValueError(f"unexpected N in {filename}")
            grouped[int(row["synthetic_pct"])][int(row["seed"])] = float(row["test_accuracy"])
        baseline = grouped[0]
        if any(set(values) != set(baseline) for values in grouped.values()):
            raise ValueError(f"unpaired SGD seeds in {filename}")
        results[n] = {
            share: paired_stats({seed: score - baseline[seed] for seed, score in values.items()})
            for share, values in sorted(grouped.items()) if share
        }
        holm(list(results[n].values()))
        errorbar(ax, list(results[n]), list(results[n].values()), f"N={n}")
    ax.axhline(0, color="black", lw=.8)
    ax.set(xlabel="Synthetic share (%)", ylabel="Paired test accuracy difference",
           xticks=[25, 50, 75, 100], title="SGDClassifier size control on the Qwen-generated pool")
    ax.legend()
    ax.grid(alpha=.2)
    finish_plot(fig, out / "sgd_size_by_synthetic_share.png")
    write_json(out / "sgd_size_statistics.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path, nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--baseline", nargs=2, action="append", default=[], metavar=("NAME", "CSV"))
    parser.add_argument("--sgd-size", nargs=2, action="append", default=[], metavar=("N", "CSV"))
    args = parser.parse_args()
    if not args.series and not args.sgd_size:
        parser.error("provide at least one SFT series or --sgd-size input")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sgd_size:
        linear_size_comparison(args.sgd_size, args.out)
    if not args.series:
        return
    series = {}
    table = []
    common = None
    common_start = None
    for directory in args.series:
        request, runs = read_series(directory, args.allow_partial)
        n = request["n"]
        design = {k: request[k] for k in (
            "config", "prompt", "data_sha256", "seeds", "validation_hash", "test_hash", "device", "dtype",
        )}
        if n in series or (common is not None and design != common):
            raise ValueError("dataset-size analysis requires different N and otherwise identical manifests")
        base_hash = next(iter(runs.values()))[0]["base_hash"]
        if common_start is not None and base_hash != common_start:
            raise ValueError("dataset-size analysis requires identical pretrained weights")
        common_start = base_hash
        common = design
        flat = [flatten(row) for row, _ in runs.values()]
        table.extend(flat)
        series[n] = {
            "stats": series_stats(flat), "source": str(directory),
            "expected": len(request["shares"]) * len(request["seeds"]), "complete": len(runs),
            "quality_checks": verify_cells(request, runs),
            "confusion": confusion_figures(runs, args.out, n), "error_analysis": error_slices(runs),
        }
        curves(runs, args.out, n)
    series = dict(sorted(series.items()))
    columns = list(dict.fromkeys(key for row in table for key in row))
    with (args.out / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)
    size_contrasts = {}
    reference = next(iter(series.values()))["stats"]
    for n, row in list(series.items())[1:]:
        contrasts = {}
        for share in set(reference) & set(row["stats"]) - {0}:
            base = reference[share]["paired"][PRIMARY]["per_seed"]
            current = row["stats"][share]["paired"][PRIMARY]["per_seed"]
            if base.keys() & current.keys():
                contrasts[share] = paired_stats({seed: current[seed] - base[seed]
                                                for seed in sorted(base.keys() & current.keys())})
        holm(list(contrasts.values()))
        size_contrasts[n] = contrasts
    write_json(args.out / "statistics.json", {
        "design": common, "primary_outcome": PRIMARY,
        "uncertainty": "95% Student t CI over paired seeds on a fixed real test set, not population-level inference",
        "multiplicity": "Holm adjustment for four contrasts separately by N and metric",
        "effect_size": "mean paired difference and Cohen dz (undefined at zero paired SD)",
        "series": series, "size_interactions_vs_smallest_n": size_contrasts,
    })
    metrics_figures(series, args.out)
    paired_figures(series, args.out)
    if 160 in series:
        model_comparison(series[160], args.baseline, args.out)


if __name__ == "__main__":
    main()
