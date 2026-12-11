"""Run diagnostics, select a pilot configuration, and execute matched series."""
import argparse
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from itertools import combinations
from pathlib import Path

# Required by deterministic CUDA GEMMs. Set before torch initializes CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch

import run_experiment as baseline

from .model import Config, Encoder, PROMPT, load_model, load_tokenizer, resolve_device, resolve_dtype, seed_everything
from .training import encoded_split, evaluate, train, write_json

SHARES = tuple(baseline.PCTS_DEFAULT)
SEEDS = tuple(baseline.SEEDS)


def sha256_file(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_hash(split):
    payload = list(zip(split["text"], map(int, split["label"])))
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def prefix_sample(split, limit, seed=5687):
    if not limit or limit >= len(split["text"]):
        return split
    # An index permutation is fixed and independent of the treatment seeds.
    rng = random.Random(seed)
    classes = [[i for i, y in enumerate(split["label"]) if y == label] for label in (0, 1)]
    for indices in classes:
        rng.shuffle(indices)
    n0 = round(limit * len(classes[0]) / len(split["text"]))
    indices = sorted(classes[0][:n0] + classes[1][:limit - n0])
    return {key: [values[i] for i in indices] for key, values in split.items()}


def parse_csv_ints(raw):
    values = tuple(int(value) for value in raw.split(","))
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("values must be unique")
    return values


def pool_design(data, n, shares, include_test):
    if n < 2 or n % 2 or any(not 0 <= share <= 100 or (n // 2) * share % 100 for share in shares):
        raise ValueError("N must produce integer balanced quotas for every requested share")
    names = ["real_train", "synthetic_train", "validation"]
    if include_test:
        names.append("test")
    for key in names:
        baseline.validate_pool(key, data[key])
        if key in {"validation", "test"} and set(data[key]["label"]) != {0, 1}:
            raise ValueError(f"{key} requires both labels")
    for one, two in combinations(names, 2):
        baseline.check_disjoint(one, data[one]["text"], two, data[two]["text"])
    pools = {name: baseline.split_by_class(data[key])
             for name, key in (("real", "real_train"), ("synth", "synthetic_train"))}
    quotas = {share: n // 2 * share // 100 for share in shares}
    for name, need in (("real", n // 2 - min(quotas.values())), ("synth", max(quotas.values()))):
        for label, pool in pools[name].items():
            if len(pool) < need:
                raise ValueError(f"{name} class {label} has {len(pool)} examples, needs {need}")
    return pools, quotas


def save_predictions(path, predictions):
    temporary = path.with_name(".partial-" + path.name)
    # Fixed gzip mtime and no embedded path so repeated predictions hash alike.
    raw = ("\n".join(json.dumps(row, ensure_ascii=False) for row in predictions) + "\n").encode()
    temporary.write_bytes(gzip.compress(raw, mtime=0))
    temporary.replace(path)


def selected_config(zero_path, sanity_path, candidates, path):
    zero, sanity, *pilots = [json.loads(Path(p).read_text()) for p in [zero_path, sanity_path, *candidates]]
    if zero.get("phase") != "zero" or sanity.get("phase") != "sanity":
        raise ValueError("selection requires zero-shot and sanity manifests")
    if sanity["train"]["accuracy"] < 0.95:
        raise ValueError("sanity gate failed: training accuracy below 95%")
    if not pilots or any(p.get("phase") != "pilot" or p["share"] != 0 for p in pilots):
        raise ValueError("only real-data pilot runs can select hyperparameters")
    for p in [sanity, *pilots]:
        fields = ("base_hash", "prompt", "validation_hash", "backend", "dtype")
        if any(p[field] != zero[field] for field in fields):
            raise ValueError("diagnostics must share pretrained weights, prompt, validation and backend")
    comparisons = ("n", "seed", "real_train_hash")
    if any(any(p[key] != pilots[0][key] for key in comparisons) for p in pilots):
        raise ValueError("pilot candidates must share sampling and real training data")
    best = max(pilots, key=lambda p: (
        p["validation"]["accuracy"], p["validation"]["macro_f1"], -p["validation"]["lm_loss"],
    ))
    metrics = best["validation"]
    if metrics["accuracy"] < metrics["majority_accuracy"] + 0.10 or metrics["balanced_accuracy"] < 0.60:
        raise ValueError("pilot gate failed: baseline margin or balanced accuracy too small")
    if min(metrics["prediction_counts"]) < 0.05 * sum(metrics["prediction_counts"]):
        raise ValueError("pilot gate failed: collapsed class predictions")
    if best["config"]["padding"] != "fixed":
        raise ValueError("main series requires fixed padding for the matched compute budget")
    lock = {
        "config": best["config"], "prompt": best["prompt"], "answers": best["answers"],
        "base_hash": best["base_hash"], "real_train_hash": best["real_train_hash"],
        "pilot_backend": best["backend"], "pilot_dtype": best["dtype"],
        "validation_hash": best["validation_hash"], "validation_limit": best["validation_limit"],
        "zero_shot_accuracy": zero["validation"]["accuracy"],
        "sanity_accuracy": sanity["train"]["accuracy"],
        "selection_rule": "max accuracy, then macro F1, then minimum answer LM loss; validation only",
        "winner": str(candidates[pilots.index(best)]),
        "diagnostics": {str(item): sha256_file(item) for item in [zero_path, sanity_path, *candidates]},
    }
    write_json(path, lock)
    print(f"Locked {lock['winner']}, validation accuracy {metrics['accuracy']:.4f}", flush=True)


def run(args):
    data = baseline.load_examples(args.data)
    lock = json.loads(args.lock.read_text()) if args.phase == "study" else None
    config = Config(**(lock["config"] if lock else json.loads(args.config.read_text()) if args.config else {}))
    if args.phase == "study" and (args.shares != SHARES or len(args.seeds) < 5):
        raise ValueError("study requires all five shares in order and >=5 paired seeds")
    if args.phase in ("zero", "sanity", "pilot") and (args.shares != (0,) or len(args.seeds) != 1):
        raise ValueError("diagnostics require one seed and 0% synthetic")
    if args.phase == "sanity" and not 16 <= args.n <= 32:
        raise ValueError("sanity requires 16–32 real examples")
    include_test = args.phase in ("study", "smoke")
    pools, quotas = pool_design(data, args.n, args.shares, include_test)
    limit = lock["validation_limit"] if lock else args.validation_limit
    val = prefix_sample(data["validation"], limit)
    hashes = {"real_train_hash": split_hash(data["real_train"]), "validation_hash": split_hash(val)}
    if include_test:
        hashes.update(synthetic_train_hash=split_hash(data["synthetic_train"]), test_hash=split_hash(data["test"]))
    if lock:
        for key in ("real_train_hash", "validation_hash"):
            if hashes[key] != lock[key]:
                raise ValueError(f"study data differ from the pilot lock: {key}")
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    dtype = resolve_dtype(config.precision, device)
    tokenizer = load_tokenizer(config, args.local_model, args.local_tokenizer)
    encoder = Encoder(tokenizer, config)
    if lock and (lock["prompt"] != PROMPT or lock["answers"] != encoder.answers):
        raise ValueError("prompt or tokenized answers differ from the pilot lock")
    validation = encoded_split(encoder, val)
    test = encoded_split(encoder, data["test"]) if include_test else []
    args.out.mkdir(parents=True, exist_ok=True)
    package_names = ("torch", "transformers", "peft", "accelerate", "numpy", "scikit-learn",
                     "huggingface-hub", "tokenizers", "safetensors", "scipy", "matplotlib")
    versions = {name: importlib.metadata.version(name) for name in package_names}
    git_revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    source_dir = Path(__file__).parent
    request = {
        "phase": args.phase, "n": args.n, "data_sha256": sha256_file(args.data),
        "config": config.as_dict(), "prompt": PROMPT, "answers": encoder.answers,
        "seeds": list(args.seeds), "shares": list(args.shares), "validation_limit": limit,
        "device": str(device), "dtype": str(dtype), "threads": args.threads,
        "save_checkpoint": not args.skip_checkpoint,
        "platform": platform.platform(), "python": platform.python_version(),
        "git_revision": git_revision, "versions": versions, **hashes,
        "code_sha256": {path.name: sha256_file(path) for path in sorted(source_dir.glob("*.py"))
                        if path.name in {"experiment.py", "model.py", "training.py"}},
        "local_inputs_sha256": {
            str(file): sha256_file(file)
            for root in {args.local_model, args.local_tokenizer} - {None}
            for file in sorted(Path(root).iterdir()) if file.is_file() and not file.name.endswith(".part")
        },
    }
    request_path = args.out / "request.json"
    if request_path.exists():
        # A subsequent analysis-only commit does not invalidate completed runs.
        previous = json.loads(request_path.read_text())
        if {k: v for k, v in previous.items() if k != "git_revision"} != {
            k: v for k, v in request.items() if k != "git_revision"
        }:
            raise ValueError("existing output belongs to a different experiment")
    else:
        write_json(request_path, request)
    same_dtype = lock and lock.get("pilot_dtype") == str(dtype)
    base_hash = lock["base_hash"] if lock and (args.same_backend or same_dtype) else None
    budgets = set()
    restart_hashes = {}
    for seed in args.seeds:
        permutations = baseline.precompute_permutations(pools, seed)
        for share in args.shares:
            out = args.out / f"n{args.n}-p{share:03d}-seed{seed}"
            record = out / "result.json"
            if record.exists():
                summary = json.loads(record.read_text())
                if base_hash not in (None, summary["base_hash"]):
                    raise RuntimeError("completed run starts from a different checkpoint")
                base_hash = summary["base_hash"]
                budgets.add((summary.get("optimizer_steps"), summary.get("padded_positions")))
                if args.phase == "study":
                    start = summary["trainable_hash_before"]
                    if restart_hashes.setdefault(seed, start) != start or len(budgets) != 1:
                        raise RuntimeError("paired start or compute budget differs in completed cells")
                continue
            # Preserve failed attempts. The next invocation starts with fresh weights.
            if out.exists():
                for attempt in range(1, 10000):
                    previous = out.with_name(out.name + f".attempt{attempt}")
                    if not previous.exists():
                        out.rename(previous)
                        break
            out.mkdir()
            seed_everything(seed)
            try:
                model, initial = load_model(config, device, dtype, args.local_model, args.phase == "zero")
                if base_hash not in (None, initial):
                    raise RuntimeError("initial pretrained weights differ between runs")
                base_hash = initial
                row = {
                    "phase": args.phase, "seed": seed, "share": share, "n": args.n, "base_hash": initial,
                    "backend": str(device), "dtype": str(dtype), "config": config.as_dict(),
                    "prompt": PROMPT, "answers": encoder.answers, "validation_limit": limit, **hashes,
                }
                if args.phase == "zero":
                    row["validation"], val_preds = evaluate(
                        model, encoder, validation, config.eval_batch, device, dtype
                    )
                else:
                    texts, labels = baseline.build_training_set(pools, permutations, args.n // 2, quotas[share])
                    training = encoded_split(encoder, {"text": texts, "label": labels})
                    sample = {
                        "n_real": args.n - 2 * quotas[share], "n_synthetic": 2 * quotas[share],
                        "per_class": args.n // 2,
                        "sample_hash": split_hash({"text": texts, "label": labels}),
                        "truncated_examples": sum(item[-1] for item in training),
                    }
                    if include_test:
                        sample.update(baseline.leakage_audit(texts, val["text"], data["test"]["text"]))
                    write_json(out / "sample.json", sample)
                    stats, train_preds, val_preds = train(
                        model, tokenizer, encoder, training, validation, config, seed, device, dtype,
                        out, not args.skip_checkpoint,
                    )
                    row.update(stats)
                    budgets.add((row["optimizer_steps"], row["padded_positions"]))
                    if args.phase == "study":
                        start = row["trainable_hash_before"]
                        if restart_hashes.setdefault(seed, start) != start:
                            raise RuntimeError("initial trainable parameters differ within a paired seed")
                        if len(budgets) != 1:
                            raise RuntimeError("optimizer or padded token budget differs between study arms")
                    save_predictions(out / "train_predictions.jsonl.gz", train_preds)
                save_predictions(out / "validation_predictions.jsonl.gz", val_preds)
                if include_test:
                    row["test"], test_preds = evaluate(model, encoder, test, config.eval_batch, device, dtype)
                    save_predictions(out / "test_predictions.jsonl.gz", test_preds)
                write_json(record, row)
                print(f"{args.phase}: {out.name} validation accuracy={row['validation']['accuracy']:.4f}",
                      flush=True)
                del model
            except Exception as error:
                write_json(out / "failure.json", {"type": type(error).__name__, "message": str(error)})
                raise
            if device.type == "mps":
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--phase", required=True, choices=["zero", "sanity", "pilot", "smoke", "study"])
    runner.add_argument("--data", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--config", type=Path)
    runner.add_argument("--lock", type=Path)
    runner.add_argument("--n", type=int, default=160)
    runner.add_argument("--seeds", type=parse_csv_ints)
    runner.add_argument("--shares", type=parse_csv_ints)
    runner.add_argument("--validation-limit", type=int, default=0)
    runner.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    runner.add_argument("--threads", type=int, default=4)
    runner.add_argument("--local-model")
    runner.add_argument("--local-tokenizer")
    runner.add_argument("--same-backend", action="store_true", help="compare study base hash to this pilot backend")
    runner.add_argument("--skip-checkpoint", action="store_true")
    selection = sub.add_parser("select")
    for name in ("zero", "sanity", "out"):
        selection.add_argument(f"--{name}", type=Path, required=True)
    selection.add_argument("pilots", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "select":
        selected_config(args.zero, args.sanity, args.pilots, args.out)
        return
    if (args.phase == "study") != bool(args.lock) or (args.lock and args.config):
        parser.error("study requires --lock and rejects --config; diagnostics use --config")
    if args.validation_limit < 0 or args.validation_limit == 1 or args.threads < 1:
        parser.error("invalid validation limit or thread count")
    args.seeds = args.seeds or (SEEDS if args.phase == "study" else (SEEDS[0],))
    args.shares = args.shares or (SHARES if args.phase == "study" else (0,))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".run.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another experiment is writing to {args.out}")
        run(args)


if __name__ == "__main__":
    main()
