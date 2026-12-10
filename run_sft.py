#!/usr/bin/env python3
"""Supervised fine-tuning of a pretrained causal LM on real+synthetic mixes.

Same paired experimental design as run_experiment.py (the linear baseline,
kept unchanged as the historical implementation), but the student is a
pretrained causal language model fine-tuned with SFT instead of a linear
classifier:

  - model: roneneldan/TinyStories-1M (GPT-Neo), pinned to a commit revision;
  - data contract: identical JSON as run_experiment.py
    (real_train / synthetic_train / validation / test);
  - N=160 balanced examples (80/class), synthetic shares 0/25/50/75/100%,
    five paired seeds {101,202,303,404,505}, one shared held-out test set;
  - each run loads identical pretrained weights fresh and a fresh optimizer;
    fixed epochs=3, fixed batch size and learning rate, no early stopping;
  - format: instruction prompt -> single-token answer ' negative' (label 0)
    or ' positive' (label 1); SFT loss is full-vocab cross-entropy applied
    ONLY at the answer position, computed by applying the LM head to the
    last non-pad hidden states only (no per-token logits materialization);
  - fixed right padding to a fixed max length; test accuracy compares the
    probabilities of the two answer token ids.

Outputs (in --out dir): results.csv, summary.json, leakage.json,
results.png -- same schema spirit as the baseline.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import run_experiment as base

# --- Fixed experimental design (identical to the linear baseline) ---
N_DEFAULT = 160
PCTS_DEFAULT = [0, 25, 50, 75, 100]
SEEDS_DEFAULT = base.SEEDS  # [101, 202, 303, 404, 505]

# --- Fixed model / training hyperparameters (never tuned on held-out) ---
MODEL_ID = "roneneldan/TinyStories-1M"
MODEL_REVISION = "77f1b168e219585646439073245fe87e56b3023e"
EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
MAX_LEN = 64               # fixed max length; right padding to this length
DEVICE_DEFAULT = "auto"    # cuda if available, else cpu

ANSWER_TEXT = {0: " negative", 1: " positive"}
PROMPT_PREFIX = ("Classify the sentiment of this movie review as positive "
                 "or negative.\nReview: ")
PROMPT_SUFFIX = "\nSentiment:"
PROMPT_TEMPLATE = "{text}".join([PROMPT_PREFIX, PROMPT_SUFFIX])


def make_prompt(text):
    return PROMPT_PREFIX + text + PROMPT_SUFFIX


def parse_seeds(raw):
    try:
        seeds = [int(x) for x in raw.split(",") if x.strip() != ""]
    except ValueError:
        raise SystemExit("--seeds must be comma-separated integers")
    if not seeds:
        raise SystemExit("--seeds must list at least one seed")
    return seeds


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to input JSON")
    ap.add_argument("--out", default="./sft_results", help="output directory")
    ap.add_argument("--model", default=MODEL_ID,
                    help=f"HF model id (default {MODEL_ID})")
    ap.add_argument("--revision", default=MODEL_REVISION,
                    help=f"pinned commit revision (default {MODEL_REVISION})")
    ap.add_argument("--device", default=DEVICE_DEFAULT,
                    help="'auto' (cuda if available else cpu), 'cpu' or 'cuda'")
    ap.add_argument("--n", type=int, default=N_DEFAULT,
                    help="total train size; multiple of 8 (default 160 -> 80/class)")
    ap.add_argument("--synthetic-percentages", default=",".join(map(str, PCTS_DEFAULT)),
                    help="comma-separated synthetic shares, e.g. 0,25,50,75,100")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS_DEFAULT)),
                    help="comma-separated paired seeds (default 101,202,303,404,505)")
    args = ap.parse_args(argv)

    if args.n % 8 != 0 or args.n < 8:
        raise SystemExit("--n must be a multiple of 8 and >= 8")
    try:
        pcts = [int(x) for x in args.synthetic_percentages.split(",") if x.strip() != ""]
    except ValueError:
        raise SystemExit("--synthetic-percentages must be comma-separated integers")
    if not pcts or any(p < 0 or p > 100 for p in pcts):
        raise SystemExit("--synthetic-percentages must be integers in [0, 100]")
    args.pcts = sorted(set(pcts))
    if 0 not in args.pcts:
        args.pcts = sorted([0] + args.pcts)
        print("note: added 0% baseline for paired differences", file=sys.stderr)
    args.seeds = list(dict.fromkeys(parse_seeds(args.seeds)))  # unique, ordered
    args.n_per_class = args.n // 2
    for p in args.pcts:
        if (p * args.n_per_class) % 100 != 0:
            raise SystemExit(
                f"synthetic share {p}% does not give an integer per-class quota "
                f"for N={args.n}; choose N so all quotas are exact")
    args.synth_quotas = {p: (p * args.n_per_class) // 100 for p in args.pcts}
    return args


# --------------------------------------------------------------------------
# Torch-dependent parts (imported lazily so data validation/tests run without
# torch installed).
# --------------------------------------------------------------------------

def _deps():
    import torch
    import transformers
    return torch, transformers


def resolve_device(name):
    torch, _ = _deps()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_tokenizer(model_id, revision):
    _, transformers = _deps()
    tok = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def resolve_answer_ids(tok):
    """Each answer string must be exactly one GPT-2 BPE token."""
    ids = {}
    for label, text in ANSWER_TEXT.items():
        enc = tok.encode(text, add_special_tokens=False)
        if len(enc) != 1:
            raise SystemExit(
                f"answer {text!r} tokenizes to {len(enc)} tokens {enc}; "
                "expected a single GPT-2 token")
        ids[label] = enc[0]
    # Boundary check: the answer token must stay single after the prompt tail.
    tail = make_prompt("x")
    for label, text in ANSWER_TEXT.items():
        enc = tok.encode(tail + text, add_special_tokens=False)
        if enc[-1] != ids[label] or len(enc) != len(tok.encode(tail, add_special_tokens=False)) + 1:
            raise SystemExit(
                f"answer {text!r} does not stay a single token after the prompt")
    if ids[0] == ids[1]:
        raise SystemExit("answer token ids for labels 0 and 1 are identical")
    return ids


def encode_example(tok, text, max_len=MAX_LEN):
    """Token ids for the instruction prompt.

    If the prompt exceeds max_len, only the review text is shortened --
    the instruction prefix and the 'Sentiment:' suffix are always kept
    intact. The longest character prefix of the review that still fits is
    found by binary search, so the head of the review is preserved.
    """
    ids = list(tok.encode(make_prompt(text), add_special_tokens=False))
    if len(ids) <= max_len:
        return ids
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        n = len(tok.encode(make_prompt(text[:mid]),
                           add_special_tokens=False))
        if n <= max_len:
            lo = mid
        else:
            hi = mid - 1
    return list(tok.encode(make_prompt(text[:lo]), add_special_tokens=False))


def attention_mask(lengths, max_len, device):
    torch, _ = _deps()
    return (torch.arange(max_len, device=device).unsqueeze(0)
            < lengths.to(device).unsqueeze(1)).long()


def collate(ids_batch, pad_id, max_len=MAX_LEN):
    """Right-pad to the fixed max_len; return (input_ids, lengths)."""
    torch, _ = _deps()
    input_ids = torch.full((len(ids_batch), max_len), pad_id, dtype=torch.long)
    lengths = torch.empty(len(ids_batch), dtype=torch.long)
    for i, ids in enumerate(ids_batch):
        n = min(len(ids), max_len)
        input_ids[i, :n] = torch.as_tensor(ids[-n:], dtype=torch.long)
        lengths[i] = n
    return input_ids, lengths


def param_fingerprint(model):
    """sha256 over all parameter tensors (name + raw bytes), sorted."""
    h = hashlib.sha256()
    sd = model.state_dict()
    for name in sorted(sd):
        t = sd[name].detach().cpu().contiguous()
        h.update(name.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def load_model(model_id, revision, device):
    torch, transformers = _deps()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision)
    archs = list(getattr(model.config, "architectures", []) or [])
    if not any("GPTNeo" in a for a in archs):
        raise SystemExit(
            f"expected a GPT-Neo causal LM, got architectures={archs}")
    model.to(device)
    model.config.use_cache = False  # train/eval only need one forward pass
    return model


def answer_logits(model, input_ids, lengths, device):
    """Full-vocab logits [B, V] at each sequence's last non-pad position.

    Applies the LM head only to the gathered last hidden states, which is
    mathematically identical to lm_head(hidden_states)[..., last, :] but
    avoids materializing [B, L, V] logits. An explicit attention mask marks
    the right padding; causal attention already protects earlier positions.
    """
    torch, _ = _deps()
    mask = attention_mask(lengths, input_ids.size(1), device)
    hidden = model.transformer(
        input_ids=input_ids, attention_mask=mask,
        use_cache=False).last_hidden_state
    rows = torch.arange(hidden.size(0), device=device)
    idx = (lengths - 1).to(device)
    last = hidden[rows, idx]
    return model.lm_head(last)


def encode_split(tok, examples):
    """Pre-encode prompt token ids for one split."""
    return [encode_example(tok, t) for t in examples["text"]]


def answer_loss(model, ids_list, targets, pad_id, device):
    """Mean full-vocab cross-entropy on the answer token over a split."""
    torch, _ = _deps()
    total, n = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(ids_list), BATCH_SIZE):
            chunk = ids_list[i:i + BATCH_SIZE]
            input_ids, lengths = collate(chunk, pad_id)
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            logits = answer_logits(model, input_ids, lengths, device)
            tgt = torch.as_tensor(targets[i:i + BATCH_SIZE],
                                  dtype=torch.long, device=device)
            total += float(torch.nn.functional.cross_entropy(
                logits.float(), tgt, reduction="sum"))
            n += len(chunk)
    return total / n if n else float("nan")


def predict_labels(model, ids_list, answer_ids, pad_id, device):
    """Predict 0/1 by comparing probabilities of the two answer token ids."""
    torch, _ = _deps()
    neg_id, pos_id = answer_ids[0], answer_ids[1]
    preds = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(ids_list), BATCH_SIZE):
            chunk = ids_list[i:i + BATCH_SIZE]
            input_ids, lengths = collate(chunk, pad_id)
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            logits = answer_logits(model, input_ids, lengths, device)
            probs = torch.softmax(logits.float(), dim=-1)
            p_neg = probs[:, neg_id]
            p_pos = probs[:, pos_id]
            preds.extend((p_pos > p_neg).long().cpu().tolist())
    return preds


def train_run(model, ids_list, targets, pad_id, seed, device):
    """Fixed-epoch SFT: fresh AdamW, seeded shuffle, answer-only CE."""
    torch, _ = _deps()
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY)
    input_ids, lengths = collate(ids_list, pad_id)
    targets_t = torch.as_tensor(targets, dtype=torch.long)
    n = len(ids_list)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        order = torch.randperm(n, generator=gen).tolist()
        model.train()
        for i in range(0, n, BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            logits = answer_logits(
                model, input_ids[idx].to(device), lengths[idx].to(device), device)
            loss = torch.nn.functional.cross_entropy(
                logits.float(), targets_t[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()


def main():
    args = parse_args()
    seeds = args.seeds

    data = base.load_examples(args.data)
    pools = {
        "real": base.split_by_class(data["real_train"]),
        "synth": base.split_by_class(data["synthetic_train"]),
    }
    val, test = data["validation"], data["test"]

    # Same fail-fast validation as the linear baseline.
    for key in ("real_train", "synthetic_train", "validation", "test"):
        base.validate_pool(key, data[key])
    for source in base.SOURCES:
        for c in base.CLASSES:
            name = f"{source}_train label={c}"
            need = (args.n_per_class - min(args.synth_quotas.values())) \
                if source == "real" else max(args.synth_quotas.values())
            pool = pools[source][c]
            if len(pool) < need:
                raise SystemExit(
                    f"insufficient pool '{name}': {len(pool)} examples, need {need}")
    base.check_disjoint("real_train", data["real_train"]["text"],
                        "synthetic_train", data["synthetic_train"]["text"])
    train_texts_all = (data["real_train"]["text"]
                       + data["synthetic_train"]["text"])
    base.check_disjoint("train pools", train_texts_all, "validation", val["text"])
    base.check_disjoint("train pools", train_texts_all, "test", test["text"])
    base.check_disjoint("validation", val["text"], "test", test["text"])
    if min(np.bincount(val["label"], minlength=2)) == 0 or \
            min(np.bincount(test["label"], minlength=2)) == 0:
        raise SystemExit("validation and test must contain both classes")

    torch, transformers = _deps()
    device = resolve_device(args.device)
    tok = load_tokenizer(args.model, args.revision)
    answer_ids = resolve_answer_ids(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-encode validation and test once (shared across all runs).
    val_ids = encode_split(tok, val)
    val_targets = [answer_ids[int(y)] for y in val["label"]]
    test_ids = encode_split(tok, test)
    test_labels = [int(y) for y in test["label"]]

    perms_by_seed = {s: base.precompute_permutations(pools, s) for s in seeds}

    rows, audits = [], []
    pretrain_hash = None
    for pct in args.pcts:
        synth_per_class = args.synth_quotas[pct]
        for seed in seeds:
            texts, labels = base.build_training_set(
                pools, perms_by_seed[seed], args.n_per_class, synth_per_class)
            leak = base.leakage_audit(texts, val["text"], test["text"])
            audits.append({"synthetic_pct": pct, "seed": seed,
                           "n_synth": synth_per_class * 2, **leak})

            train_ids = encode_split(tok, {"text": texts})
            train_targets = [answer_ids[int(y)] for y in labels]

            torch.manual_seed(seed)  # deterministic init/shuffle per run
            model = load_model(args.model, args.revision, device)
            archs = list(getattr(model.config, "architectures", []) or [])
            n_params = sum(p.numel() for p in model.parameters())
            fp_pre = param_fingerprint(model)
            if pretrain_hash is None:
                pretrain_hash = fp_pre
            elif fp_pre != pretrain_hash:
                raise SystemExit(
                    f"pretrain start hash mismatch for pct={pct} seed={seed}: "
                    f"{fp_pre} != {pretrain_hash}")

            train_run(model, train_ids, train_targets, pad_id, seed, device)
            fp_post = param_fingerprint(model)
            if fp_post == fp_pre:
                raise SystemExit(
                    f"parameters did not change during training "
                    f"(pct={pct} seed={seed})")

            val_loss = answer_loss(model, val_ids, val_targets, pad_id, device)
            train_loss = answer_loss(model, train_ids, train_targets,
                                     pad_id, device)
            preds = predict_labels(model, test_ids, answer_ids, pad_id, device)
            test_acc = float(np.mean([int(p == y) for p, y in
                                      zip(preds, test_labels)]))

            rows.append({"synthetic_pct": pct, "seed": seed,
                         "n_train": len(texts),
                         "n_synth": synth_per_class * 2,
                         "val_loss": val_loss,
                         "test_accuracy": test_acc,
                         "train_loss": train_loss})
            print(f"pct={pct:>3}% seed={seed}: val_loss={val_loss:.4f} "
                  f"test_acc={test_acc:.4f} train_loss={train_loss:.4f}",
                  flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # results.csv
    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # summary.json
    by_pct = {}
    for r in rows:
        by_pct.setdefault(r["synthetic_pct"], []).append(r)
    metric_names = ["train_loss", "val_loss", "test_accuracy"]
    baseline = {r["seed"]: r for r in by_pct.get(0, [])}
    summary = {
        "config": {
            "n": args.n,
            "n_per_class": args.n_per_class,
            "synthetic_percentages": args.pcts,
            "synthetic_quotas_per_class": {str(p): args.synth_quotas[p]
                                           for p in args.pcts},
            "seeds": seeds,
            "paired_design": "same seeds and nested samples across all "
                             "percentages; identical real validation/test; "
                             "one independent permutation per (source, class) "
                             "pool per seed; fresh pretrained weights and "
                             "fresh optimizer per run",
        },
        "model": {
            "model_id": args.model,
            "revision": args.revision,
            "canonical_model_id": MODEL_ID,
            "canonical_revision": MODEL_REVISION,
            "checkpoint_fingerprint_sha256": pretrain_hash,
            "architectures": archs,
            "num_parameters": n_params,
            "weights_identical_across_runs": True,
            "parameters_changed_each_run": True,
            "versions": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "numpy": np.__version__,
            },
            "device": str(device),
        },
        "hyperparams": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "optimizer": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "max_len": MAX_LEN,
            "padding": "right",
            "pad_token_id": pad_id,
            "loss": "full-vocab cross-entropy on the answer token only "
                    "(LM head applied to last non-pad hidden states)",
            "early_stopping": False,
            "prompt_template": PROMPT_TEMPLATE,
            "answer_tokens": {str(k): v for k, v in ANSWER_TEXT.items()},
            "answer_token_ids": {str(k): v for k, v in answer_ids.items()},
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
            entry["metrics"][m] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
        if pct != 0 and baseline:
            diffs = {}
            for m in metric_names:
                pairs = [(r[m], baseline[r["seed"]][m]) for r in cond_rows
                         if r["seed"] in baseline]
                if pairs:
                    d = np.array([a - b for a, b in pairs])
                    diffs[m] = {
                        "mean_diff": float(d.mean()),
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
    print(f"\nwrote {csv_path}, {out_dir/'summary.json'}, "
          f"{out_dir/'results.png'}, {out_dir/'leakage.json'}")


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pcts = sorted(int(k) for k in summary["conditions"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric, title in [
        (axes[0], "test_accuracy", "Test accuracy"),
        (axes[1], "val_loss", "Validation answer-token CE"),
    ]:
        xs, means, stds = [], [], []
        for p in pcts:
            mm = summary["conditions"][str(p)]["metrics"][metric]
            xs.append(p); means.append(mm["mean"]); stds.append(mm["std"])
        ax.errorbar(xs, means, yerr=stds, marker="o", capsize=4)
        ax.set_xlabel("synthetic share (%)")
        ax.set_title(title)
        ax.set_xticks(xs)
    fig.suptitle("SFT real vs. synthetic training mix "
                 "(TinyStories-1M, mean +/- std over paired seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
