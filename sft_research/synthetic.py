"""Generate a frozen SST-2-style pool, then audit and attach it to fixed splits."""
import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

TEACHER = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SYSTEM = "You write original excerpts from fictional newspaper movie reviews in English."
USER = (
    "Write exactly one original {sentiment} review excerpt for an invented {genre} film. "
    "Focus on {aspect}. Use {form} and aim for {length} words. "
    "{constraint} Output only the excerpt, without quotation marks, headings or a sentiment label. "
    "Do not mention real titles or copy any existing review."
)
GENRES = (
    "family comedy", "heist thriller", "ghost story", "historical drama", "documentary",
    "road movie", "romantic comedy", "science-fiction film", "musical", "coming-of-age drama",
    "sports film", "western", "animated feature", "detective story", "war drama", "satire",
)
ASPECTS = (
    "the lead performance", "the supporting cast", "the dialogue", "the pacing",
    "the cinematography", "the editing", "the soundtrack", "the ending", "the opening scene",
    "the portrayal of grief", "the chemistry between characters", "the comic timing",
    "the atmosphere", "the adaptation", "the structure", "the portrayal of friendship",
    "the director's choices", "the use of silence", "the production design", "the story",
)
FORMS = ("a full sentence", "a brief review fragment", "a sentence with a subordinate clause",
         "a description driven by one concrete detail", "a dry understated remark")
LENGTHS = ("4 to 8", "9 to 14", "15 to 22", "23 to 32")
CONSTRAINTS = (
    "Make the judgment clear without using the words good, bad, positive or negative.",
    "Use a natural negation such as not, never or no.",
    "Include a concession while making the overall verdict clear.",
    "Make the verdict implicit through a concrete detail.",
    "Start with an observation about the filmmaking.",
)
LABELS = ("negative", "positive")


def messages(index, seed):
    rng = random.Random(seed + index)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER.format(
            sentiment=LABELS[index % 2], genre=rng.choice(GENRES), aspect=rng.choice(ASPECTS),
            form=rng.choice(FORMS), length=rng.choice(LENGTHS), constraint=rng.choice(CONSTRAINTS),
        )},
    ]


def clean_response(raw):
    return raw.strip().strip('"“”').strip()


def generate(args):
    # The generation process never opens a dataset, including the held-out splits.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    from .experiment import sha256_file
    from .model import resolve_device, resolve_dtype, seed_everything
    from .training import write_json

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.precision, device)
    model_path = args.local_model or TEACHER
    params = {
        "do_sample": True, "temperature": args.temperature, "top_p": 1.0,
        "top_k": 50, "max_new_tokens": args.max_new_tokens, "repetition_penalty": 1.06,
        "min_new_tokens": 4, "use_cache": True,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "generation.json"
    request = {
        "teacher": TEACHER, "revision": REVISION, "seed": args.seed, "batch_size": args.batch_size,
        "device": str(device), "dtype": str(dtype), "torch": torch.__version__,
        "transformers": transformers_version, "params": params, "system_template": SYSTEM,
        "user_template": USER, "code_sha256": sha256_file(__file__),
        "local_sha256": {p.name: sha256_file(p) for p in Path(model_path).iterdir()
                         if p.is_file() and not p.name.endswith(".part")} if args.local_model else {},
        "examples_from_sst2": 0,
    }
    if manifest.exists() and json.loads(manifest.read_text()) != request:
        raise ValueError("generation settings differ from this output directory")
    write_json(manifest, request)
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_path, revision=REVISION,
                                                 dtype=dtype, trust_remote_code=False).to(device).eval()
    for offset in range(0, args.draws, args.batch_size):
        output_path = args.out / f"batch-{offset:06}.json"
        if output_path.exists():
            continue
        seed_everything(args.seed + offset)
        indices = range(offset, offset + args.batch_size)
        prompts = [tokenizer.apply_chat_template(messages(i, args.seed), tokenize=False,
                                                 add_generation_prompt=True) for i in indices]
        encoded = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            generated = model.generate(**encoded, **params, pad_token_id=tokenizer.pad_token_id)
        responses = tokenizer.batch_decode(generated[:, encoded.input_ids.shape[1]:],
                                           skip_special_tokens=True)
        write_json(output_path, [
            {"id": i, "label": i % 2, "prompt": prompt, "response": response,
             "text": clean_response(response)}
            for i, prompt, response in zip(indices, prompts, responses)
        ])
        print(f"generated {offset + args.batch_size} candidates", flush=True)


def norm(text):
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def structural_filter(row):
    text = row["text"]
    if "\n" in text or text.endswith(":") or text.startswith(("1.", "-", "Here's", "Here is")):
        return "format"
    if not 4 <= len(norm(text).split()) <= 35:
        return "length"
    if re.search(r"^(negative|positive|review|sentiment)\s*:", text, re.I):
        return "meta"
    if not text.isascii():
        # Typographic quotation and dash characters are legitimate in English.
        normalized = text.translate(str.maketrans("’‘“”—–…", "''\"\"--."))
        if not normalized.isascii():
            return "language"
    return None


def filter_candidates(candidates, reference, threshold):
    rejected, retained, seen = [], [], {norm(row["text"]) for row in reference}
    reference_labels = {}
    for row in candidates:
        reference_labels.setdefault(norm(row["text"]), set()).add(row["label"])
    for row in candidates:
        key = norm(row["text"])
        reason = structural_filter(row)
        if len(reference_labels[key]) > 1:
            reason = "conflicting_labels"
        if not reason and key in seen:
            reason = "exact_duplicate"
        if reason:
            rejected.append({"id": row["id"], "reason": reason})
            continue
        seen.add(key)
        retained.append(row)

    # Fit on candidates so vocabulary/IDF never derives from held-out examples.
    # The final real-text comparison is an exclusion-only audit after generation.
    if not retained:
        return retained, rejected
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), dtype=np.float32)
    matrix = vectorizer.fit_transform([norm(row["text"]) for row in retained])
    reference_matrix = vectorizer.transform([norm(row["text"]) for row in reference])
    closest_real = np.zeros(len(retained), dtype=np.float32)
    closest_real_indices = np.zeros(len(retained), dtype=np.int64)
    for start in range(0, len(retained), 64):
        scores = matrix[start:start + 64] @ reference_matrix.T
        if reference:
            closest_real[start:start + scores.shape[0]] = np.asarray(scores.max(axis=1).toarray()).ravel()
            closest_real_indices[start:start + scores.shape[0]] = np.asarray(scores.argmax(axis=1)).ravel()
    accepted_indices = []
    for i, row in enumerate(retained):
        if closest_real[i] >= threshold:
            match = reference[closest_real_indices[i]]
            rejected.append({"id": row["id"], "reason": "near_real", "score": float(closest_real[i]),
                             "split": match.get("split")})
            continue
        if accepted_indices:
            scores = matrix[i] @ matrix[accepted_indices].T
            if scores.nnz and float(scores.max()) >= threshold:
                match = accepted_indices[int(scores.argmax())]
                rejected.append({"id": row["id"], "reason": "near_synthetic",
                                 "score": float(scores.max()), "matched_id": retained[match]["id"]})
                continue
        accepted_indices.append(i)
    return [retained[i] for i in accepted_indices], rejected


def attach(args):
    from .experiment import sha256_file
    from .training import write_json

    frozen = json.loads(args.data.read_text())
    files = sorted(args.draws_dir.glob("batch-*.json"))
    candidates = [row for path in files for row in json.loads(path.read_text())]
    if not candidates:
        raise ValueError("no completed generation batches")
    quality = json.loads(args.quality_audit.read_text()) if args.quality_audit else None
    quality_rejections = []
    salvaged = 0
    if quality:
        batch_hashes = {file.name: sha256_file(file) for file in files}
        if quality["metadata"]["raw_batches_sha256"] != batch_hashes:
            raise ValueError("label audit must cover exactly the supplied generation batches")
        for item in candidates:
            score = quality["scores"][str(item["id"])]
            if score["reason"]:
                quality_rejections.append({"id": item["id"], "reason": score["reason"]})
            elif "retained_prefix" in score:
                item["text"] = score["retained_prefix"]
                salvaged += 1
        rejected_ids = {item["id"] for item in quality_rejections}
        candidates = [item for item in candidates if item["id"] not in rejected_ids]
    review = json.loads(args.labels.read_text()) if args.labels else {}
    if any(label not in (0, 1, None) for label in review.values()):
        raise ValueError("review labels must use 0, 1 or null for ambiguous/rejected rows")
    reference = [
        {**row, "split": split} for split in ("real_train", "validation", "test")
        for row in frozen[split]
    ]
    retained, rejected = filter_candidates(candidates, reference, args.near_threshold)
    rejected.extend(quality_rejections)
    per_class = {label: [] for label in (0, 1)}
    for row in retained:
        key = str(row["id"])
        if key in review and review[key] != row["label"]:
            rejected.append({"id": row["id"], "reason": "label_review"})
        else:
            per_class[row["label"]].append(row)
    count = min(map(len, per_class.values()))
    selected_count = min(count, args.target // 2)
    selected = sorted(per_class[0][:selected_count] + per_class[1][:selected_count], key=lambda x: x["id"])
    words = [re.findall(r"[a-z]+(?:'[a-z]+)?", row["text"].lower()) for row in selected]
    all_words = [word for line in words for word in line]
    provenance = {
        "generation": json.loads((args.draws_dir / "generation.json").read_text()),
        "raw_batches_sha256": {file.name: sha256_file(file) for file in files},
        "input_splits_sha256": sha256_file(args.data),
        "draws": len(candidates) + len(quality_rejections),
        "quality_audit": quality["metadata"] if quality else None,
        "complete_prefixes_recovered": salvaged,
        "counts_before_balance": {k: len(v) for k, v in per_class.items()},
        "rejections_by_reason": dict(Counter(row["reason"] for row in rejected)),
        "retained": len(selected), "requested": args.target,
        "near_threshold": args.near_threshold, "near_similarity": "candidate-fit TF-IDF char 3–5 cosine",
        "manual_review_items": len(review), "manual_review_sha256": sha256_file(args.labels) if args.labels else None,
        "negation_examples": sum(bool(re.search(r"\b(not|no|never|neither|without)\b|n['’]t\b", r["text"], re.I))
                                 for r in selected),
        "contrast_marker_examples": sum(bool(re.search(r"\b(although|though|but|despite|yet)\b", r["text"], re.I))
                                        for r in selected),
        "vocabulary_types": len(set(all_words)), "word_tokens": len(all_words),
        "length_percentiles": np.percentile(list(map(len, words)), [0, 25, 50, 75, 100]).tolist() if words else [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out.with_suffix(".audit.json"), {**provenance, "rejected": rejected})
    if not selected:
        raise ValueError("no balanced synthetic pool survived filtering")
    pool = [{"text": row["text"], "label": row["label"], "generation_id": row["id"]} for row in selected]
    write_json(args.out, {"synthetic_train": pool, "metadata": provenance})
    if args.prepared:
        prepare_frozen(args.data, args.out, args.prepared)
    print(f"balanced pool: {len(selected)} / {args.target} requested; draws={provenance['draws']}", flush=True)


def prepare_frozen(real_path, pool_path, out):
    """Attach an already audited pool without repeating SST-2 splitting."""
    import run_experiment as baseline

    from .experiment import sha256_file
    from .training import write_json

    data = json.loads(real_path.read_text())
    frozen = json.loads(pool_path.read_text())
    metadata = frozen["metadata"]
    if metadata["input_splits_sha256"] != sha256_file(real_path):
        raise ValueError("prepared real file does not match the synthetic pool's audited splits")
    pool = frozen["synthetic_train"]
    labels = [baseline.parse_label(row["label"], str(pool_path)) for row in pool]
    if not pool or labels.count(0) != labels.count(1):
        raise ValueError("frozen synthetic pool must contain equal nonzero class counts")
    baseline.validate_pool(str(pool_path), {"text": [row["text"] for row in pool], "label": labels})
    for key in ("real_train", "validation", "test"):
        baseline.check_disjoint("synthetic_train", [row["text"] for row in pool], key,
                                [row["text"] for row in data[key]])
    data["synthetic_train"] = pool
    data["metadata"]["original_synthetic_source"] = data["metadata"]["synthetic_source"]
    data["metadata"]["synthetic_source"] = {**metadata, "pool_file_sha256": sha256_file(pool_path)}
    data["metadata"]["counts"]["synthetic_train"] = len(pool)
    data["metadata"]["counts"]["by_label"]["synthetic_train"] = dict(Counter(labels))
    lengths = [len(row["text"].split()) for row in pool]
    data["metadata"]["length_stats_words"]["synthetic_train"] = {
        "min": min(lengths), "max": max(lengths), "mean": sum(lengths) / len(lengths),
    }
    data["metadata"]["filters"].update(
        synthetic_dropped_for_overlap=metadata["rejections_by_reason"].get("near_real", 0),
        synthetic_malformed_rows=0,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generation = sub.add_parser("generate")
    generation.add_argument("--out", type=Path, required=True)
    generation.add_argument("--local-model")
    generation.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    generation.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    generation.add_argument("--draws", type=int, default=4096)
    generation.add_argument("--batch-size", type=int, default=32)
    generation.add_argument("--max-new-tokens", type=int, default=48)
    generation.add_argument("--temperature", type=float, default=0.95)
    generation.add_argument("--seed", type=int, default=20261210)
    filtering = sub.add_parser("attach")
    filtering.add_argument("--data", type=Path, required=True)
    filtering.add_argument("--draws-dir", type=Path, required=True)
    filtering.add_argument("--out", type=Path, required=True)
    filtering.add_argument("--prepared", type=Path)
    filtering.add_argument("--labels", type=Path)
    filtering.add_argument("--quality-audit", type=Path)
    filtering.add_argument("--target", type=int, default=2000)
    filtering.add_argument("--near-threshold", type=float, default=0.85)
    mount = sub.add_parser("prepare-frozen")
    mount.add_argument("--data", type=Path, required=True)
    mount.add_argument("--pool", type=Path, required=True)
    mount.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare-frozen":
        prepare_frozen(args.data, args.pool, args.out)
    elif args.command == "generate":
        if args.draws <= 0 or args.batch_size <= 0 or args.draws % args.batch_size or args.batch_size % 2:
            parser.error("draws must be a positive multiple of an even batch size")
        generate(args)
    else:
        if args.target < 2 or args.target % 2 or not 0 < args.near_threshold <= 1:
            parser.error("target must be positive and even, near-threshold in (0, 1]")
        attach(args)


if __name__ == "__main__":
    main()
