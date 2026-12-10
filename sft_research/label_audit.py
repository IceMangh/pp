"""Audit generated text with a separate TweetEval sentiment model."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .experiment import sha256_file
from .model import resolve_device
from .synthetic import structural_filter
from .training import write_json

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
META = re.compile(
    r"^(sure[,!. ]|certainly[,!. ]|of course[,!. ]|here(?:'s| is)|i (?:can|will) write)"
    r"|\[(?:film|movie|title|insert)[^\]]*\]",
    re.I,
)


def finish_excerpt(text):
    # Recover a complete sentence before a clipped continuation. Keep the
    # original response in the generation artifact and audit the retained text.
    if text.endswith((".", "!", "?")):
        return text
    matches = list(re.finditer(r"[.!?](?=\s|$)", text))
    return text[:matches[-1].end()] if matches else text


def format_reason(row):
    failure = structural_filter(row)
    if failure:
        return failure
    if META.search(row["text"]):
        return "meta"
    if not row["text"].endswith((".", "!", "?")):
        return "unfinished_or_unpunctuated"
    return None


def audit(draws_dir, out, device_name, local_model=None, threshold=.80, batch_size=64):
    if not 0.5 < threshold <= 1 or batch_size <= 0:
        raise ValueError("threshold must be in (0.5, 1] and batch size positive")
    torch.set_num_threads(4)
    device = resolve_device(device_name)
    model_ref = local_model or MODEL
    tokenizer = AutoTokenizer.from_pretrained(model_ref, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_ref, revision=REVISION, trust_remote_code=False,
    ).to(device).eval()
    if [model.config.id2label[i].lower() for i in range(3)] != ["negative", "neutral", "positive"]:
        raise ValueError("unexpected sentiment model label order")
    files = sorted(draws_dir.glob("batch-*.json"))
    if not files:
        raise ValueError("no generation batches found")
    out.mkdir(parents=True, exist_ok=True)
    settings = {
        "model": MODEL, "revision": REVISION, "opposite_probability_threshold": threshold,
        "backend": str(device), "batch_size": batch_size, "audit_code_sha256": sha256_file(__file__),
        "local_sha256": {
            p.name: sha256_file(p) for p in sorted(Path(local_model).iterdir()) if p.is_file()
        } if local_model else {},
        "scope": "synthetic candidates only; retains complete prefixes before clipped continuations",
        "note": "TweetEval predictions are a domain-mismatched screen, not ground truth; neutral rows retained",
    }
    cache_settings = out / "settings.json"
    if cache_settings.exists() and json.loads(cache_settings.read_text()) != settings:
        raise ValueError("cached label audit uses different settings")
    write_json(cache_settings, settings)
    scores = {}
    for file in files:
        cache = out / file.name
        file_sha = sha256_file(file)
        if cache.exists():
            cached = json.loads(cache.read_text())
            if cached["source_sha256"] != file_sha:
                raise ValueError(f"raw batch changed since scoring: {file}")
            scores.update(cached["scores"])
            continue
        raw = json.loads(file.read_text())
        rows = [{**row, "text": finish_excerpt(row["text"])} for row in raw]
        original = {row["id"]: row["text"] for row in raw}
        batch_scores = {
            str(row["id"]): {"reason": reason}
            for row in rows if (reason := format_reason(row))
        }
        eligible = [row for row in rows if str(row["id"]) not in batch_scores]
        for start in range(0, len(eligible), batch_size):
            group = eligible[start:start + batch_size]
            inputs = tokenizer([row["text"] for row in group], padding=True,
                               truncation=True, max_length=128, return_tensors="pt").to(device)
            with torch.inference_mode():
                probs = model(**inputs).logits.float().softmax(-1).cpu().tolist()
            for row, prob in zip(group, probs):
                opposite = prob[2] if row["label"] == 0 else prob[0]
                reason = "opposite_sentiment" if opposite >= threshold else None
                batch_scores[str(row["id"])] = {"reason": reason, "probabilities": prob}
                if row["text"] != original[row["id"]]:
                    batch_scores[str(row["id"])]["retained_prefix"] = row["text"]
        write_json(cache, {"source_sha256": file_sha, "scores": batch_scores})
        scores.update(batch_scores)
    reasons = Counter(entry["reason"] or "retained" for entry in scores.values())
    write_json(out / "audit.json", {
        "metadata": {**settings, "counts": dict(reasons),
                     "raw_batches_sha256": {file.name: sha256_file(file) for file in files}},
        "scores": scores,
    })
    print(f"Audited {len(scores)} candidates: {dict(reasons)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="cpu")
    parser.add_argument("--local-model")
    parser.add_argument("--threshold", type=float, default=.80)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    audit(args.draws_dir, args.out, args.device, args.local_model, args.threshold, args.batch_size)


if __name__ == "__main__":
    main()
