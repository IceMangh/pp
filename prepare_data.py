#!/usr/bin/env python3
"""Prepare SST-2 based train/validation/test pools plus a frozen synthetic pool.

Lightweight replacement for the LLM-generation pipeline: real data comes
from the official GLUE SST-2 archive (train.tsv / dev.tsv) and synthetic
examples are read from a frozen JSON file produced beforehand
(``--synthetic``). No model inference happens here.

Pipeline:
  1. Read SST-2 ``train.tsv`` and ``dev.tsv`` (GLUE format: sentence<TAB>label).
  2. Clean each pool: drop empty texts, drop conflicting labels
     (same normalized text with different labels -> drop all occurrences),
     deduplicate by normalized text keeping the first occurrence.
  3. Carve a stratified holdout out of cleaned train -> ``validation``
     (``--holdout-size``, default 2000, seed ``--seed``).
  4. Remaining train rows -> ``real_train``.
  5. Official labeled ``dev.tsv`` -> ``test``.
  6. Load the frozen synthetic JSON. Accepts either
     ``{"synthetic_train": [...], "metadata": {...}}`` or a bare list of
     ``{"text", "label"}`` objects. Items are validated (label in {0,1}),
     deduplicated and stripped of cross-pool overlaps.
  7. Few-shot seed exclusion: if the synthetic file's metadata lists the
     real-train examples used as few-shot seeds (keys inspected:
     ``fewshot_examples``, ``seed_examples``, ``seeds``, ``few_shot_seeds``;
     each may be a list of strings or of {"text": ...} objects), those
     normalized texts are removed from ``validation`` and ``real_train``
     so seed demonstrations cannot leak into held-out evaluation.
  8. Cross-pool overlap resolution with priority
     test > validation > real_train > synthetic_train.
  9. Write the JSON contract consumed by ``run_experiment.py``:
     {"real_train", "synthetic_train", "validation", "test", "metadata"}.

Usage:
    python prepare_data.py --synthetic data/synthetic_train.json \
        --output data.json
"""

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

SST2_URL = "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip"
SST2_DIR = Path("/tmp/sst2/SST-2")
SEED = 42
HOLDOUT_SIZE = 2000

FEWSHOT_META_KEYS = ("fewshot_examples", "few_shot_examples", "seed_examples",
                     "seeds", "few_shot_seeds")


def _texts_from_value(val):
    texts = []
    if isinstance(val, list):
        for el in val:
            if isinstance(el, str):
                texts.append(el)
            elif isinstance(el, dict):
                for k in ("text", "sentence", "review"):
                    if k in el:
                        texts.append(str(el[k]))
                        break
    elif isinstance(val, str):
        texts.append(val)
    return texts


def extract_fewshot_keys(meta):
    """Collect normalized texts of few-shot seed examples from metadata.

    Recognized shapes:
      - top-level lists/strings under FEWSHOT_META_KEYS;
      - ``few_shot_provenance.examples``: list of dicts with a ``sentence``
        (or ``text``) field, as produced by the frozen synthetic pool.
    """
    keys = set()
    found = {}
    for key in FEWSHOT_META_KEYS:
        texts = _texts_from_value(meta.get(key))
        for t in texts:
            n = norm_text(t)
            if n:
                keys.add(n)
        if texts:
            found[key] = len(texts)
    prov = meta.get("few_shot_provenance")
    if isinstance(prov, dict):
        texts = _texts_from_value(prov.get("examples"))
        for t in texts:
            n = norm_text(t)
            if n:
                keys.add(n)
        if texts:
            found["few_shot_provenance.examples"] = len(texts)
    return keys, found


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def word_count(s: str) -> int:
    return len(s.split())


def to_item(text: str, label: int) -> dict:
    return {"text": text.strip(), "label": int(label)}


def read_glue_tsv(path: Path):
    """Read a GLUE TSV (header 'sentence<TAB>label')."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            text = (row.get("sentence") or "").strip()
            label = (row.get("label") or "").strip()
            if not text or label in ("", "None"):
                continue  # unlabeled rows (e.g. test.tsv) are skipped
            try:
                rows.append((text, int(label)))
            except ValueError:
                continue
    return rows


SST2_REQUIRED = ("train.tsv", "dev.tsv")


def ensure_sst2(sst2_dir: Path, url: str = SST2_URL, timeout: int = 120):
    """Ensure ``sst2_dir`` contains ``train.tsv`` and ``dev.tsv``.

    ``sst2_dir`` may have any name: only the two required TSV members are
    extracted into it. The zip is downloaded only when at least one file
    is missing; an existing file is never overwritten. The download goes
    to a temporary file first and is moved into place atomically.
    """
    sst2_dir = Path(sst2_dir)
    missing = [n for n in SST2_REQUIRED if not (sst2_dir / n).is_file()]
    if missing:
        sst2_dir.mkdir(parents=True, exist_ok=True)
        zip_path = sst2_dir / "SST-2.zip"
        tmp_zip = None
        print(f"[data] downloading {url}", file=sys.stderr)
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, \
                    tempfile.NamedTemporaryFile(dir=sst2_dir, suffix=".zip",
                                                 delete=False) as f:
                tmp_zip = Path(f.name)
                shutil.copyfileobj(r, f)
            tmp_zip.replace(zip_path)
        except Exception:
            if tmp_zip is not None:
                tmp_zip.unlink(missing_ok=True)
            raise
        # Stage the download and every missing member inside a temporary
        # directory on the same filesystem, then publish the finished TSVs
        # atomically. Any failure (bad zip, CRC error, missing member,
        # SystemExit) cleans the staging dir up automatically, so no
        # half-written TSV is ever left behind.
        with tempfile.TemporaryDirectory(dir=sst2_dir) as staging:
            staging = Path(staging)
            with zipfile.ZipFile(zip_path) as z:
                members = {Path(n).name: n for n in z.namelist()}
                staged = []
                for want in missing:
                    if want not in members:
                        raise SystemExit(f"SST-2 zip has no '{want}' member")
                    tmp_path = staging / want
                    with z.open(members[want]) as src, \
                            open(tmp_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    staged.append((tmp_path, sst2_dir / want))
            for tmp_path, final in staged:
                os.replace(tmp_path, final)
    still_missing = [n for n in SST2_REQUIRED if not (sst2_dir / n).is_file()]
    if still_missing:
        raise SystemExit(f"missing SST-2 files in {sst2_dir}: {still_missing}")
    return sst2_dir


def clean_pool(rows):
    """Drop empty texts, conflicting labels (same normalized text with
    different labels -> drop all occurrences), then dedupe keeping the
    first occurrence."""
    label_map = {}
    conflicts = 0
    for text, label in rows:
        key = norm_text(text)
        if not key:
            continue
        if key in label_map and label_map[key] != label:
            conflicts += 1
            label_map[key] = None  # mark conflict
        elif key not in label_map:
            label_map[key] = label
    seen = set()
    out = []
    for text, label in rows:
        key = norm_text(text)
        if label_map.get(key) is None or key in seen:
            continue
        seen.add(key)
        out.append(to_item(text, label))
    return out, conflicts


def stratified_holdout(items, size, seed):
    """Stratified holdout by label using a fixed-seed permutation per class."""
    rng = random.Random(seed)
    by_label = {}
    for it in items:
        by_label.setdefault(it["label"], []).append(it)
    holdout, rest = [], []
    for label in sorted(by_label):
        pool = by_label[label][:]
        rng.shuffle(pool)
        take = min(size // 2, len(pool)) if len(by_label) == 2 else size
        holdout.extend(pool[:take])
        rest.extend(pool[take:])
    # If classes are imbalanced, top up holdout from the larger remainder.
    if len(holdout) < size:
        need = size - len(holdout)
        rng.shuffle(rest)
        holdout.extend(rest[:need])
        rest = rest[need:]
    rng.shuffle(holdout)
    rng.shuffle(rest)
    return rest, holdout


def strict_label(raw):
    """Strict 0/1 label: int (not bool), integral float, or "0"/"1".

    Returns the int label or None for anything else (0.5, True, "x", ...).
    """
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        label = raw
    elif isinstance(raw, float):
        if not raw.is_integer():
            return None
        label = int(raw)
    elif isinstance(raw, str):
        s = raw.strip()
        if s not in ("0", "1"):
            return None
        label = int(s)
    else:
        return None
    return label if label in (0, 1) else None


def load_synthetic(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        rows = raw.get("synthetic_train")
        meta = raw.get("metadata") or {}
        if rows is None and "text" in raw:
            rows = [raw]
            meta = {}
    else:
        rows = raw
        meta = {}
    if rows is None:
        raise SystemExit(f"{path}: no 'synthetic_train' array found")
    items = []
    bad = 0
    for row in rows:
        if not isinstance(row, dict) or "text" not in row or "label" not in row:
            bad += 1
            continue
        label = strict_label(row["label"])
        if label is None:
            bad += 1
            continue
        t = str(row["text"]).strip()
        if not t:
            bad += 1
            continue
        items.append(to_item(t, label))
    return items, meta, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", required=True,
                    help="frozen synthetic JSON ({synthetic_train, metadata} or list)")
    ap.add_argument("--output", default="/tmp/pp-practice-data.json")
    ap.add_argument("--sst2-dir", default=str(SST2_DIR),
                    help="directory with SST-2 train.tsv/dev.tsv (downloaded if absent)")
    ap.add_argument("--holdout-size", type=int, default=HOLDOUT_SIZE)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    sst2 = ensure_sst2(Path(args.sst2_dir))
    train_rows = read_glue_tsv(sst2 / "train.tsv")
    dev_rows = read_glue_tsv(sst2 / "dev.tsv")
    if not train_rows or not dev_rows:
        raise SystemExit("SST-2 TSV parsing failed: empty train or dev")

    train_clean, train_conflicts = clean_pool(train_rows)
    dev_clean, dev_conflicts = clean_pool(dev_rows)

    real_train, validation = stratified_holdout(train_clean, args.holdout_size, args.seed)
    test = dev_clean

    synth_items, synth_meta, synth_bad = load_synthetic(Path(args.synthetic))
    synth_clean, synth_conflicts = clean_pool([(it["text"], it["label"]) for it in synth_items])

    # Few-shot seed exclusion from all real pools (validation, real_train, test)
    # so seed demonstrations cannot leak into held-out evaluation.
    fewshot_keys, fewshot_found = extract_fewshot_keys(synth_meta)
    n_val_before = len(validation)
    n_test_before = len(test)
    n_real_before = len(real_train)
    validation = [it for it in validation if norm_text(it["text"]) not in fewshot_keys]
    real_train = [it for it in real_train if norm_text(it["text"]) not in fewshot_keys]
    test = [it for it in test if norm_text(it["text"]) not in fewshot_keys]

    # Cross-pool overlap resolution, priority test > validation > real_train > synthetic.
    def keys(items):
        return {norm_text(it["text"]) for it in items}

    test_keys = keys(test)
    val_keys = keys(validation) - test_keys
    real_keys = keys(real_train) - test_keys - val_keys
    validation = [it for it in validation if norm_text(it["text"]) not in test_keys]
    val_keys = keys(validation)
    real_train = [it for it in real_train if norm_text(it["text"]) not in test_keys | val_keys]
    real_keys = keys(real_train)
    cross_keys = test_keys | val_keys | real_keys
    synth_before = len(synth_clean)
    synth_clean = [it for it in synth_clean if norm_text(it["text"]) not in cross_keys]

    label_counts = {
        name: dict(Counter(it["label"] for it in items))
        for name, items in {
            "real_train": real_train,
            "synthetic_train": synth_clean,
            "validation": validation,
            "test": test,
        }.items()
    }

    real_wc = [word_count(it["text"]) for it in real_train]
    syn_wc = [word_count(it["text"]) for it in synth_clean]

    metadata = {
        "pipeline": "lightweight prepare_data.py (no LLM inference)",
        "dataset": {
            "source": "GLUE SST-2 official archive",
            "url": SST2_URL,
            "files": {"train": "train.tsv", "test": "dev.tsv (official labeled dev split)"},
            "note": "test.tsv is unlabeled and unused",
            "seed": args.seed,
        },
        "label_mapping": {"0": "negative", "1": "positive"},
        "splits": {
            "holdout_size_requested": args.holdout_size,
            "holdout_size_actual": len(validation),
            "holdout_method": "per-class seeded shuffle, stratified by label",
            "test_source": "official SST-2 dev.tsv",
        },
        "synthetic_source": {
            "file": str(args.synthetic),
            "generator_metadata": synth_meta,
            "note": "frozen pool produced externally; see its metadata for the generator",
        },
        "fewshot_seed_exclusion": {
            "meta_keys_inspected": list(FEWSHOT_META_KEYS),
            "keys_found": fewshot_found,
            "n_seed_texts": len(fewshot_keys),
            "removed_from_validation": n_val_before - len(validation),
            "removed_from_real_train": n_real_before - len(real_train),
            "removed_from_test": n_test_before - len(test),
            "note": "seed texts removed from validation/real_train/test before "
                    "cross-pool dedup; expected hits are in validation/real_train "
                    "since seeds come from the SST-2 train split",
        },
        "filters": {
            "dedup_key": "normalized text (lowercase, whitespace-collapsed)",
            "conflicting_labels": "same normalized text with different labels dropped entirely",
            "cross_pool_overlap": "priority test > validation > real_train > synthetic_train",
            "synthetic_dropped_for_overlap": synth_before - len(synth_clean),
            "synthetic_malformed_rows": synth_bad,
        },
        "counts": {
            "raw_train_rows": len(train_rows),
            "raw_dev_rows": len(dev_rows),
            "train_conflicts_dropped": train_conflicts,
            "dev_conflicts_dropped": dev_conflicts,
            "synth_conflicts_dropped": synth_conflicts,
            **{k: sum(v.values()) for k, v in label_counts.items()},
            "by_label": label_counts,
        },
        "length_stats_words": {
            "real_train": {"min": min(real_wc), "max": max(real_wc), "mean": float(sum(real_wc) / len(real_wc))},
            "synthetic_train": ({"min": min(syn_wc), "max": max(syn_wc), "mean": float(sum(syn_wc) / len(syn_wc))} if syn_wc else None),
        },
    }

    out = {
        "real_train": real_train,
        "synthetic_train": synth_clean,
        "validation": validation,
        "test": test,
        "metadata": metadata,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[done] wrote {args.output}")
    print(json.dumps({k: sum(v.values()) for k, v in label_counts.items()}, indent=2))


if __name__ == "__main__":
    main()
