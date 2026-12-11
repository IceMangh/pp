"""Training, monitoring and teacher-forced classification."""
import json
import math
import resource
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from .model import IGNORE, answer_nll, autocast, fingerprint, selected_logits


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(".partial-" + path.name)
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append_json(path, row):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def encoded_split(encoder, split):
    rows = []
    for text, label in zip(split["text"], split["label"]):
        prompt, truncated = encoder.encode(text)
        rows.append((text, int(label), prompt, truncated))
    return rows


def classify_metrics(labels, probabilities, predictions, classification_nll):
    labels = np.asarray(labels)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "macro_precision": float(precision_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if len(set(labels)) == 2 else None,
        "classification_log_loss": float(np.mean(classification_nll)),
        "confusion_matrix": matrix.tolist(),
        "prediction_counts": matrix.sum(axis=0).tolist(),
        "class_counts": matrix.sum(axis=1).tolist(),
        "majority_accuracy": float(matrix.sum(axis=1).max() / len(labels)),
    }


@torch.no_grad()
def evaluate(model, encoder, data, batch_size, device, dtype):
    model.eval()
    predictions = []
    target_tokens = 0
    gold_nll_sum = 0.0
    binary_losses = []
    for start in range(0, len(data), batch_size):
        batch = data[start:start + batch_size]
        if all(len(answer) == 1 for answer in encoder.answers):
            # Both verbalizers share exactly the same context.
            ids, attention, _ = encoder.collate([encoder.example(row[2], 0) for row in batch])
            rows = torch.arange(len(batch), device=device)
            positions = torch.tensor([len(row[2]) - 1 for row in batch], device=device)
            with autocast(device, dtype):
                logits = selected_logits(model, ids.to(device), attention.to(device), rows, positions)
            logits = logits.float()
            candidates = [answer[0] for answer in encoder.answers]
            scores = logits[:, candidates] - logits.logsumexp(dim=-1, keepdim=True)
        else:
            sequences = [encoder.example(row[2], label) for row in batch for label in (0, 1)]
            losses, rows = answer_nll(model, *encoder.collate(sequences), device, dtype)
            # Use CPU reduction for deterministic accumulation of variable-length answers.
            scores = -torch.zeros(len(sequences)).index_add_(0, rows.cpu(), losses.cpu()).view(-1, 2)
        scores = scores.cpu()
        if not torch.isfinite(scores).all():
            raise FloatingPointError("non-finite evaluation answer score")
        binary_log_probs = scores.log_softmax(dim=1)
        class_predictions = scores.argmax(dim=1).tolist()
        for i, (text, label, _, truncated) in enumerate(batch):
            gold_nll_sum -= float(scores[i, label])
            target_tokens += len(encoder.answers[label])
            binary_losses.append(-float(binary_log_probs[i, label]))
            predictions.append({
                "index": start + i, "text": text, "label": label, "prediction": class_predictions[i],
                "positive_probability": float(binary_log_probs[i, 1].exp()),
                "negative_answer_logprob": float(scores[i, 0]),
                "positive_answer_logprob": float(scores[i, 1]), "truncated": truncated,
            })
    metrics = classify_metrics(
        [row["label"] for row in predictions],
        [row["positive_probability"] for row in predictions],
        [row["prediction"] for row in predictions], binary_losses,
    )
    metrics.update(lm_loss=gold_nll_sum / target_tokens, target_tokens=target_tokens,
                   truncated_examples=sum(row["truncated"] for row in predictions))
    return metrics, predictions


def updates_and_warmup(n, config):
    updates = math.ceil(n / config.effective_batch) * config.epochs
    warmup = min(updates - 1, math.ceil(updates * config.warmup_ratio))
    return updates, warmup


def lr_multiplier(step, updates, warmup, schedule):
    # step is zero-based and the multiplier applies to the upcoming update.
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    progress = (step - warmup) / max(1, updates - warmup - 1)
    # Keep a positive LR on every actual update, including a two-step smoke test.
    factor = 1 - progress if schedule == "linear" else (1 + math.cos(math.pi * progress)) / 2
    return 0.05 + 0.95 * factor


def memory_sample(device):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sample = {"process_peak_rss_bytes": int(rss if sys.platform == "darwin" else rss * 1024)}
    if device.type == "cuda":
        sample["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
        sample["cuda_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
    if device.type == "mps":
        sample["mps_step_allocated_bytes"] = int(torch.mps.current_allocated_memory())
        sample["mps_step_driver_bytes"] = int(torch.mps.driver_allocated_memory())
    return sample


def train(model, tokenizer, encoder, training_data, validation, config, seed, device, dtype,
          out, save_checkpoint=True):
    named_trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    parameters = [p for _, p in named_trainable]
    decay = [p for p in parameters if p.ndim > 1]
    no_decay = [p for p in parameters if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=config.lr,
    )
    updates, warmup = updates_and_warmup(len(training_data), config)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(min(step, updates - 1), updates, warmup, config.scheduler)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
    order_rng = torch.Generator().manual_seed(seed)
    examples = [encoder.example(row[2], row[1]) for row in training_data]
    before = fingerprint(named_trainable)
    counters = Counter()
    step = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    memory = memory_sample(device)
    training_seconds = 0.0
    for epoch in range(1, config.epochs + 1):
        order = torch.randperm(len(examples), generator=order_rng).tolist()
        for offset in range(0, len(order), config.effective_batch):
            begin = time.perf_counter()
            model.train()
            group = [examples[index] for index in order[offset:offset + config.effective_batch]]
            target_count = sum(sum(label != IGNORE for label in labels) for _, labels in group)
            optimizer.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device)
            populated = padded = 0
            for i in range(0, len(group), config.micro_batch):
                inputs, mask, labels = encoder.collate(
                    group[i:i + config.micro_batch], fixed=config.padding == "fixed",
                )
                losses, _ = answer_nll(model, inputs, mask, labels, device, dtype)
                summed = losses.sum()
                scaler.scale(summed / target_count).backward()
                step_loss += summed.detach()
                populated += int(mask.sum())
                padded += inputs.numel()
            value = float(step_loss)
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite loss before optimizer step {step + 1}")
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(parameters, config.clip, error_if_nonfinite=True))
            lr = optimizer.param_groups[0]["lr"]
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            training_seconds += time.perf_counter() - begin
            counters.update(input_tokens=populated, padded_positions=padded, target_tokens=target_count)
            current_memory = memory_sample(device)
            for key, used in current_memory.items():
                memory[key] = max(memory.get(key, 0), used)
            row = {
                "step": step, "epoch": epoch, "train_lm_loss": value / target_count,
                "learning_rate": lr, "gradient_norm_before_clip": grad_norm,
                "input_tokens": populated, "padded_positions": padded,
                "target_tokens": target_count, "seconds": training_seconds,
                "memory": current_memory,
            }
            append_json(out / "steps.jsonl", row)
            validation_due = (
                step == updates or offset + config.effective_batch >= len(order)
                or (config.eval_every and step % config.eval_every == 0)
            )
            if validation_due:
                val_metrics, val_predictions = evaluate(
                    model, encoder, validation, config.eval_batch, device, dtype,
                )
                append_json(out / "validation.jsonl", {"step": step, "epoch": epoch, **val_metrics})
                print(f"{out.name} step={step}/{updates} loss={row['train_lm_loss']:.4f} "
                      f"val_loss={val_metrics['lm_loss']:.4f} val_acc={val_metrics['accuracy']:.3f}",
                      flush=True)
    if step != updates or scheduler.last_epoch != updates:
        raise RuntimeError("optimizer and scheduler update counts do not match the training budget")
    after = fingerprint(named_trainable)
    if before == after:
        raise RuntimeError("trainable parameters did not change")
    train_metrics, train_predictions = evaluate(model, encoder, training_data, config.eval_batch, device, dtype)
    if save_checkpoint:
        checkpoint = out / "checkpoint"
        if hasattr(model, "peft_config"):
            for adapter in model.peft_config.values():
                adapter.base_model_name_or_path = config.model
                adapter.revision = config.revision
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        # Save inference weights plus optimizer and scheduler state for inspection.
        torch.save({"step": step, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()},
                   checkpoint / "optimizer.pt")
    return {
        "optimizer_steps": step, "planned_optimizer_steps": updates,
        "scheduler_steps": scheduler.last_epoch, "warmup_steps": warmup,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_hash_before": before, "trainable_hash_after": after,
        "training_seconds": training_seconds, **counters, "memory": memory,
        "train": train_metrics, "validation": val_metrics,
    }, train_predictions, val_predictions
