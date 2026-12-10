"""Device setup, causal LM loading and answer-only likelihood."""
import hashlib
import random
import re
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.nn import functional as F

QWEN = "Qwen/Qwen2.5-0.5B"
QWEN_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
PROMPT = (
    "Classify the sentiment of this movie review as positive or negative."
    "\nReview: {text}\nSentiment:"
)
IGNORE = -100


@dataclass(frozen=True)
class Config:
    model: str = QWEN
    revision: str = QWEN_REVISION
    tokenizer: str | None = None
    tokenizer_revision: str | None = None
    mode: str = "lora"
    epochs: int = 3
    micro_batch: int = 8
    effective_batch: int = 16
    eval_batch: int = 16
    lr: float = 0.0008
    warmup_ratio: float = 0.10
    weight_decay: float = 0.01
    scheduler: str = "cosine"
    clip: float = 1.0
    rank: int = 8
    lora_dropout: float = 0.0
    max_length: int = 64
    padding: str = "fixed"
    precision: str = "auto"
    gradient_checkpointing: bool = False
    eval_every: int = 0
    answer_negative: str = " negative"
    answer_positive: str = " positive"
    append_eos: bool = False

    def __post_init__(self):
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("model revision must be a full Hugging Face commit SHA")
        if self.tokenizer and not re.fullmatch(r"[0-9a-f]{40}", self.tokenizer_revision or ""):
            raise ValueError("an external tokenizer requires its own commit SHA")
        if min(self.epochs, self.micro_batch, self.effective_batch, self.eval_batch,
               self.max_length, self.rank) <= 0 or self.effective_batch % self.micro_batch:
            raise ValueError("batch sizes must be positive and micro_batch must divide effective_batch")
        if (not all(np.isfinite(v) for v in (self.lr, self.warmup_ratio, self.weight_decay,
                                             self.clip, self.lora_dropout))
                or not 0 <= self.warmup_ratio < 1 or not 0 <= self.lora_dropout < 1
                or min(self.lr, self.clip) <= 0 or self.weight_decay < 0 or self.eval_every < 0):
            raise ValueError("invalid learning rate, warmup, weight decay, clipping, dropout or eval interval")
        for field, choices in {
            "mode": {"lora", "full"}, "scheduler": {"cosine", "linear", "constant"},
            "padding": {"fixed", "dynamic"}, "precision": {"auto", "fp32", "bf16", "fp16"},
        }.items():
            if getattr(self, field) not in choices:
                raise ValueError(f"invalid {field}; expected one of {sorted(choices)}")

    def as_dict(self):
        return asdict(self)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple MPS was requested but is unavailable")
    return torch.device(name)


def resolve_dtype(precision, device):
    if precision == "auto":
        if device.type == "cuda":
            precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        elif device.type == "mps":
            try:
                sample = torch.ones((2, 2), device=device, dtype=torch.bfloat16)
                precision = "bf16" if (sample @ sample).dtype == torch.bfloat16 else "fp32"
            except RuntimeError:
                precision = "fp32"
        else:
            precision = "fp32"
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("FP16 training with scaling is supported on CUDA only")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("CUDA BF16 is unavailable")
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


def autocast(device, dtype):
    if dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device.type, dtype=dtype)


def fingerprint(parameters):
    digest = hashlib.sha256()
    for name, parameter in sorted(parameters):
        data = parameter.detach().contiguous().cpu()
        digest.update(f"{name}:{list(data.shape)}:{data.dtype}\n".encode())
        digest.update(memoryview(data.reshape(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def load_tokenizer(config, local_model=None, local_tokenizer=None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        local_tokenizer or config.tokenizer or local_model or config.model,
        revision=config.tokenizer_revision or config.revision, trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer must supply either a PAD or an EOS token")
    return tokenizer


def load_model(config, device, dtype, local_model=None, zero_shot=False):
    from transformers import AutoModelForCausalLM

    # Keep FP32 master weights for full FT and FP16 LoRA. With BF16 LoRA the
    # frozen base can reside in BF16 while PEFT keeps trainable adapters in FP32.
    weights_dtype = dtype if dtype == torch.bfloat16 and (
        config.mode == "lora" or zero_shot
    ) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        local_model or config.model, revision=config.revision,
        dtype=weights_dtype, trust_remote_code=False,
    )
    model.config.use_cache = False
    base_hash = fingerprint(model.named_parameters())
    if not zero_shot and config.mode == "lora":
        from peft import LoraConfig, TaskType, get_peft_model

        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=config.rank, lora_alpha=config.rank * 2,
            lora_dropout=config.lora_dropout, target_modules="all-linear", bias="none",
        ))
    if config.gradient_checkpointing and not zero_shot:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(device), base_hash


class Encoder:
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.max_length = config.max_length
        self.pad = tokenizer.pad_token_id
        self.answer_text = (config.answer_negative, config.answer_positive)
        self.answers = [self.tokens(text) for text in self.answer_text]
        if config.append_eos:
            if tokenizer.eos_token_id is None:
                raise ValueError("requested EOS but tokenizer has no EOS token")
            self.answers = [ids + [tokenizer.eos_token_id] for ids in self.answers]
        shorter, longer = sorted(self.answers, key=len)
        if not shorter or longer[:len(shorter)] == shorter:
            raise ValueError("class continuations must be nonempty and prefix-free")
        self.prompt_budget = self.max_length - len(longer)

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode(self, text):
        max_chars = len(text)
        while True:
            prompt = PROMPT.format(text=text[:max_chars])
            ids = self.tokens(prompt)
            if len(ids) <= self.prompt_budget:
                break
            if not max_chars:
                raise ValueError("max_length cannot fit the instruction and answer")
            max_chars = max(0, max_chars - max(1, max_chars * (len(ids) - self.prompt_budget) // len(ids)))
        for answer, tokens in zip(self.answer_text, self.answers):
            if self.tokens(prompt + answer) != ids + tokens[:len(self.tokens(answer))]:
                raise ValueError("answer tokenization crosses the prompt boundary")
        return ids, max_chars < len(text)

    def example(self, prompt, label):
        answer = self.answers[label]
        return prompt + answer, [IGNORE] * len(prompt) + answer

    def collate(self, examples, fixed=False):
        length = self.max_length if fixed else max(len(ids) for ids, _ in examples)
        input_ids = torch.full((len(examples), length), self.pad, dtype=torch.long)
        labels = torch.full_like(input_ids, IGNORE)
        attention = torch.zeros_like(input_ids)
        for row, (ids, target) in enumerate(examples):
            input_ids[row, :len(ids)] = torch.tensor(ids)
            labels[row, :len(ids)] = torch.tensor(target)
            attention[row, :len(ids)] = 1
        return input_ids, attention, labels


def selected_logits(model, ids, attention, rows, positions):
    """Project only the causal positions needed by the loss.

    Uses the Transformers backbone/output-embedding interfaces for standard
    linear-head LMs. Other models use their public causal LM forward, including
    custom logit postprocessing and models with no separately exposed backbone.
    """
    lm = model.get_base_model() if hasattr(model, "peft_config") else model
    head = lm.get_output_embeddings()
    backbone = lm.base_model
    standard_head = lm.config.model_type in {"qwen2", "gpt_neo", "gpt2", "llama", "mistral"}
    if standard_head and backbone is not lm and head is not None:
        hidden = backbone(input_ids=ids, attention_mask=attention,
                          use_cache=False, return_dict=True).last_hidden_state
        return head(hidden[rows, positions])
    logits = model(input_ids=ids, attention_mask=attention, use_cache=False,
                   return_dict=True).logits
    return logits[rows, positions]


def answer_nll(model, ids, attention, labels, device, dtype):
    # labels[t] is scored by logits[t-1], including the first answer token.
    # Build indices on CPU to avoid a device synchronization for nonzero.
    rows, positions = torch.where(labels[:, 1:] != IGNORE)
    targets = labels[rows, positions + 1].to(device)
    rows, positions = rows.to(device), positions.to(device)
    with autocast(device, dtype):
        logits = selected_logits(model, ids.to(device), attention.to(device), rows, positions)
    losses = F.cross_entropy(logits.float(), targets, reduction="none")
    return losses, rows
