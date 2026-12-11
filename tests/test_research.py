import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from sft_research.analysis import describe, holm, paired_stats
from sft_research.experiment import pool_design, selected_config
from sft_research.model import Config, Encoder, IGNORE, answer_nll, selected_logits
from sft_research.synthetic import filter_candidates, messages
from sft_research.training import evaluate, lr_multiplier, train, updates_and_warmup

CPU = torch.device("cpu")


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [ord(char) % 86 + 2 for char in text]


class ToyLM(nn.Module):
    def __init__(self, vocab=88):
        super().__init__()
        self.embedding = nn.Embedding(vocab, vocab)
        self.config = SimpleNamespace(model_type="toy")

    @property
    def base_model(self):
        return self

    def get_output_embeddings(self):
        return None

    def forward(self, input_ids, attention_mask, use_cache=False, return_dict=True):
        return SimpleNamespace(logits=self.embedding(input_ids))


class TestAnswerObjective(unittest.TestCase):
    def setUp(self):
        self.config = Config(max_length=170, answer_negative=" xy", answer_positive=" wxyz")
        self.encoder = Encoder(FakeTokenizer(), self.config)

    def test_dynamic_and_fixed_padding_mask_prompt_and_right_padding(self):
        first, second = [self.encoder.example(self.encoder.encode(text)[0], label)
                         for label, text in [(0, "one"), (1, "longer than one")]]
        ids, attention, labels = self.encoder.collate([first, second])
        self.assertEqual(ids.shape, (2, len(second[0])))
        self.assertEqual(attention[0].sum().item(), len(first[0]))
        self.assertEqual(labels[0].ne(IGNORE).sum().item(), 3)
        self.assertEqual(labels[1].ne(IGNORE).sum().item(), 5)
        self.assertTrue(labels[0, len(first[0]):].eq(IGNORE).all())
        self.assertTrue(ids[0, len(first[0]):].eq(self.encoder.pad).all())
        self.assertEqual(self.encoder.collate([first, second], fixed=True)[0].shape[1], 170)

    def test_shift_and_loss_match_full_tensor_with_multitoken_answers(self):
        torch.manual_seed(3)
        model = ToyLM()
        examples = [self.encoder.example([9, 8], 0), self.encoder.example([6], 1)]
        ids, attention, labels = self.encoder.collate(examples)
        losses, rows = answer_nll(model, ids, attention, labels, CPU, torch.float32)
        logits = model(ids, attention).logits
        shifted = F.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:],
                                  ignore_index=IGNORE, reduction="sum")
        self.assertEqual(rows.tolist(), [0, 0, 0, 1, 1, 1, 1, 1])
        torch.testing.assert_close(losses.sum(), shifted)
        torch.testing.assert_close(losses[0], F.cross_entropy(logits[0, 1:2], labels[0, 2:3]))
        losses.sum().backward()
        self.assertEqual(model.embedding.weight.grad[9].count_nonzero().item(), 0)
        self.assertEqual(model.embedding.weight.grad[0].count_nonzero().item(), 0)

    def test_binary_log_loss_and_lm_loss_use_separate_denominators(self):
        model = ToyLM()
        model.embedding.weight.data.zero_()
        rows = [("a", 0, [9], False), ("b", 1, [6, 7], False)]
        metrics, predictions = evaluate(model, self.encoder, rows, 2, CPU, torch.float32)
        self.assertAlmostEqual(metrics["lm_loss"], torch.log(torch.tensor(88.)).item(), places=5)
        sequence_scores = torch.tensor([-3., -5.]) * torch.log(torch.tensor(88.))
        expected = sequence_scores.softmax(0)[1].item()
        self.assertAlmostEqual(predictions[0]["positive_probability"], expected, places=7)
        self.assertGreater(metrics["classification_log_loss"], 0)
        self.assertEqual(metrics["target_tokens"], 8)

    def test_causal_backbone_projection_matches_builtin_hf_logits(self):
        from transformers import GPT2Config, GPT2LMHeadModel, Qwen2Config, Qwen2ForCausalLM

        models = [
            GPT2LMHeadModel(GPT2Config(vocab_size=88, n_layer=1, n_head=2, n_embd=16)),
            Qwen2ForCausalLM(Qwen2Config(vocab_size=88, num_hidden_layers=1,
                                       num_attention_heads=2, num_key_value_heads=1,
                                       hidden_size=16, intermediate_size=32)),
        ]
        ids = torch.tensor([[3, 2, 1], [10, 11, 0]])
        attention = torch.tensor([[1, 1, 1], [1, 1, 0]])
        rows, positions = torch.tensor([0, 1]), torch.tensor([1, 0])
        for model in models:
            with self.subTest(model=model.config.model_type):
                model.eval()
                with torch.no_grad():
                    expected = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
                    actual = selected_logits(model, ids, attention, rows, positions)
                torch.testing.assert_close(actual, expected[rows, positions])

    def test_peft_projection_matches_native_forward(self):
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen2Config, Qwen2ForCausalLM

        base = Qwen2ForCausalLM(Qwen2Config(vocab_size=88, num_hidden_layers=1,
                                           num_attention_heads=2, num_key_value_heads=1,
                                           hidden_size=16, intermediate_size=32))
        model = get_peft_model(base, LoraConfig(r=2, target_modules="all-linear",
                                               init_lora_weights=False)).eval()
        ids = torch.tensor([[3, 2, 1]])
        mask = torch.ones_like(ids)
        row, position = torch.tensor([0]), torch.tensor([1])
        with torch.no_grad():
            expected = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[row, position]
            torch.testing.assert_close(selected_logits(model, ids, mask, row, position), expected)

    def test_prefix_verbalizers_rejected_and_eos_makes_them_disjoint(self):
        with self.assertRaises(ValueError):
            Encoder(FakeTokenizer(), Config(answer_negative=" x", answer_positive=" xy"))
        encoder = Encoder(FakeTokenizer(), Config(answer_negative=" x", answer_positive=" xy", append_eos=True))
        self.assertEqual(encoder.answers[0][-1], 1)


class TestTrainingAndDesign(unittest.TestCase):
    def test_accumulation_partial_group_matches_large_batch(self):
        config = dict(epochs=1, effective_batch=4, lr=.02, weight_decay=0,
                      precision="fp32", eval_batch=3, max_length=170,
                      answer_negative=" xy", answer_positive=" wxyz")
        data = [(str(i), i % 2, [2, i + 3], False) for i in range(5)]
        original = ToyLM()
        states = []
        for micro in (1, 4):
            conf = Config(**config, micro_batch=micro)
            tok = FakeTokenizer()
            encoder = Encoder(tok, conf)
            model = ToyLM()
            model.load_state_dict(original.state_dict())
            with tempfile.TemporaryDirectory() as directory:
                result, _, _ = train(model, tok, encoder, data, data, conf, 101, CPU,
                                     torch.float32, Path(directory), save_checkpoint=False)
                self.assertEqual(result["optimizer_steps"], 2)
                self.assertEqual(result["scheduler_steps"], 2)
                self.assertEqual(result["target_tokens"], 19)
                self.assertNotEqual(result["trainable_hash_before"], result["trainable_hash_after"])
            states.append(model.embedding.weight.detach().clone())
        torch.testing.assert_close(*states, atol=2e-6, rtol=1e-5)

    def test_warmup_and_cosine_count(self):
        conf = Config(epochs=3, effective_batch=16, warmup_ratio=.1)
        updates, warmup = updates_and_warmup(161, conf)
        self.assertEqual((updates, warmup), (33, 4))
        rates = [lr_multiplier(step, updates, warmup, "cosine") for step in range(updates)]
        self.assertEqual(rates[:4], [.25, .50, .75, 1.0])
        self.assertAlmostEqual(rates[-1], .05)
        self.assertTrue(all(a >= b for a, b in zip(rates[4:], rates[5:])))

    def test_sampling_exact_nested_quotas(self):
        def make_split(prefix, each):
            return {"text": [f"{prefix} {i}" for i in range(each * 2)],
                    "label": [i % 2 for i in range(each * 2)]}
        data = {name: make_split(name, 12) for name in ("real_train", "synthetic_train", "validation", "test")}
        pools, quota = pool_design(data, 16, (0, 25, 50, 75, 100), True)
        import run_experiment as old
        permutation = old.precompute_permutations(pools, 101)
        previous_real, previous_synth = set(data["real_train"]["text"]), set()
        for share in quota:
            texts, labels = old.build_training_set(pools, permutation, 8, quota[share])
            real = {text for text in texts if text.startswith("real")}
            synth = set(texts) - real
            self.assertEqual(list(labels).count(0), 8)
            self.assertEqual(len(synth), 2 * quota[share])
            self.assertTrue(real <= previous_real)
            self.assertTrue(previous_synth <= synth)
            previous_real, previous_synth = real, synth

    def test_failed_pilot_cannot_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            common = dict(base_hash="x", prompt="x", validation_hash="x", backend="cpu", dtype="float32")
            candidates = [
                dict(common, phase="zero"),
                dict(common, phase="sanity", train={"accuracy": 1.0}),
                dict(common, phase="pilot", share=0, n=160, seed=101, real_train_hash="x",
                     validation=dict(accuracy=.53, majority_accuracy=.5, macro_f1=.4, lm_loss=.7,
                                     balanced_accuracy=.51)),
            ]
            files = [path / f"{i}.json" for i in range(3)]
            for file, row in zip(files, candidates):
                file.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "pilot gate failed"):
                selected_config(files[0], files[1], files[2:], path / "lock.json")


class TestAnalysisAndSynthetic(unittest.TestCase):
    def test_exact_sign_flip_and_effect(self):
        result = paired_stats({seed: .10 + seed / 100 for seed in range(5)})
        self.assertEqual(result["p_value"], .0625)
        self.assertGreater(result["cohen_dz"], 0)
        self.assertIsNone(describe([.5])["ci95"])
        family = [dict(p_value=value) for value in (.01, .04, .03, .9)]
        holm(family)
        self.assertEqual([row["p_holm"] for row in family], [.04, .09, .09, .9])

    def test_generation_prompts_and_duplicate_filter(self):
        self.assertIn("negative", messages(0, 100)[1]["content"])
        self.assertIn("positive", messages(1, 100)[1]["content"])
        rows = [
            {"id": 0, "label": 0, "text": "The action flatlines as the actors sleepwalk."},
            {"id": 1, "label": 0, "text": "The action flatlines as the actors sleepwalk!"},
            {"id": 2, "label": 1, "text": "A joyously ragged little comedy."},
            {"id": 3, "label": 1, "text": "A joyously ragged little comedies."},
        ]
        reference = [{"text": "The camera glides over the landscape."}]
        accepted, rejected = filter_candidates(rows, reference, .70)
        self.assertEqual([row["id"] for row in accepted], [0, 2])
        self.assertEqual({row["reason"] for row in rejected}, {"exact_duplicate", "near_synthetic"})


if __name__ == "__main__":
    unittest.main()
