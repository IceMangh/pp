#!/usr/bin/env python3
"""Compact regression tests for run_sft.py.

Run: python3 -m unittest discover -s tests -v   (from repo root)
Stdlib only; torch/transformers are imported lazily by run_sft, so these
tests exercise data/argument/tokenization-contract logic without them.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_sft


class FakeTokenizer:
    """Minimal tokenizer: one id per whitespace-separated word."""

    def encode(self, s, add_special_tokens=False):
        return [abs(hash(w)) % 50000 + 1 for w in s.split()]


class TestArgsAndConstants(unittest.TestCase):
    def test_defaults(self):
        args = run_sft.parse_args(["--data", "d.json"])
        self.assertEqual(args.n, 160)
        self.assertEqual(args.pcts, [0, 25, 50, 75, 100])
        self.assertEqual(args.seeds, [101, 202, 303, 404, 505])
        self.assertEqual(args.model, run_sft.MODEL_ID)
        self.assertEqual(args.revision, run_sft.MODEL_REVISION)
        self.assertEqual(len(run_sft.MODEL_REVISION), 40)
        self.assertEqual(run_sft.EPOCHS, 3)

    def test_seeds_deduped_and_ordered(self):
        args = run_sft.parse_args(["--data", "d.json", "--seeds", "505,101,101"])
        self.assertEqual(args.seeds, [505, 101])

    def test_bad_pct_rejected(self):
        with self.assertRaises(SystemExit):
            run_sft.parse_args(["--data", "d.json",
                                "--synthetic-percentages", "0,150"])

    def test_noninteger_quota_rejected(self):
        with self.assertRaises(SystemExit):
            run_sft.parse_args(["--data", "d.json", "--n", "10",
                                "--synthetic-percentages", "25"])


class TestPromptAndEncoding(unittest.TestCase):
    def test_prompt_keeps_instruction_and_suffix(self):
        p = run_sft.make_prompt("a great film")
        self.assertTrue(p.startswith(run_sft.PROMPT_PREFIX))
        self.assertTrue(p.endswith(run_sft.PROMPT_SUFFIX))
        self.assertIn("a great film", p)

    def test_encode_example_short(self):
        ids = run_sft.encode_example(FakeTokenizer(), "hi there", max_len=64)
        self.assertEqual(len(ids), len(run_sft.make_prompt("hi there").split()))

    def test_encode_example_truncates_only_review(self):
        tok = FakeTokenizer()
        long_text = " ".join(["w"] * 500)
        ids = run_sft.encode_example(tok, long_text, max_len=16)
        self.assertLessEqual(len(ids), 16)
        # re-encoding the truncated prompt must give the same ids
        n_head = len(ids) - len(tok.encode(
            run_sft.PROMPT_PREFIX + run_sft.PROMPT_SUFFIX, add_special_tokens=False))
        # find how many 'w' fit: brute force consistent with binary search
        fitted = ""
        for k in range(1, 501):
            cand = " ".join(["w"] * k)
            if len(tok.encode(run_sft.make_prompt(cand),
                              add_special_tokens=False)) <= 16:
                fitted = cand
            else:
                break
        self.assertEqual(ids, tok.encode(run_sft.make_prompt(fitted),
                                         add_special_tokens=False))

    def test_collate_right_pads_to_fixed_len(self):
        try:
            import torch  # noqa
        except ImportError:
            self.skipTest("torch not installed")
        ids = [[1, 2, 3], [4, 5]]
        input_ids, lengths = run_sft.collate(ids, pad_id=0, max_len=6)
        self.assertEqual(input_ids.shape, (2, 6))
        self.assertEqual(lengths.tolist(), [3, 2])
        self.assertEqual(input_ids[0, 3:].tolist(), [0, 0, 0])
        self.assertEqual(input_ids[1, 2:].tolist(), [0, 0, 0, 0])

    def test_attention_mask_marks_padding(self):
        try:
            import torch  # noqa
        except ImportError:
            self.skipTest("torch not installed")
        lengths = torch.tensor([3, 2])
        mask = run_sft.attention_mask(lengths, 5, torch.device("cpu"))
        self.assertEqual(mask.tolist(), [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])


class TestAnswerContract(unittest.TestCase):
    def test_answer_texts_are_single_words_with_leading_space(self):
        self.assertEqual(run_sft.ANSWER_TEXT, {0: " negative", 1: " positive"})

    def test_resolve_answer_ids_rejects_multi_token(self):
        class BadTok(FakeTokenizer):
            def encode(self, s, add_special_tokens=False):
                if s.strip() in ("negative", "positive"):
                    return [1, 2]  # two tokens -> must fail
                return super().encode(s, add_special_tokens)
        with self.assertRaises(SystemExit):
            run_sft.resolve_answer_ids(BadTok())


if __name__ == "__main__":
    unittest.main()
