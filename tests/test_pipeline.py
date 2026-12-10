#!/usr/bin/env python3
"""Short regression tests for prepare_data.py / run_experiment.py.

Run: python3 -m unittest discover -s tests -v   (from repo root)
Stdlib only; no framework dependencies.
"""

import io
import json
import sys
import tempfile
import unittest
import urllib.request
import zipfile
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prepare_data
import run_experiment


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, content in members.items():
            z.writestr(name, content)
    return path


class TestEnsureSst2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_extracts_only_required_tsvs_into_arbitrary_dir(self):
        zip_path = make_zip(self.root / "src.zip", {
            "SST-2/train.tsv": "sentence\tlabel\na b\t0\n",
            "SST-2/dev.tsv": "sentence\tlabel\nc d\t1\n",
            "SST-2/test.tsv": "sentence\nUNLABELED\n",
            "other.txt": "junk",
        })
        target = self.root / "my-custom-name"
        url = "file://" + str(zip_path)
        with redirect_stderr(io.StringIO()):
            prepare_data.ensure_sst2(target, url=url)
        self.assertTrue((target / "train.tsv").is_file())
        self.assertTrue((target / "dev.tsv").is_file())
        # only the two required members are extracted
        self.assertFalse((target / "test.tsv").exists())
        self.assertFalse((target / "other.txt").exists())
        self.assertFalse((target / "SST-2").exists())

    def test_partial_dir_recovers_missing_file(self):
        zip_path = make_zip(self.root / "src.zip", {
            "SST-2/train.tsv": "sentence\tlabel\na b\t0\n",
            "SST-2/dev.tsv": "sentence\tlabel\tc d\t1\n",
        })
        target = self.root / "partial"
        target.mkdir()
        (target / "train.tsv").write_text("sentence\tlabel\nKEEP\t0\n")
        url = "file://" + str(zip_path)
        with redirect_stderr(io.StringIO()):
            prepare_data.ensure_sst2(target, url=url)
        # pre-existing train.tsv is not overwritten; dev.tsv recovered
        self.assertEqual((target / "train.tsv").read_text(),
                         "sentence\tlabel\nKEEP\t0\n")
        self.assertTrue((target / "dev.tsv").is_file())

    def test_corrupt_zip_leaves_no_half_files_and_retry_works(self):
        bad = self.root / "bad.zip"
        bad.write_bytes(b"not a zip at all")
        target = self.root / "sst2"
        url = "file://" + str(bad)
        with self.assertRaises(Exception):
            with redirect_stderr(io.StringIO()):
                prepare_data.ensure_sst2(target, url=url)
        self.assertFalse((target / "train.tsv").exists())
        self.assertFalse((target / "dev.tsv").exists())
        # retry with a valid archive succeeds
        good = make_zip(self.root / "good.zip", {
            "SST-2/train.tsv": "sentence\tlabel\na b\t0\n",
            "SST-2/dev.tsv": "sentence\tlabel\tc d\t1\n",
        })
        with redirect_stderr(io.StringIO()):
            prepare_data.ensure_sst2(target, url="file://" + str(good))
        self.assertTrue((target / "train.tsv").is_file())
        self.assertTrue((target / "dev.tsv").is_file())


class TestStrictLabels(unittest.TestCase):
    def test_parse_label(self):
        self.assertEqual(run_experiment.parse_label(0, "x"), 0)
        self.assertEqual(run_experiment.parse_label(1, "x"), 1)
        self.assertEqual(run_experiment.parse_label(1.0, "x"), 1)
        self.assertEqual(run_experiment.parse_label("0", "x"), 0)
        self.assertEqual(run_experiment.parse_label("1", "x"), 1)
        for bad in (0.5, True, False, 2, -1, "x", "2", None, [0]):
            with self.assertRaises(SystemExit, msg=f"label {bad!r}"):
                run_experiment.parse_label(bad, "x")

    def test_strict_label_prepare_data(self):
        self.assertEqual(prepare_data.strict_label(0), 0)
        self.assertEqual(prepare_data.strict_label("1"), 1)
        self.assertEqual(prepare_data.strict_label(1.0), 1)
        for bad in (0.5, True, 2, "x", None):
            self.assertIsNone(prepare_data.strict_label(bad), msg=f"{bad!r}")

    def test_load_examples_rejects_float_label(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "d.json"
            p.write_text(json.dumps({
                "real_train": [{"text": "a", "label": 0.5}],
                "synthetic_train": [], "validation": [], "test": [],
            }))
            with self.assertRaises(SystemExit):
                run_experiment.load_examples(p)


class TestPoolValidation(unittest.TestCase):
    def _ex(self, pairs):
        return {"text": [t for t, _ in pairs],
                "label": __import__("numpy").asarray([y for _, y in pairs])}

    def test_whole_pool_conflict_across_classes(self):
        # same normalized text with different labels in different classes
        ex = self._ex([("Same Text", 0), ("same   text", 1)])
        with self.assertRaises(SystemExit):
            run_experiment.validate_pool("p", ex)

    def test_whole_pool_duplicate_same_label(self):
        ex = self._ex([("Dup", 0), (" dup ", 0)])
        with self.assertRaises(SystemExit):
            run_experiment.validate_pool("p", ex)

    def test_empty_text_rejected(self):
        ex = self._ex([("   ", 0)])
        with self.assertRaises(SystemExit):
            run_experiment.validate_pool("p", ex)

    def test_real_synth_overlap_label_independent(self):
        # same text, different labels, different pools -> must fail
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            data = {
                "real_train": [{"text": f"real {i}", "label": i % 2}
                               for i in range(8)] + [{"text": "shared", "label": 0}],
                "synthetic_train": [{"text": "shared", "label": 1}],
                "validation": [{"text": "v0", "label": 0}, {"text": "v1", "label": 1}],
                "test": [{"text": "t0", "label": 0}, {"text": "t1", "label": 1}],
            }
            p = td / "d.json"
            p.write_text(json.dumps(data))
            out = td / "out"
            argv = ["run_experiment.py", "--data", str(p), "--out", str(out),
                    "--n", "8", "--synthetic-percentages", "0"]
            old = sys.argv
            sys.argv = argv
            try:
                with self.assertRaises(SystemExit):
                    run_experiment.main()
            finally:
                sys.argv = old


class TestZeroPctEmptySynth(unittest.TestCase):
    def test_runs_with_empty_synthetic_train(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            data = {
                "real_train": [{"text": f"real review {i} good", "label": i % 2}
                               for i in range(16)],
                "synthetic_train": [],
                "validation": [{"text": "v good", "label": 1},
                               {"text": "v bad", "label": 0}],
                "test": [{"text": "t good", "label": 1},
                         {"text": "t bad", "label": 0}],
            }
            p = td / "d.json"
            p.write_text(json.dumps(data))
            out = td / "out"
            argv = ["run_experiment.py", "--data", str(p), "--out", str(out),
                    "--n", "8", "--synthetic-percentages", "0"]
            old = sys.argv
            sys.argv = argv
            try:
                run_experiment.main()
            finally:
                sys.argv = old
            rows = (out / "results.csv").read_text().strip().splitlines()
            self.assertEqual(len(rows), 6)  # header + 5 seeds
            self.assertTrue((out / "summary.json").exists())

    def test_duplicate_percentages_deduped(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            data = {
                "real_train": [{"text": f"r{i}", "label": i % 2} for i in range(16)],
                "synthetic_train": [{"text": f"s{i}", "label": i % 2} for i in range(16)],
                "validation": [{"text": "v0", "label": 0}, {"text": "v1", "label": 1}],
                "test": [{"text": "t0", "label": 0}, {"text": "t1", "label": 1}],
            }
            p = td / "d.json"
            p.write_text(json.dumps(data))
            # "0,0,100,100" must collapse to {0,100} -> 10 rows, not 20
            out = td / "out"
            argv = ["run_experiment.py", "--data", str(p), "--out", str(out),
                    "--n", "8", "--synthetic-percentages", "0,0,100,100"]
            old = sys.argv
            sys.argv = argv
            try:
                run_experiment.main()
            finally:
                sys.argv = old
            rows = (out / "results.csv").read_text().strip().splitlines()
            self.assertEqual(len(rows), 11)  # header + 2 pcts x 5 seeds


if __name__ == "__main__":
    unittest.main()
