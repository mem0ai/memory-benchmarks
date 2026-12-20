"""Offline regression tests for --evaluate-only with saved search results."""

import asyncio
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from benchmarks.locomo import run as locomo
from benchmarks.longmemeval import run as longmemeval


class SavedCutoffTests(unittest.TestCase):
    def run_saved(self, runner, previous, *flags):
        qa = {"category": 1, "question": "Where did I live?", "answer": "Paris"}
        qid = "conv0_q0" if runner is locomo else "q1"
        item = {
            "question_id": qid,
            "question": qa["question"],
            "category": 1,
            "question_type": "single-session-user",
            "ground_truth_answer": "Paris",
            "retrieval": {"search_results": [{"memory": "France"}, {"memory": "Paris"}]},
            "cutoff_results": previous,
        }
        dataset = [{"qa": [qa]}] if runner is locomo else [item]
        llm = AsyncMock()
        llm.generate.return_value = "Paris"
        llm.generate_structured.return_value = {"label": "CORRECT", "judgment": "PASS"}
        llm.judge_yes_no.return_value = (True, "yes")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "predicted_test" / f"{qid}.json"
            path.parent.mkdir()
            path.write_text(json.dumps(item))
            source = Path(tmp) / "dataset.json"
            source.write_text(json.dumps(dataset))
            argv = [
                "run",
                "--project-name",
                "test",
                "--dataset-path",
                str(source),
                "--output-dir",
                tmp,
                "--evaluate-only",
                "--top-k-cutoffs",
                "1,2",
                *flags,
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(runner, "setup_logging"),
                patch.object(runner, "LLMClient", return_value=llm),
                patch.object(runner, "Mem0Client", side_effect=AssertionError("unexpected search")),
                redirect_stdout(StringIO()),
                redirect_stderr(StringIO()),
            ):
                asyncio.run(runner.async_main())
            report = json.loads(next(Path(tmp).glob("*_results_*.json")).read_text())
            saved = json.loads(path.read_text())
            self.assertEqual(saved["retrieval"], item["retrieval"])
            return saved["cutoff_results"], report["metrics_by_cutoff"], llm

    def test_only_missing_cutoffs_are_judged(self):
        for runner, flags in [
            (locomo, []),
            (longmemeval, []),
            (longmemeval, ["--mode", "retrieval"]),
        ]:
            with self.subTest(runner=runner.__name__, flags=flags):
                cached = {"score": 0.0, "reason": "saved failure"}
                saved, metrics, llm = self.run_saved(runner, {"top_1": cached}, *flags)
                self.assertEqual(metrics["top_2"]["overall"]["accuracy"], 100.0)
                self.assertEqual(saved["top_1"], cached)
                self.assertEqual(saved["top_2"]["memories_evaluated"], 2)
                self.assertEqual(llm.generate.await_count, 0 if flags else 1)
                self.assertEqual(
                    llm.generate_structured.await_count + llm.judge_yes_no.await_count, 1
                )

    def test_complete_cache_skips_calls(self):
        previous = {"top_1": {"score": 0.0}, "top_2": {"score": 1.0}}
        saved, _, llm = self.run_saved(longmemeval, previous)
        self.assertEqual(saved, previous)
        self.assertFalse(llm.mock_calls)

    def test_unscored_entry_is_retried_and_other_depths_survive(self):
        previous = {"top_1": {}, "top_2": {"score": 0.0}, "top_5": {"score": 1.0}}
        saved, _, llm = self.run_saved(locomo, previous)
        self.assertEqual(saved["top_1"]["memories_evaluated"], 1)
        self.assertEqual(saved["top_5"], previous["top_5"])
        self.assertEqual(llm.generate_structured.await_count, 1)

    def test_rejudge_replaces_cached_scores(self):
        saved, _, llm = self.run_saved(locomo, {"top_1": {"score": 0.0}}, "--rejudge")
        self.assertEqual(saved["top_1"]["score"], 1.0)
        self.assertEqual(llm.generate_structured.await_count, 2)
