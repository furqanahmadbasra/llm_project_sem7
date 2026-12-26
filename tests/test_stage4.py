import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from src.eval import eval_llm_judge as evaluator
from src.eval import build_benchmark as builder
import hashlib


class EvaluationTests(unittest.TestCase):
    def test_development(self):
        rows = evaluator.read_prompts(Path("data/eval/development.jsonl"))
        self.assertEqual(Counter((r["category"], r["lang"]) for r in rows),
                         {(c, l): 10 for c in ["qa", "translation", "summarization"]
                          for l in ["ur", "en"]})
        self.assertEqual(len(set(r["prompt"] for r in rows)), 60)
        self.assertTrue(all(r["reference"].strip() for r in rows))

    def test_original_pairs(self):
        rows = list(builder.originals())
        self.assertEqual(len(rows), 180)
        self.assertEqual(sum(row["lang"] == "ur" and row["script"] == "Latn"
                             for row in rows), 25)

    @unittest.skipUnless((builder.DATA / "bilingual_prompts.jsonl").exists(),
                         "Build the licensed benchmark first")
    def test_benchmark(self):
        path = builder.DATA / "bilingual_prompts.jsonl"
        rows = evaluator.read_prompts(path)
        builder.validate(rows)
        manifest = json.loads((builder.DATA / "benchmark_manifest.json").read_text())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), manifest["sha256"])
        self.assertEqual(Counter(r["source"] for r in rows), manifest["sources"])
        for category in builder.SIZES:
            group = evaluator.read_prompts(builder.DATA / "benchmark" / f"{category}.jsonl")
            self.assertEqual(group, [r for r in rows if r["category"] == category])
        self.assertEqual(len({r["url"] for r in rows if r["category"] == "translation"}), 40)
        for r in rows:
            if r["category"] == "reading":
                self.assertIn(r["reference"], r["prompt"].splitlines()[-4:])
                self.assertTrue(r["reference"].startswith(str(r["expected_value"]) + "."))
            if r["script"] == "Latn" and r["lang"] == "ur":
                self.assertIn("Roman Urdu", r["prompt"])
                self.assertEqual(r["expected_script"], "Latn")

    @patch("time.sleep")
    def test_grading(self, sleep):
        client = Mock()
        call = client.models.generate_content
        good = dict.fromkeys(evaluator.CRITERIA, 4)
        good["notes"] = "Good."
        limited = Exception()
        limited.code = 429
        call.side_effect = [limited, Mock(text=json.dumps(dict(good, accuracy=6))),
                            Mock(text=json.dumps(good))]
        row = {"prompt": "{question}", "response": "جواب", "model_path": "secret",
               "reference": "answer"}
        self.assertEqual(evaluator.judge(client, "test", row), good)
        evidence = json.loads(call.call_args.kwargs["contents"])
        self.assertNotIn("model_path", evidence)
        self.assertEqual(evidence["reference"], "answer")
        self.assertEqual(sleep.call_count, 2)

    def test_resume(self):
        path = Path("data/eval/bilingual_prompts_template.jsonl")
        rows = evaluator.read_prompts(path)

        def interrupt():
            yield {**rows[0], "response": "test", "judge": None}
            raise InterruptedError

        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "test.json"
            args = ["eval", "--prompts", str(path), "--model-path", "fake",
                    "--out", str(out), "--skip-judge"]
            with patch.object(sys, "argv", args), patch.object(evaluator, "generate") as gen:
                gen.return_value = interrupt()
                with self.assertRaises(InterruptedError):
                    evaluator.main()
                gen.return_value = ({**r, "response": "test", "judge": None} for r in rows[1:])
                evaluator.main()
                self.assertEqual(gen.call_args.args[1], rows[1:])
                gen.reset_mock()
                evaluator.main()
                gen.assert_not_called()
                self.assertEqual(len(json.loads(out.read_text())["results"]), len(rows))
