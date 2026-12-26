import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.eval import audit_benchmark as audit


class BenchmarkAuditTests(unittest.TestCase):
    def test_normalization_and_short_match(self):
        row = dict(id="a", category="qa", prompt="كِتاب ۲۵ کہاں ہے؟")
        index = audit.index_rows([row])
        matches = audit.scan(index, [(9, "user", "بتائیں کتاب 25 کہاں ہے")])
        self.assertEqual(matches, [dict(id="a", part="question", line=9,
                                        training_field="user", words=4)])

    def test_translation_target_and_windows(self):
        target = " ".join(str(i) for i in range(17))
        row = dict(id="a", category="translation", prompt="Translate.\nA sentence here.",
                   reference=target)
        index = audit.index_rows([row])
        self.assertFalse(audit.scan(index, [(1, "text", "Translate.")]))
        text = " ".join(str(i) for i in range(5, 17))
        self.assertEqual(audit.scan(index, [(1, "text", text)])[0]["part"], "target")

    def test_input_integrity_and_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = [dict(id="a", category="qa", prompt="Opening test question")]
            p = folder / "bilingual_prompts.jsonl"
            p.write_text(json.dumps(rows[0]))
            (folder / "benchmark_manifest.json").write_text(json.dumps(
                dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
            for filename in ("development.jsonl", "bilingual_prompts_template.jsonl"):
                (folder / filename).write_text("")
            docs = {"cpt": {"text": "Something different."},
                    "sft": {"messages": [{"role": "user", "content": "Opening test question!"}]}}
            hashes = {k: hashlib.sha256(json.dumps(v).encode()).hexdigest() for k, v in docs.items()}
            with patch.object(audit, "DATA", folder), patch.object(audit, "validate"), \
                    patch.object(audit, "training_files", return_value=hashes):
                self.assertFalse(audit.audit(folder)["passed"])
                for name, doc in docs.items():
                    (folder / name).write_text(json.dumps(doc))
                report = audit.audit(folder)
                self.assertFalse(report["passed"])
                self.assertEqual(report["matches"]["sft"][0]["id"], "a")
                (folder / "sft").write_text("corrupt")
                with self.assertRaises(ValueError):
                    audit.audit(folder)
