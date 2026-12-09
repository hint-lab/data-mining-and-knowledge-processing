"""Catch contract changes between the two experiments with actual CLI runs."""

import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

TERM = Path(__file__).resolve().parents[1]
LAB3 = TERM / "exp03-medical-knowledge-extraction" / "run_lab.py"
LAB4 = TERM / "exp04-evidence-assisted-rag" / "run_lab.py"
SAMPLES = TERM / "examples" / "knowledge-rag"


def run(script, *arguments):
    return subprocess.run(
        [sys.executable, str(script), *(str(arg) for arg in arguments)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class KnowledgeRagFlow(unittest.TestCase):
    def run_checked(self, script, *arguments):
        result = run(script, *arguments)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_replay_manual_review_and_rag_share_one_corpus(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            replay, reviewed, report = (root / name for name in ("replay", "reviewed", "report"))
            paragraphs = SAMPLES / "paragraphs.jsonl"
            self.run_checked(
                LAB3, "replay", "--source", paragraphs, "--gold", SAMPLES / "gold.jsonl",
                "--predictions-a", SAMPLES / "predictions-a.jsonl",
                "--predictions-b", SAMPLES / "predictions-b.jsonl", "--output-dir", replay,
            )
            metrics = json.loads((replay / "metrics.json").read_text())
            for variant in ("A", "B"):
                self.assertIn("entities", metrics[variant])
                self.assertIn("triples", metrics[variant])
            self.assertTrue(load_jsonl(replay / "errors.jsonl"))

            self.run_checked(
                LAB3, "verify", "--source", paragraphs, "--review", SAMPLES / "review.jsonl",
                "--output-dir", reviewed,
            )
            verified = json.loads((reviewed / "verified.json").read_text())
            with (reviewed / "verified.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), verified)
            self.assertEqual(len(verified), 8)
            self.assertTrue(all(record["verification"] == "已核验" for record in verified))
            self.assertTrue(all(record["doc_id"] not in {"demo_03", "demo_10", "demo_11"} for record in verified))

            self.run_checked(
                LAB4, "--paragraphs", paragraphs, "--questions", SAMPLES / "questions.jsonl",
                "--evidence", reviewed / "verified.csv", "--out", report,
            )
            report_metrics = json.loads((report / "metrics.json").read_text())
            self.assertEqual(report_metrics["question_counts"], {"fact": 12, "cross": 4, "unanswerable": 4})
            logs = load_jsonl(report / "logs.jsonl")
            self.assertEqual(len(logs), 20)
            example = next(row for row in logs if row["id"] == "F01")
            self.assertEqual(example["tracks"]["baseline"]["evidence_recall_at_3"], 0.0)
            self.assertEqual(example["tracks"]["enhanced"]["evidence_recall_at_3"], 1.0)
            self.assertTrue(any(row["fallback"] for row in logs))
            for row in logs:
                for track in ("baseline", "enhanced"):
                    self.assertEqual(len(row["tracks"][track]["evidence"]), 3)
            for track in report_metrics["tracks"].values():
                self.assertEqual(track["evidence_recall_at_3"]["scored"], 16)
                self.assertIsNone(track["answer_accuracy"]["value"])
                self.assertIsNone(track["correct_refusal_rate"]["value"])

    def test_review_cannot_approve_an_invented_quote(self):
        record = load_jsonl(SAMPLES / "review.jsonl")[0]
        record["evidence"] = "这是凭空补入的引文。"
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            review = folder / "broken-review.jsonl"
            review.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            output = folder / "invalid-export"
            result = run(
                LAB3, "verify", "--source", SAMPLES / "paragraphs.jsonl",
                "--review", review, "--output-dir", output,
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((output / "verified.json").is_file())


if __name__ == "__main__":
    unittest.main()
