import argparse
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from run_lab import compare, verify
from lab import (
    EVIDENCE_SYSTEM,
    EXPORT_FIELDS,
    candidates_for_review,
    evaluate,
    make_messages,
    parse_response,
    prepare_reference,
    verified_records,
)


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.ids = {"doc_id": "demo", "para_id": "p1"}
        self.quote = "虚构条目称药物甲用于治疗疾病甲。"
        self.paragraphs = {("demo", "p1"): self.quote}
        self.gold = {
            **self.ids, "head": "药物甲", "head_type": "药物", "relation": "治疗",
            "tail": "疾病甲", "tail_type": "疾病", "evidence": self.quote,
        }

    def test_prompt_b_only_adds_evidence_instruction(self):
        a = make_messages("demo", "p1", self.quote, "A")
        b = make_messages("demo", "p1", self.quote, "B")
        self.assertEqual(a[1], b[1])
        self.assertEqual(b[0]["content"], a[0]["content"] + EVIDENCE_SYSTEM)

    def test_evaluation_retains_schema_and_evidence_failures(self):
        predictions = [
            {**self.gold, "evidence": ""},
            {**self.gold, "evidence": "药物甲治疗疾病甲。"},
            {**self.gold, "relation": "未定义"},
        ]
        metrics, errors = evaluate(
            predictions, prepare_reference([self.gold], self.paragraphs),
            self.paragraphs, "A",
        )
        self.assertEqual(metrics["triples"]["tp"], 1)
        self.assertEqual(metrics["triples"]["fp"], 1)
        self.assertEqual(metrics["triples"]["precision"], 0.5)
        self.assertEqual(metrics["entities"]["f1"], 1.0)
        self.assertEqual(metrics["diagnostics"]["illegal_relation_rate"], 1 / 3)
        self.assertEqual(metrics["diagnostics"]["missing_evidence_count"], 1)
        self.assertEqual(metrics["diagnostics"]["ungrounded_count"], 2)
        self.assertEqual(metrics["diagnostics"]["duplicate_triple_count"], 1)
        self.assertEqual(len(errors), 3)

    def test_manual_review_is_required_and_export_schema_is_fixed(self):
        candidates = candidates_for_review({"A": [self.gold], "B": [self.gold]})
        self.assertEqual(candidates[0]["prompt_versions"], ["A", "B"])
        self.assertEqual(verified_records(candidates, self.paragraphs), [])
        approved = {**candidates[0], "verification": "已核验"}
        results = verified_records([approved, approved], self.paragraphs)
        self.assertEqual(len(results), 1)
        self.assertEqual(tuple(results[0]), EXPORT_FIELDS)
        with self.assertRaisesRegex(ValueError, "指定段落"):
            verified_records([{**approved, "evidence": "药物甲治疗疾病甲。"}], self.paragraphs)
        with self.assertRaisesRegex(ValueError, "头尾实体"):
            verified_records([{**approved, "evidence": "药物甲"}], self.paragraphs)

    def test_endpoints_and_isolated_entities_are_deduplicated(self):
        entity = {**self.ids, "entity": "药物甲", "entity_type": "药物"}
        reference = prepare_reference([self.gold, entity], self.paragraphs)
        metrics, _ = evaluate([entity], reference, self.paragraphs, "B")
        self.assertEqual(metrics["entities"]["recall"], 0.5)
        self.assertEqual(metrics["triples"]["fn"], 1)
        self.assertEqual(verified_records([{
            **self.gold, "verification": "待核验", "relation": "无关"
        }], self.paragraphs), [])

    def test_parser_binds_records_to_input_source(self):
        parsed = parse_response(json.dumps({
            "entities": [{"name": "药物甲", "type": "药物"}],
            "triples": [{**self.gold, "doc_id": "model guessed", "para_id": "p0"}],
        }), "demo", "p1")
        self.assertEqual(parsed[0]["entity"], "药物甲")
        self.assertEqual(parsed[1]["doc_id"], "demo")
        self.assertEqual(parsed[1]["para_id"], "p1")
        with self.assertRaisesRegex(ValueError, "对象数组"):
            parse_response('{"entities": {}, "triples": []}', "demo", "p1")

    def test_extract_uses_same_settings_and_counts_malformed_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, gold = root / "source.jsonl", root / "gold.jsonl"
            source.write_text(json.dumps({**self.ids, "text": self.quote}), encoding="utf-8")
            gold.write_text(json.dumps(self.gold), encoding="utf-8")
            config = argparse.Namespace(
                command="extract", source=source, gold=gold, output_dir=root / "output",
                model="fake-test-model", temperature=0.0,
            )
            reply = json.dumps({"entities": [], "triples": [self.gold]}, ensure_ascii=False)
            with patch("run_lab.chat_completion", side_effect=[reply, "非法 JSON"]) as chat:
                compare(config)
            calls = chat.call_args_list
            self.assertEqual(calls[0].kwargs, calls[1].kwargs)
            self.assertEqual(calls[0].args[0][1], calls[1].args[0][1])
            metrics = json.loads((config.output_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["A"]["triples"]["f1"], 1.0)
            self.assertEqual(metrics["B"]["triples"]["fn"], 1)
            self.assertEqual(metrics["B"]["diagnostics"]["invalid_response_count"], 1)

    def test_csv_and_json_have_same_approved_records(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, review = root / "source.jsonl", root / "review.jsonl"
            source.write_text(json.dumps({**self.ids, "text": self.quote}), encoding="utf-8")
            review.write_text(json.dumps({**self.gold, "verification": "已核验"}), encoding="utf-8")
            verify(argparse.Namespace(source=source, review=review, output_dir=root / "output"))
            dest = root / "output"
            with (dest / "verified.csv").open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(tuple(reader.fieldnames), EXPORT_FIELDS)
                expected = list(reader)
            self.assertEqual(
                json.loads((dest / "verified.json").read_text(encoding="utf-8")), expected
            )
            self.assertEqual(
                [json.loads(line) for line in (dest / "verified.jsonl").read_text(encoding="utf-8").splitlines()],
                expected,
            )


if __name__ == "__main__":
    unittest.main()
