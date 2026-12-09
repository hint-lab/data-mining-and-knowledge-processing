"""Track-level metrics with separate human judgement and exact refusal checks."""
from __future__ import annotations

from collections import Counter
import unicodedata


ABSTAIN_TOKEN = "资料不足，无法回答"
TRACKS = ("baseline", "enhanced")
KINDS = ("fact", "cross", "unanswerable")
STANDARD_COUNTS = dict(zip(KINDS, (12, 4, 4)))


def paragraph_key(row: dict) -> tuple[str, str]:
    parts = row.get("doc_id"), row.get("para_id")
    if not all(isinstance(part, str) and part.strip() for part in parts):
        raise ValueError("段落引用需要非空 doc_id 和 para_id")
    return parts


def read_questions(rows: list[dict]) -> dict[str, dict]:
    """Validate question labels and return the fixed question set in input order."""
    questions = {}
    for row in rows:
        identifier = row.get("id")
        kind = row.get("kind")
        query = row.get("question")
        relevant = row.get("relevant")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in questions:
            raise ValueError("问题 ID 必须非空且唯一")
        if kind not in KINDS or not isinstance(query, str) or not query.strip():
            raise ValueError(f"{identifier} 问题分类或题干无效")
        if not isinstance(relevant, list) or not all(isinstance(item, dict) for item in relevant):
            raise ValueError(f"{identifier} 的 relevant 应是段落引用列表")
        keys = {paragraph_key(item) for item in relevant}
        if len(keys) != len(relevant):
            raise ValueError(f"{identifier} 的参考段落重复")
        minimum = 2 if kind == "cross" else 1
        if (kind == "unanswerable" and keys) or (kind != "unanswerable" and len(keys) < minimum):
            raise ValueError(f"{identifier} 的参考段落数量与题型不匹配")
        questions[identifier] = row
    if not questions:
        raise ValueError("问题集不能为空")
    return questions


def read_grades(rows: list[dict], questions: dict[str, dict]) -> dict[tuple[str, str], bool | None]:
    """Import explicit truth values chosen by a person, with null for pending grades."""
    grades = {}
    for row in rows:
        identifier = row.get("id")
        track = row.get("track")
        correct = row.get("correct")
        if identifier not in questions or track not in TRACKS:
            raise ValueError(f"评分记录未匹配问题及链路：{identifier} / {track}")
        if correct is not None and type(correct) is not bool:
            raise ValueError(f"{identifier} / {track} 的 correct 只能是 true、false 或 null")
        key = identifier, track
        if key in grades:
            raise ValueError(f"重复的评分记录：{identifier} / {track}")
        grades[key] = correct
    return grades


def is_refusal(answer: str) -> bool:
    """Strip margin whitespace and normalize width without accepting explanatory text."""
    return unicodedata.normalize("NFKC", answer).strip() == unicodedata.normalize("NFKC", ABSTAIN_TOKEN)


def scored_fraction(values: list[bool], total: int) -> dict:
    successes = sum(values)
    return {
        "value": successes / len(values) if values else None,
        "correct": successes,
        "scored": len(values),
        "total": total,
    }


def summarize(logs: list[dict], questions: dict[str, dict], grades: dict | None = None) -> tuple[list[dict], dict]:
    """Return annotated logs and metrics without rerunning retrieval or generation."""
    grades = grades or {}
    available_ids = [record["id"] for record in logs]
    if set(available_ids) != set(questions) or len(logs) != len(questions):
        raise ValueError("日志与问题集必须一一对应")
    count = Counter(question["kind"] for question in questions.values())
    report = {
        "question_counts": {kind: count[kind] for kind in KINDS},
        "matches_standard_question_mix": all(count[kind] == total for kind, total in STANDARD_COUNTS.items()),
        "tracks": {},
    }
    scored_rows = []
    for row in logs:
        identifier = row["id"]
        question = questions[identifier]
        if row["question"] != question["question"] or row["kind"] != question["kind"]:
            raise ValueError(f"{identifier} 的题干或题型与冻结日志不一致")
        kind = question["kind"]
        labels = {paragraph_key(entry) for entry in question["relevant"]}
        if labels != {paragraph_key(entry) for entry in row["relevant"]}:
            raise ValueError(f"{identifier} 的参考证据段与冻结日志不一致")
        tracks = {}
        for track in TRACKS:
            result = row["tracks"][track]
            selected = {paragraph_key(entry) for entry in result["evidence"]}
            answer = result.get("answer")
            generated = result.get("answer_status") == "generated" and isinstance(answer, str)
            human = grades.get((identifier, track))
            if human is not None and not generated:
                raise ValueError(f"{identifier} / {track} 没有模型回答，不能计入人工准确度")
            tracks[track] = {
                **result,
                "relevant_hits": [
                    {"doc_id": doc, "para_id": para} for doc, para in sorted(labels & selected)
                ],
                "evidence_recall_at_3": len(labels & selected) / len(labels) if labels else None,
                "human_correct": human if kind != "unanswerable" else None,
                "correct_refusal": is_refusal(answer) if kind == "unanswerable" and generated else None,
            }
        scored_rows.append({**row, "tracks": tracks})

    answerable = count["fact"] + count["cross"]
    for track in TRACKS:
        results = [row["tracks"][track] for row in scored_rows]
        recalls = [result["evidence_recall_at_3"] for result in results if result["evidence_recall_at_3"] is not None]
        graded = [result["human_correct"] for result in results if result["human_correct"] is not None]
        refusals = [result["correct_refusal"] for result in results if result["correct_refusal"] is not None]
        report["tracks"][track] = {
            "evidence_recall_at_3": {"value": sum(recalls) / len(recalls) if recalls else None, "scored": len(recalls), "total": answerable},
            "answer_accuracy": scored_fraction(graded, answerable),
            "correct_refusal_rate": scored_fraction(refusals, count["unanswerable"]),
            "answer_status_counts": dict(Counter(result["answer_status"] for result in results)),
        }
    return scored_rows, report
