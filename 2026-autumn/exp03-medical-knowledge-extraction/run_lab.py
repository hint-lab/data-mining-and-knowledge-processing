"""Command-line entry for extraction, comparison and manual review export."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab_support import chat_completion, load_paragraphs, read_jsonl
from lab import (
    BASE_SYSTEM,
    EVIDENCE_SYSTEM,
    EXPORT_FIELDS,
    candidates_for_review,
    evaluate,
    make_messages,
    parse_response,
    prepare_reference,
    verified_records,
)

EXERCISE = (
    ("教学代号药品甲在虚构材料中用于治疗病型甲。", "药品甲", "病型甲", "治疗"),
    ("原句称药品乙可抑制标记基因甲。", "药品乙", "标记基因甲", "抑制"),
    ("原句称病型乙由变体甲诱发。", "变体甲", "病型乙", "诱发"),
    ("原句称标记基因乙发生变体乙突变。", "标记基因乙", "变体乙", "突变"),
    ("报告未能证实药品甲抑制标记基因乙。", "药品甲", "标记基因乙", "无明确关系"),
)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def path_fingerprint(path):
    return {"name": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}


def write_comparison(args, by_version, reference, paragraphs, *, raw_responses=None, format_errors=()):
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=True)
    metadata = {
        "mode": args.command,
        "source": path_fingerprint(args.source),
        "gold": path_fingerprint(args.gold),
        "paragraph_count": len(paragraphs),
    }
    if args.command == "extract":
        metadata.update(model=args.model, temperature=args.temperature)
    else:
        metadata.update(
            predictions_a=path_fingerprint(args.predictions_a),
            predictions_b=path_fingerprint(args.predictions_b),
            provenance="人工模拟历史输出，离线回放；没有向模型发送请求。",
        )
    write_json(dest / "run_metadata.json", metadata)
    metrics = {"mode": args.command}
    errors = list(format_errors)
    for version, rows in by_version.items():
        write_jsonl(dest / f"predictions-{version.lower()}.jsonl", rows)
        metrics[version], observed_errors = evaluate(rows, reference, paragraphs, version)
        metrics[version]["diagnostics"]["invalid_response_count"] = sum(
            error["version"] == version for error in format_errors
        )
        errors.extend(observed_errors)
    write_json(dest / "metrics.json", metrics)
    write_jsonl(dest / "errors.jsonl", errors)
    write_jsonl(dest / "review_candidates.jsonl", candidates_for_review(by_version))
    if raw_responses is not None:
        write_jsonl(dest / "raw_responses.jsonl", raw_responses)
        (dest / "prompt-a.txt").write_text(BASE_SYSTEM + "\n", encoding="utf-8")
        (dest / "prompt-b.txt").write_text(BASE_SYSTEM + EVIDENCE_SYSTEM + "\n", encoding="utf-8")
    print("模式", "人工模拟结果的离线回放" if args.command == "replay" else "模型实跑")
    for version in by_version:
        report = metrics[version]
        diagnostics = report["diagnostics"]
        print(
            f"{version}  实体 F1 {report['entities']['f1']:.3f}  三元组 F1 {report['triples']['f1']:.3f}"
            f"  非法关系 {diagnostics['illegal_relation_rate']:.1%}"
            f"  缺少证据 {diagnostics['missing_evidence_count']}"
            f"  溯源检查未通过 {diagnostics['ungrounded_count']}"
        )
    print(f"详见 {dest / 'metrics.json'} 和 {dest / 'review_candidates.jsonl'}")


def compare(args):
    paragraphs = load_paragraphs(args.source)
    reference = prepare_reference(read_jsonl(args.gold), paragraphs)
    if args.command == "replay":
        by_version = {
            "A": read_jsonl(args.predictions_a),
            "B": read_jsonl(args.predictions_b),
        }
        write_comparison(args, by_version, reference, paragraphs)
        return

    by_version = {"A": [], "B": []}
    raw_responses, format_errors = [], []
    for (doc_id, para_id), text in paragraphs.items():
        for version, predictions in by_version.items():
            messages = make_messages(doc_id, para_id, text, version)
            raw = chat_completion(messages, model=args.model, temperature=args.temperature)
            raw_responses.append({
                "version": version, "doc_id": doc_id, "para_id": para_id, "response": raw
            })
            try:
                predictions.extend(parse_response(raw, doc_id, para_id))
            except ValueError as error:
                format_errors.append({
                    "version": version, "kind": "模型响应格式无效",
                    "doc_id": doc_id, "para_id": para_id, "detail": str(error),
                })
    write_comparison(
        args, by_version, reference, paragraphs,
        raw_responses=raw_responses, format_errors=format_errors,
    )


def verify(args):
    paragraphs = load_paragraphs(args.source)
    rows = verified_records(read_jsonl(args.review), paragraphs)
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=True)
    write_jsonl(dest / "verified.jsonl", rows)
    write_json(dest / "verified.json", rows)
    with (dest / "verified.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=EXPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"输出 {len(rows)} 条已人工核验记录至 {dest}")


def exercise(args):
    options = ("治疗", "抑制", "诱发", "突变", "无明确关系")
    print("以下为虚构教学记录。请选择方向正确且原文明确支持的课程关系。")
    print("候选标签：" + "、".join(options))
    for i, (text, head, tail, _) in enumerate(EXERCISE, 1):
        print(f"{i}. {text}  [{head} → {tail}]")
    if args.answers is None:
        print("先记录五个答案，再用 exercise --answers 提交以获得解释。")
        return
    answers = [part.strip() for part in args.answers.replace("，", ",").split(",")]
    if len(answers) != len(EXERCISE) or any(answer not in options for answer in answers):
        raise ValueError("请用逗号分隔五个答案，且只使用提供的标签")
    for i, (answer, (_, _, _, expected)) in enumerate(zip(answers, EXERCISE), 1):
        print(f"{i}. {'正确' if answer == expected else '再核对'}  课程标签：{expected}")
    print("第 3 条是被动语态，关系方向仍为变体甲到病型乙。第 5 条没有证实阳性关系。")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    replay_parser = actions.add_parser("replay", help="离线比较人工模拟 A/B 结果")
    extract_parser = actions.add_parser("extract", help="向显式配置的模型服务请求抽取")
    for sub in (replay_parser, extract_parser):
        sub.set_defaults(action=compare)
        sub.add_argument("--source", type=Path, required=True)
        sub.add_argument("--gold", type=Path, required=True)
        sub.add_argument("--output-dir", type=Path, required=True)
    replay_parser.add_argument("--predictions-a", type=Path, required=True)
    replay_parser.add_argument("--predictions-b", type=Path, required=True)
    extract_parser.add_argument("--model", required=True)
    extract_parser.add_argument("--temperature", type=float, default=0.0)
    verify_parser = actions.add_parser("verify", help="导出人工核验后的固定字段")
    verify_parser.set_defaults(action=verify)
    verify_parser.add_argument("--source", type=Path, required=True)
    verify_parser.add_argument("--review", type=Path, required=True)
    verify_parser.add_argument("--output-dir", type=Path, required=True)
    practice = actions.add_parser("exercise", help="五个已知实体对的分类短练习")
    practice.set_defaults(action=exercise)
    practice.add_argument("--answers", help="可选，用逗号分隔五个课程关系标签")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.action(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"实验三：{error}\n")


if __name__ == "__main__":
    main()
