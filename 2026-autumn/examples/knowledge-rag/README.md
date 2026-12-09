# 从抽取、核验到问答检索

同一组虚构资料贯通实验 3 和实验 4，包含 12 篇模拟文档、16 个段落，以及 12 道直接事实题、4 道跨段题和 4 道拒答题。药物和病名都是教学代称，请把这些资料用于代码演示。

- `paragraphs.jsonl` 保存原文和稳定的文档、段落编号。
- `gold.jsonl` 保存预先标注的实体和三元组。`predictions-a.jsonl`、`predictions-b.jsonl` 是手工编写的模拟输出，可回放漏抽、非法关系、错误段落和过度推断。回放指标只说明评测脚本在这些输入上的行为。
- `review.jsonl` 展示核验后的记录。第 `demo_11/p01` 段只同时提到药物和靶点，证据虽然是原句，仍不足以证明抑制关系，因此保留为「待核验」。
- `questions.jsonl` 固定问答题干和需要命中的段落。它是实验 4 的评测输入。

在仓库根目录运行，`outputs` 内的结果保存在本机：

```bash
samples=2026-autumn/examples/knowledge-rag
lab3=2026-autumn/exp03-medical-knowledge-extraction
lab4=2026-autumn/exp04-evidence-assisted-rag

python "$lab3/run_lab.py" replay \
  --source "$samples/paragraphs.jsonl" --gold "$samples/gold.jsonl" \
  --predictions-a "$samples/predictions-a.jsonl" \
  --predictions-b "$samples/predictions-b.jsonl" --output-dir outputs/lab3-replay

python "$lab3/run_lab.py" verify \
  --source "$samples/paragraphs.jsonl" --review "$samples/review.jsonl" \
  --output-dir outputs/lab3-reviewed

python "$lab4/run_lab.py" \
  --paragraphs "$samples/paragraphs.jsonl" --questions "$samples/questions.jsonl" \
  --evidence outputs/lab3-reviewed/verified.json --out outputs/lab4-demo
```

阅读 `outputs/lab3-replay/errors.jsonl` 追溯错误，再打开 `outputs/lab4-demo/logs.jsonl` 检查同一道题的候选、加分和证据位置。离线模式只评估检索。可从 F01 入手。重复出现的索引条目占据向量前列，核验过的原文段落经过加分后进入 Top-3。要比较实际回答和拒答，使用[实验 4 运行说明](../../exp04-evidence-assisted-rag/README.md)配置模型与评分。
