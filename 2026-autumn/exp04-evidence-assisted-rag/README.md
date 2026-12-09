# 实验 4　抽取结果辅助的文档问答系统

第 15–16 周。对同一个问题分别走普通 RAG 和知识辅助 RAG，比较同一批候选如何进入上下文，并用原文证据解释答案和排序变化。[参考课件](slides.pdf)

## 先跑离线样例

用 Python 3.12 按[实验 3 → 4 样例](../examples/knowledge-rag/README.md)运行。离线模式以字符特征余弦提供可复现的基础检索，可检查共享候选、加分和证据 Recall@3，无需模型凭据。未生成答案时，回答准确度和正确拒答率显示为未计分。

两路共用文档、段落编号、索引、检索 Top-10、上下文 Top-3、生成模型与提示词。A 按余弦相似度排序。B 只在这 10 条中给命中已核验记录的段落加分。加分上限为配置的 `--boost`，同一段落匹配多个实体也不会叠加到超出上限。没有命中时，B 复用 A 的排序。

## 启动课堂界面

在仓库根目录运行。这里沿用实验 3 核验后生成的 `verified.json`，也可传 JSONL 或 CSV。段落输入可带 `source_url`，界面会在原文展开区显示文献链接。

```bash
samples=2026-autumn/examples/knowledge-rag
lab4=2026-autumn/exp04-evidence-assisted-rag

python -m pip install -r "$lab4/requirements.txt"
python -m streamlit run "$lab4/app.py" -- \
  --paragraphs "$samples/paragraphs.jsonl" \
  --evidence outputs/lab3-reviewed/verified.json
```

输入新问题后，在两栏展开 `doc_id/para_id` 对照原文。课堂汇报时任选一条核验过的记录，指出命中实体、原始名次、知识加分和最后进入上下文的位置。再找一题观察同义词、实体歧义或候选里根本缺少证据时发生什么。

## 使用 PPT 指定的向量检索和生成模型

向量后端设置为 `--backend milvus` 时，使用 BGE-M3 的 1024 维密集向量和 Milvus Lite 的余弦检索。首次运行需要下载模型。纯 CPU 可用，速度取决于模型和语料大小。Milvus Lite 3 会在指定的 `.db` 路径下存放本地索引，请使用新的索引路径运行今年的实验。[BGE-M3 模型说明](https://huggingface.co/BAAI/bge-m3) · [Milvus Lite 文档](https://milvus.io/docs/milvus_lite.md)

把模型服务的 API 根地址填到 `LAB_LLM_BASE_URL`，令牌放到 `LAB_LLM_API_KEY`。根地址通常以 `/v1` 结束，脚本会附加 `/chat/completions`。选择自己有权限使用的模型名。只将可用于教学的资料发送给所选服务。

```bash
export LAB_LLM_BASE_URL=http://127.0.0.1:8000/v1
LAB_MODEL=你的模型名
# 需要鉴权的服务请在本机设置 LAB_LLM_API_KEY。
python "$lab4/run_lab.py" \
  --backend milvus --milvus-path outputs/lab4-index.db \
  --paragraphs "$samples/paragraphs.jsonl" \
  --questions "$samples/questions.jsonl" \
  --evidence outputs/lab3-reviewed/verified.json \
  --model "$LAB_MODEL" --out outputs/lab4-formal
```

## 评测与实验报告

按 PPT 固定 12 道事实题、4 道跨段题和 4 道无答案题。冻结题干、参考段落和候选参数，再运行双轨。在 `logs.jsonl` 中核对两路的候选分数、命中段落、答案、引用和回退状态。

- **证据 Recall@3**对每道可回答题计算进入 Top-3 的参考段落比例，再按题求平均。跨段题命中一半证据会得到部分分。
- **回答准确度**由人工对照原文判定。在评分 JSONL 中写入 `{"id":"F01","track":"baseline","correct":true}`。链路取 `baseline` 或 `enhanced`，待评题留空或填 `null`。
- **正确拒答率**在无答案题上检查模型是否输出规定的「资料不足，无法回答」。报告里同时显示已评分数与应评分数。

人工评分后可基于冻结日志重新汇总，无需重跑模型：

```bash
python "$lab4/run_lab.py" evaluate \
  --logs outputs/lab4-formal/logs.jsonl --questions "$samples/questions.jsonl" \
  --grades outputs/lab4-formal/grades.jsonl --out outputs/lab4-reviewed
```

交付时保留逐题对照，再选改善、无改善或干扰的案例解释原因。图数据库、图遍历和更换切分长度可作为受控拓展。
