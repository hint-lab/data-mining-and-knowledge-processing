# 实验 3 · 医学文档实体与关系抽取

本实验把段落整理成可核查的实体关系记录。用两版提示词对照，检验逐字引证的要求会怎样影响抽取结果。实验四只使用人工核验后的记录。

## 第一步　做关系判别短练习

在仓库根目录运行。Python 3.10 或以上，离线部分只用标准库。

```sh
lab=2026-autumn/exp03-medical-knowledge-extraction
python3 "$lab/run_lab.py" exercise
```

先给五个指定实体对选关系。用 `exercise --answers` 提交逗号分隔的答案。关系分类已经给定两个实体。完整抽取还需识别实体的边界、确定关系方向，并检查原文证据。

## 第二步　比较 A/B

### 离线回放

共享样例由人工模拟，共有 12 份虚构小文档。A/B 文件演示常见错误，结果只用来验证评测流程。样例不含真实病例。

```sh
lab=2026-autumn/exp03-medical-knowledge-extraction
demo=2026-autumn/examples/knowledge-rag
out="$lab/outputs/demo"

python3 "$lab/run_lab.py" replay \
  --source "$demo/paragraphs.jsonl" --gold "$demo/gold.jsonl" \
  --predictions-a "$demo/predictions-a.jsonl" \
  --predictions-b "$demo/predictions-b.jsonl" --output-dir "$out"
```

### 模型实跑

按实验课件准备 10–15 篇公开摘要，保留段落位置并构建同一个人工黄金集。显式配置课程允许使用、兼容 Chat Completions 的模型服务后，运行 `extract`。代码交替请求 A/B，每段使用同一模型、同一温度、同一原文。B 比 A 增加逐字引用及无证据时省略该关系的要求。

```sh
export LAB_LLM_BASE_URL=http://127.0.0.1:8000/v1
# 如服务要求鉴权，从本机环境设置 LAB_LLM_API_KEY。
python3 "$lab/run_lab.py" extract \
  --source "$lab/data/paragraphs.jsonl" --gold "$lab/data/gold.jsonl" \
  --model '你的模型名称' --output-dir "$lab/outputs/model-ab"
```

API 请求会把输入段落送到所配置的模型服务。只使用已获准发送的公开或虚构材料。运行结果和 API 密钥保留在本地。

### 三种输入行

- 原始段落行含 `doc_id`、`para_id`、`text`。同一文档内的段落编号唯一。
- 黄金集和 A/B 三元组行含 `doc_id`、`para_id`、`head`、`head_type`、`relation`、`tail`、`tail_type`、`evidence`。头尾类型为 `疾病`、`药物`、`基因`，基因变体归入基因类。关系为 `治疗`、`抑制`、`诱发`、`突变`。黄金集中的关系需要提供原句。A/B 输出中的缺证据、非法标签、无效位置会进入错误诊断。
- 独立实体可另写一行 `doc_id`、`para_id`、`entity`、`entity_type`。没有独立行时仍从三元组的端点统计实体。

原文明示否定、条件或推测时，人工标注先判断课程字段能否表达这些限定。无法表达时跳过关系，可保留实体行。黄金集按段落精确匹配，实体按名称与类型匹配，三元组按方向、头、关系、尾匹配。相同记录在 P/R/F1 中去重。非法关系仍保留在错误明细，非法比例按模型输出的原始三元组行计算。

查看 `metrics.json` 中 A/B 的实体及三元组 Precision、Recall、F1，以及非法关系比例、无证据数和溯源检查未通过数。无预测或无参考项时，相应比率记 0。语法错误的模型响应会另外计数。用 `errors.jsonl` 对照原文，记录至少五条错误及原因。证据逐字匹配通过后，仍需要人工判断原句是否支持这一关系。实跑时还可查看两版提示词、原始响应和运行元数据。

## 第三步　人工核验并交接实验四

复制输出的 `review_candidates.jsonl` 供组员标注。每条待核验候选带有来源提示词版本和原文位置。对照原文核查头尾边界、关系方向、否定、条件和猜测，再把通过的记录改为 `已核验`。待核验记录可保留在工作表中。实跑时使用小组的核验表，下面用人工标注的虚构样例复现导出。

```sh
python3 "$lab/run_lab.py" verify \
  --source "$demo/paragraphs.jsonl" --review "$demo/review.jsonl" \
  --output-dir "$out"
```

生成 `verified.jsonl`、`verified.json` 和 `verified.csv`。每条记录仅包含 `head`、`relation`、`tail`、`doc_id`、`para_id`、`evidence`、`verification`。只有人工标记为 `已核验` 且合法、位置有效、证据逐字存在并包含头尾实体的记录进入这三份文件。若已核验行校验报错，先修正核验表，再重新导出。实验四读取 `verified.jsonl` 和同一份段落源。

## 本地测试

```sh
python3 -m unittest discover -s 2026-autumn/exp03-medical-knowledge-extraction
```
