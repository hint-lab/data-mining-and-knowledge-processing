# Data-mining-and-knowledge-processing

上海大学《数据挖掘与知识处理》课程实验参考代码 / Data Mining and Knowledge Processing Experiment Course Reference Code, CES, Shanghai Univ.

## 2026 秋季实验

- [实验1：词向量表示与相似度分析](2026-autumn/exp01-word2vec/README.md)：完整参考代码，包含训练数据准备、两个窗口对照、近邻与词对分析、PCA/t-SNE图，以及供TextCNN使用的词表和Embedding导出。
- [实验2：基于 TextCNN 的情感分类](2026-autumn/exp02-textcnn/README.md)：比较随机词嵌入和实验 1 的 Word2Vec 初始化，输出训练曲线、测试指标和误判样本。
- [实验3：医学文档实体与关系抽取](2026-autumn/exp03-medical-knowledge-extraction/README.md) · 在同一模型、资料和黄金标注上比较 Prompt A/B，人工核验后导出带来源的三元组。[课件](2026-autumn/exp03-medical-knowledge-extraction/slides.pdf)
- [实验4：抽取结果辅助的文档问答系统](2026-autumn/exp04-evidence-assisted-rag/README.md) · 读取实验 3 核验结果，共享 Top-10 召回，对照两路 Top-3 和引用。[课件](2026-autumn/exp04-evidence-assisted-rag/slides.pdf)
- [实验 3 → 4 离线贯通样例](2026-autumn/examples/knowledge-rag/README.md)包含虚构段落、提示词回放数据、人工核验示例和 20 道测试题。

实验1的演示数据是人工编写的合成数据，只用于检查程序流程。正式实验请按说明获取并固定训练数据；不要用开发集或测试集训练词向量。

## 项目简介 / Project Description

本仓库包含数据挖掘与知识处理课程的实验参考代码。这些代码示例旨在帮助学生更好地理解和实践课程中的重要概念。

This repository contains reference code for the Data Mining and Knowledge Processing course labs. These code examples are designed to help students better understand and practice key concepts covered in the course.

## 内容说明 / Contents

- 实验代码示例 / Lab code examples
- exp01-data-preprocessing: 文本数据预处理与词向量训练实验 / Text Data Preprocessing and Word2Vec Training
  - 使用word2vec模型进行词向量训练
  - 文本数据预处理流程实现
  
- exp02-sentiment-classificationn: 情感分类实验 / Sentiment Classification
  - 基于BERT的情感分类模型
  - 基于Qwen2.5的情感分类模型
  - 包含训练数据集样例
  
- exp03-medical-knowledge-graph: 医疗知识图谱构建 / Medical Knowledge Graph Construction
  - 实体识别与关系抽取
  - Neo4j知识图谱存储
  - 包含数据处理和图谱导入脚本

- exp04-easy-rag-system: 医疗检索增强生成系统 / Medical Retrieval-Augmented Generation System
  - 基于 Milvus Lite 的向量数据库存储
  - 利用预训练语言模型进行文本嵌入和问答生成
  - HTML 文本预处理与分块
  - 支持中文医疗问题查询和回答
  - 包含完整的 Streamlit 可视化界面

- 数据集样例 / Dataset samples
- 实验指导文档 / Lab guidance documents

## 使用说明 / Usage

1. 克隆仓库 / Clone the repository
2. 按照实验指导运行相应代码 / Run the code according to lab instructions
3. 参考代码仅供学习，请勿直接抄袭 / Reference code is for learning purposes only, do not copy directly

## 注意事项 / Notes

本代码仅供学习参考，请确保理解代码原理后独立完成实验。

This code is for reference only. Please ensure you understand the principles and complete the labs independently.
