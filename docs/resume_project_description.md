# 简历项目描述

## 2行极简版

基于166,793条大模型对话消息完成嵌套数据重构、用户行为 EDA 与8,691条初始 Prompt 的 BGE-M3 预测主题分析。通过非参数检验、可解释 Logistic Regression 和重复 Prompt 稳健性分析发现主题间多轮倾向存在差异，但效应量及总体解释度较低。

## 标准简历版

- 使用 pandas 将嵌套 JSON/JSONL 对话重构为166,793条消息和9,583条对话的消息级/对话级数据集，构建轮数、角色消息数、文本长度等行为特征。
- 对8,691条有效初始 Prompt 使用冻结的 BGE-M3 多语言类别原型相似度生成10类预测主题，并通过 token 截断记录、checkpoint 和低 margin 抽样保证流程可复现。
- 使用 Kruskal–Wallis、Dunn/BH 和 Logistic Regression 分析主题与多轮交互的关联；`AI_Prompt_Engineering`、`Programming_Technical` 多轮率约76%，调整后 OR 分别为1.654和1.626。
- 通过高置信样本、HC3稳健标准误、截断排除及重复 Prompt 去重验证结论；同时报告 ε²=0.002533、pseudo R²=0.0116，避免夸大统计显著性。

## 偏数据分析岗位版

- 从嵌套对话数据完成清洗、长表重构、聚合指标和质量校验，沉淀消息级、对话级和主题行为分析表。
- 针对明显偏态和长尾的对话轮数，采用中位数、分位数、P99展示截断和 Kruskal–Wallis，而非直接依赖均值与 ANOVA。
- 建立可解释 Logistic Regression，控制 Prompt 长度、语言及结构特征，输出 OR、95% CI、p-value、HC3标准误、VIF、AIC与伪 R²。
- 设计全量/去重与高置信敏感性分析，确认主要 OR 方向稳定，同时识别总体实际效应较小。

## 偏 AI 数据 / NLP 岗位版

- 比较 Sentence Embedding + K-Means 与多语言类别原型方法，基于可解释性和稳定性选择冻结的 `BAAI/bge-m3` 预测主题方案。
- 为10类用户意图设计多语言正向、边界和典型任务原型，使用 L2 归一化 cosine similarity 与 top-2 mean scoring，并限制为少量高精度规则。
- 在8,691条 Prompt 上实现 token-aware truncation、重复文本 embedding 复用和 checkpoint 断点续跑，保留分类 margin 与 matched prototype 供质量审核。
- 明确区分模型预测主题与人工真实标签，并通过 margin、语言分层、重复 Prompt 和截断样本分析评估分类不确定性对行为结论的影响。
