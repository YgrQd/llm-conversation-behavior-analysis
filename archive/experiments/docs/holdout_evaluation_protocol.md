# V2 独立 Holdout 评估协议

## 目的

V2 在 100 条开发集上的准确率为 99%，Cohen's Kappa 为 0.9886。但这批样本参与了错误诊断、关键词规则和类别边界的优化，因此该结果反映的是开发集拟合表现，不能作为无偏的最终泛化能力评价。

独立 Holdout 测试用于评估冻结分类器在未参与设计的数据上的表现。Holdout 共 100 条，其 `conversation_id` 与开发集无重叠，且在 V2 规则冻结前未用于规则设计或类别优先级调整。

完整性审计确认 `conversation_id` 交集为 0、Holdout 人工标签均为空；但也发现 3 个 Holdout `first_prompt` 文本与开发集文本完全相同（形成 4 组跨集合 ID 对）。这不构成人工标签列被复制到 Holdout，预测流程也未读取开发集人工标签，但构成内容层面的潜在泄漏风险。为避免查看测试内容后重选样本，本次不替换这些记录；最终报告必须披露该限制，并可同时提供包含全部 100 条的主结果与排除这 3 条重复文本后的敏感性结果。排除规则必须在揭示 Holdout 人工标签前锁定。

## V2 冻结记录

- 冻结日期：2026-07-15（Asia/Shanghai）
- 冻结文件：`src/label_prompt_sample_v2_frozen.py`
- 原始文件：`src/label_prompt_sample_v2.py`
- 两个文件冻结时的 SHA-256：`B9753E449C042128CACD2584D184CBF71277213254944528562DC7A6E85F25AF`
- 模型配置：`all-MiniLM-L6-v2`，`local_files_only=True`
- 随机种子配置：`42`

冻结后不得根据 Holdout 内容修改 `CATEGORY_PROTOTYPES`、`strong_rule`、弱规则、辅助规则、关键词、类别优先级，或增加面向具体 Prompt / `conversation_id` 的规则。Holdout 预测必须由冻结文件产生。

## 独立人工审核

人工审核使用 `data/processed/prompt_label_review_holdout_100_for_human_review.csv`。审核者应阅读 `first_prompt`，依据既定类别定义独立填写 `human_primary_category`，不能把 `v2_primary_category` 复制为人工标签，也不能使用 V2 预测、Sentence Embedding 或关键词规则推断人工标签。

建议先独立填写全部 `human_primary_category`，再比较 `v2_primary_category` 并填写 `is_correct`、`error_type` 和 `review_comment`。为降低锚定偏差，更严格的做法是审核时隐藏 `v2_primary_category`，完成并锁定人工标签后再揭示预测列。

只有在 100 条人工标签全部独立完成并锁定之后，才能计算 Holdout Accuracy 和 Cohen's Kappa。在此之前不得报告或推断 Holdout 准确率。
