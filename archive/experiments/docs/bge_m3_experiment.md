# Baseline 2：BGE-M3 多语言原型相似度实验

本实验是独立的模型对比，不修改 MiniLM V1/V2、原有类别原型、规则或既有预测。模型固定为 `BAAI/bge-m3`，10 类标签不变。

## 预注册设计

- 加载方式：环境未安装 `FlagEmbedding`，因此按实验协议使用 `sentence-transformers`；实际版本、模型 revision、设备和维度由运行后的 `run_metadata.json` 记录。
- 类别得分：在查看人工 Holdout 标签前固定为方法 B，即每类相似度最高的两个原型取平均。方法 A 不用于 Holdout 选优。
- 向量：Prompt 和所有原型统一进行 L2 normalization，以点积计算 cosine similarity。
- reduced rules：仅保留明确翻译结构、明确代码生成/调试、明确文本转换、明确创意写作四组高精度规则。辅助字段不覆盖类别。
- 截断：先用模型 tokenizer 计算真实 token 数；超过真实最大长度时按 token ID 截断，记录截断前 token 数、`was_truncated` 和删去的 token 数，不按字符截断。
- 初始 batch size 为 2；首次 CPU 运行在第一个 batch 退出后按协议降为 1，并以 batch size 1 完成实验。设备无 CUDA，因此使用 CPU，未更换模型。

环境检查显示 `torch`、`transformers`、`sentence-transformers`、`pandas`、`numpy` 和 `scikit-learn` 已存在，`FlagEmbedding` 缺失。如需安装官方加载库，可单独执行：

```powershell
py -3.13 -m pip install -U FlagEmbedding sentence-transformers transformers
```

本次不为切换加载器而升级现有核心包，避免依赖冲突。

## 数据隔离与泄漏防护

预测脚本通过 `usecols` 只读取 `conversation_id` 和 `first_prompt`，不读取 `human_primary_category` 或 `review_comment`。原型在运行时与 Holdout Prompt 做规范化后的完全匹配检查；规则不含 `conversation_id`、完整 Prompt 或样本特例。人工标签仅由评估脚本在预测结果已经落盘后读取。任何 Holdout 结果都不得用于回改原型、规则、得分方法或 batch 配置。

## 运行

```powershell
py -3.13 -X utf8 src/classify_with_bge_m3.py
py -3.13 -X utf8 src/evaluate_bge_m3_holdout.py
```

预测、无标签比较和运行元数据写入 `data/processed/model_comparison/bge_m3/`。人工完成文件不存在或不完整时，评估脚本只提示并退出，不生成虚假准确率。图表写入 `images/model_comparison/bge_m3/`。

## 本次运行记录

- 模型 revision：`5617a9f61b028005a4858fdac845db406aefb181`
- 实际加载器：`sentence-transformers 5.6.0`（`FlagEmbedding` 未安装）
- 设备：CPU；PyTorch `2.13.0+cpu`
- batch size：1
- embedding 维度：1024
- 最大输入长度：8192 tokens
- 归一化：L2 normalization
- 文本处理：按 tokenizer token ID 截断，不按字符截断
- 最终复现运行时间：123.29 秒
- token 数：最大 76,049，P95 561.50，P99 2,599.91
- 截断：1 条；该条保留截断前 token 数并记录 `was_truncated` 和 `truncated_token_count`

100 条中，BGE-M3 与 MiniLM V2 相同 41 条、不同 59 条，变化率 59%。`Translation_Language` 预测数从 16 降至 6，`Other_Unclear` 均为 6；多语言子集中变化 17 条，P95 长文本子集中变化 4 条。Reduced strong rules 在本批数据中未命中，100 条均由 `bge_m3_similarity` 决定。

人工完成文件尚不存在，因此没有计算 Accuracy、Macro-F1、Kappa 或任何标签子集指标。翻译类预测减少不能在无标签条件下直接表述为“误判减少”。同时，`Advice_Planning` 从 4 增至 20，`AI_Prompt_Engineering` 从 14 增至 23，是等待人工标签验证的潜在新偏置，而不是已经确认的错误模式。实验参数和输出现已冻结，不根据这些 Holdout 分布回调原型或规则。
