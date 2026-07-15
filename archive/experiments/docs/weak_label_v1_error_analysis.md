# 弱标注 V1 错误诊断与 V2 规则优化

## 1. 数据与验证范围

本轮使用 `data/processed/prompt_label_review_100_human_completed.csv` 中的 100 条人工审核记录。`human_primary_category` 仅作为参考标签读取，脚本没有修改该字段。

审核文件验证结果：

- 文件成功读取，共 100 条记录；
- `human_primary_category` 无缺失，且全部属于规定的 10 类；
- `conversation_id` 无重复；
- `is_correct` 与 `weak_primary_category == human_primary_category` 的计算结果完全一致；
- 不一致清单为空，结果保存于 `data/processed/weak_label_evaluation/is_correct_inconsistencies.csv`。

## 2. V1 效果

V1 总体准确率为 50.00%，Cohen's Kappa 为 0.4377。Kappa 表明 V1 与人工标签只有中等一致性，当前结果不适合直接扩展到全部 8,691 条 Prompt。

主要问题如下：

| 指标 | 结果 |
|---|---:|
| Programming_Technical 召回率 | 76.19% |
| Business_Marketing 召回率 | 44.44% |
| Writing_Creation 召回率 | 66.67% |
| Knowledge_Explanation 召回率 | 7.14% |
| Education_Academic 召回率 | 21.43% |
| Translation_Language 召回率 | 100.00% |
| Text_Transformation 召回率 | 25.00% |
| Advice_Planning 召回率 | 80.00% |
| AI_Prompt_Engineering 召回率 | 88.89% |
| Other_Unclear 召回率 | 57.14% |

V1 最常见的错误组合是 `Knowledge_Explanation -> Other_Unclear`（5 条）、`Education_Academic -> Programming_Technical`（4 条）和 `Education_Academic -> Translation_Language`（4 条）。这里箭头左侧为人工标签，右侧为 V1 标签。

人工填写的错误类型包括：类别边界重叠 21 条、语义理解错误 13 条、多语言错误 7 条、关键词误导 7 条、上下文不足 2 条，另有 50 条正确。

V1 的启发式置信度没有良好校准：`high` 组准确率为 64.29%，`medium` 组为 27.59%，`low` 组为 40.00%。因此该字段不能被解释为真实概率。

## 3. V1 技术逻辑诊断

### 3.1 类别原型

V1 将每类的三段 prototype 拼接成一个长文本，再为每类生成一个向量。该方法存在三个问题：

1. 同一向量同时混合正例、任务说明和邻近类别，类别中心过于宽泛；
2. `Education_Academic`、`Knowledge_Explanation`、`Advice_Planning` 都包含 explain/help/guidance 等相似表达；
3. `Business_Marketing`、`Text_Transformation` 和 `Writing_Creation` 都包含 create/write/content，难以区分“从零生成”和“处理已有材料”。

### 3.2 无条件规则覆盖

V1 的 `rule_override()` 按固定 if-else 顺序返回类别。一旦匹配，语义相似度不再参与最终决策。

- `AI_Prompt_Engineering` 位于最前，只要出现 ChatGPT、OpenAI、GPT、LLM 等词就覆盖主要任务；
- `Programming_Technical` 位于教育规则之前，Python、React、code、class 等宽泛词会覆盖课程和作业语境；
- `Translation_Language` 把 `in English`、`in Chinese` 等输出语言要求当作主任务；
- `Text_Transformation` 要求文本较长且命中少数动词，遗漏了推荐信、表格、基于网页整理等任务；
- `Knowledge_Explanation` 没有专门的 override 规则，只能依赖相似度，因此 100 条中 V1 仅预测出 1 条该类别。

在这 100 条审核数据中，各 V1 预测类别的规则覆盖占比为：

| V1 类别 | 规则覆盖占比 |
|---|---:|
| Programming_Technical | 95.65% |
| AI_Prompt_Engineering | 80.00% |
| Translation_Language | 70.00% |
| Writing_Creation | 66.67% |
| Advice_Planning | 44.44% |
| Education_Academic | 42.86% |
| Business_Marketing | 28.57% |
| Text_Transformation | 10.00% |
| Other_Unclear | 8.33% |
| Knowledge_Explanation | 0.00% |

这解释了为什么 V1 同时出现两类问题：技术、AI 和翻译类别被关键词过度触发；知识解释、文本转换和商业任务则过度依赖不稳定的向量相似度。

### 3.3 典型边界错误

- 输出语言不等于翻译：`Please answer in English` 只决定 `output_language`，不改变营销、教学或总结等主任务。
- AI 主题不等于 Prompt Engineering：总结 OpenAI 文章属于文本转换，写 OpenAI 科幻故事属于创意写作，编写 OpenAI API 代码属于技术实现。
- 技术词不等于技术交付：课程、作业、教学设计和学术实验优先识别教育语境；明确代码实现或调试才归技术类。
- 一般解释不等于上下文不足：`What is...`、`How does... work?`、概念名词和事实问题应优先考虑知识解释。
- 已有材料与从零创作不同：总结、改写、提取、制表、推荐信和基于材料的邮件属于文本转换；故事、诗歌、剧本和世界观创作属于创意写作。

## 4. V2 设计

V2 在 `src/label_prompt_sample_v2.py` 中实现，保留 V1 脚本用于复现。分类过程分为三层：

1. `strong_rule`：只处理低歧义任务表达，例如明确翻译、代码实现、课程作业、总结已有文本或 Prompt 设计；
2. `weak_rule`：Python、marketing、help、ChatGPT 等单独出现时只为相应类别增加 0.035 分，不直接覆盖；
3. `auxiliary_rule`：输出语言单独写入 `output_language`，不参与主类别决策。

每个类别使用三个独立 prototype。模型分别编码每个 prototype，类别得分取该类多个 prototype 的最大相似度，而不是先拼接为一个长文本。这样可保留不同正例表达，并通过 prototype 中的边界描述减少相邻类别重叠。

V2 还加入以下通用边界：

- 文本转换和教学主任务可优先于嵌套在后文中的翻译要求；
- 明确课程、作业和教学语境优先于单独技术词；
- 明确提供代码并要求修改时优先技术任务，避免代码正文中的 `class`、`student` 等词误触发教育类；
- AI 只有在模型使用、Prompt 设计、能力限制和非代码 AI 工作流是主要意图时才作为主类；
- 知识问题增加英语、中文、韩语、西班牙语等常见问句模式；
- `Other_Unclear` 仅处理寒暄、孤立标题、上下文占位和确实无法确定交付物的文本。

## 5. V2 开发集结果

同一批 100 条上的 V2 准确率为 99.00%，Cohen's Kappa 为 0.9886，比 V1 提高 49.00 个百分点。共修改 50 个标签，其中 49 个 V1 错误被修复，没有将原本正确的样本改错，仍有 1 条错误。

剩余错误来自 `Text_Transformation` 与 `Education_Academic` 的边界：Prompt 要求根据学生表现写表扬文字，但同时包含 homework 和 class 等教育场景词。V2 将场景误当成主要任务，说明“文本交付物”和“内容发生场景”的区分仍需独立审核数据验证。

## 6. 防止过拟合与适用限制

代码检查确认：

- V2 没有使用 `conversation_id` 进行分类；
- 没有保存或比较完整 Prompt；
- 没有为某一条样本写入人工标签；
- 规则围绕任务动词、交付物、上下文和类别边界设计；
- 598 条原始弱标签和 8,691 条全量 Prompt 均未被 V2 覆盖或扩展标注。

但必须明确：这 100 条数据既参与错误分析，也参与规则优化，因此 99.00% 是开发集表现，不是无偏泛化准确率。较高结果很可能包含开发集适配效应，不能用于宣称 V2 已达到生产级质量。

已从剩余 498 条未参与规则设计的样本中，以 `random_state=42` 抽取独立 100 条，保存为 `data/processed/prompt_label_review_holdout_100.csv`。该文件的人工标签、正确性、错误类型和审核说明均为空；其 Prompt 文本没有用于 V2 规则优化、指标计算或后续调整。

只有完成人工 holdout 审核，并确认准确率、Kappa、各类别召回率和置信度表现仍然稳定后，才适合讨论是否扩展到全部 8,691 条 Prompt。
