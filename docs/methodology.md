# Methodology

## Research design

The unit of analysis is a conversation. The outcome is whether a valid conversation is multi-turn (`conversation_rounds >= 2`). The main explanatory variable is a frozen BGE-M3 prototype-similarity predicted topic. The study estimates associations and does not identify causal effects.

## Data reconstruction

Nested JSON/JSONL records are expanded into a message-level long table while preserving conversation ID, role, order, and text. Message records are aggregated into conversation-level features including rounds, total messages, role counts, character totals, and average role-level message lengths. The first valid user message becomes the initial Prompt.

The source contains 166,793 reconstructed messages and 9,583 conversations. Records without a valid initial user Prompt are excluded from topic analysis, leaving 8,691 valid conversations.

## Exploratory analysis

Conversation depth is strongly right-skewed, so analysis reports medians and upper quantiles alongside means. P99 caps are used only for display; long-tail observations are not removed from statistical analysis.

Initial Prompt length has near-zero correlation with conversation rounds. Sentence embeddings and K-Means are therefore used to explore semantic structure. K-Means clusters are not treated as final topics because they depend on K, geometry assumptions, and post-hoc interpretation.

## Frozen predicted-topic method

- Model: `BAAI/bge-m3`
- Revision: `5617a9f61b028005a4858fdac845db406aefb181`
- Loader used in the completed run: Sentence Transformers
- Frozen classifier SHA-256: `3400C1A2B6F5092596563DE824331FCFA65E435F67607B4F438D6516AE17120D`
- Embedding dimension: 1,024
- Maximum input: 8,192 tokens
- Device/batch in the completed run: CPU / 1
- Normalization: L2
- Score: mean of each category's two highest prototype similarities

Ten categories use multilingual positive, boundary, and task prototypes. Reduced rules cover only explicit high-precision translation, coding, transformation, and creative-writing structures. Auxiliary language/AI/role-play fields do not override the primary category.

Repeated Prompt text is embedded once for efficiency and mapped back to every conversation. This does not remove conversation observations. Token counts are computed before tokenizer-based truncation, and truncation metadata is retained.

## Behavior comparisons

Each predicted category is summarized using conversation count/share, multi-turn rate, mean/median/P75/P90 rounds, median messages, Prompt length, and assistant-response measures.

Kruskal–Wallis tests the null that category round distributions are identical. When significant, Dunn pairwise rank comparisons use Benjamini–Hochberg correction. Epsilon-squared accompanies p-values to quantify practical effect.

## Logistic Regression

The binary outcome is multi-turn conversation. Predictors include:

- predicted category (`Knowledge_Explanation` reference),
- `log1p(first_prompt_length)`,
- detected language,
- question mark,
- code marker,
- URL,
- numeric content.

Results include coefficients, odds ratios, 95% confidence intervals, p-values, AIC, McFadden pseudo R², convergence/separation checks, predicted-probability range, VIF, and HC3 robust standard errors.

## Robustness

1. Retain the top 75% of samples by similarity margin.
2. Exclude token-truncated samples.
3. Normalize whitespace, deduplicate exact normalized Prompt text, and retain the minimum conversation ID.
4. Compare full and deduplicated rankings, effect sizes, OR direction, and significance.

No model, prototype, rule, or threshold is modified after full-data results are inspected.
