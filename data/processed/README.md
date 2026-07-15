# Processed Data

Full processed CSV and embedding files remain local and are ignored by Git. Small redacted examples and compact final tables are published in `portfolio_samples/`.

## Main local tables

| Table | Grain | Key fields |
|---|---|---|
| `messages.csv` | One row per message | `conversation_id`, message order, role, message text |
| `conversation_features.csv` | One row per conversation | message counts, rounds, role-level character totals and averages |
| `bge_m3_full/prompt_categories_bge_m3.csv` | One row per valid conversation | first Prompt, predicted topic, scores, margin, prototype, language, token/truncation metadata |
| `bge_m3_full/topic_behavior_dataset.csv` | One row per valid conversation | predicted topic joined with conversation behavior and structural features |
| `bge_m3_full/topic_behavior_summary.csv` | One row per predicted topic | counts, shares, multi-turn rates, medians and quantiles |
| `bge_m3_full/logistic_robust_results.csv` | One row per model term | coefficient, HC3 standard error, OR, confidence interval and p-value |
| `bge_m3_full/robustness_analysis.csv` | One row per analysis/category | full, high-confidence and no-truncation summaries |

## Portfolio samples

- `messages_sample.csv`: redacted/truncated message-level example rows.
- `conversation_features_sample.csv`: conversation-level feature examples.
- `prompt_categories_sample.csv`: redacted/truncated frozen prediction examples.
- `topic_behavior_summary.csv`: complete compact topic summary.
- `logistic_regression_results.csv`: complete compact HC3 model table.
- `robustness_analysis.csv`: complete compact robustness table.

Text samples replace email addresses with `[REDACTED_EMAIL]` and URLs with `[REDACTED_URL]`, and cap displayed text length. These samples are for schema demonstration, not model evaluation.
