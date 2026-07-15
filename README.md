# LLM Conversation Behavior Analysis

> Analyze how different Prompt topics are associated with conversation depth using **166,793 ChatGPT messages**.

中文名称：**基于大模型对话数据的用户行为分析与 Prompt 主题挖掘**

This portfolio project reconstructs nested LLM conversations, explores user interaction behavior, assigns interpretable multilingual Prompt topics with a frozen BGE-M3 prototype classifier, and tests whether predicted topics are associated with multi-turn conversation patterns.

**Main conclusion:** *In the BGE-M3 predicted topic partition, different Prompt categories show different multi-turn interaction tendencies, but the practical effect size and overall explanatory power are limited.*

## Project Background

LLM products support both one-shot questions and extended collaboration. Understanding how a conversation starts—and whether different task types tend to continue—can inform product analytics, context management, and interaction design. The project focuses on rigorous association analysis rather than causal claims or classifier benchmarking.

## Core Research Question

**Do different types of initial Prompts exhibit different conversation depth and multi-turn interaction patterns?**

Supporting questions include:

- Which predicted Prompt topics are most common?
- Which categories show higher multi-turn rates and typical depth?
- Do topic associations remain after controlling for Prompt length, detected language, and structural features?
- Are findings robust to uncertain classifications, long inputs, and repeated Prompt text?

## Data at a Glance

| Messages | Conversations | Valid initial Prompts | Predicted topics |
|---:|---:|---:|---:|
| **166,793** | **9,583** | **8,691** | **10** |

The raw source uses nested conversation records. It is transformed into a message-level table and a conversation-level feature table. Full raw and processed datasets are not committed because of size and data-governance considerations; small redacted samples are provided in [`data/processed/portfolio_samples/`](data/processed/portfolio_samples/).

## Project Pipeline

![Project pipeline](images/workflow/project_pipeline.png)

```text
Raw nested conversations → JSON parsing → Message reconstruction
→ Conversation feature engineering → Behavior EDA → Initial Prompt analysis
→ Sentence embeddings → K-Means exploration → BGE-M3 prototype classification
→ Topic behavior analysis → Logistic regression → Robustness analysis
```

## Tech Stack

- **Data:** Python, pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **NLP:** Sentence Transformers, Transformers, `BAAI/bge-m3`
- **Exploration:** K-Means, silhouette score, cosine similarity
- **Statistics:** SciPy, statsmodels, Kruskal–Wallis, Dunn/BH, Logistic Regression, HC3 robust SE
- **Reproducibility:** Jupyter, frozen classifier hash, model revision, token-aware truncation, checkpoint resume

## Key Results

- **72.53%** of valid conversations are multi-turn.
- Median user Prompt length is **73 characters**; median assistant response length is **449 characters**.
- Initial Prompt length has near-zero correlation with conversation rounds.
- `AI_Prompt_Engineering` and `Programming_Technical` show multi-turn rates around **76%**.
- Adjusted ORs versus `Knowledge_Explanation` are **1.654** for AI Prompt Engineering and **1.626** for Programming/Technical.
- Topic distributions differ statistically, but the full-sample effect is very small: **p=0.000297, ε²=0.002533**.
- Overall explanatory power is limited: **McFadden pseudo R²=0.0116**.

These are adjusted associations, not causal effects.

## Final Visuals

### Predicted Topic Distribution

![Predicted topic distribution](images/final/03_predicted_topic_distribution.png)

### Multi-turn Rate by Predicted Topic

![Multi-turn rate](images/final/04_multi_turn_rate_by_topic.png)

### Adjusted Odds Ratios

![Adjusted odds ratios](images/final/07_logistic_odds_ratios.png)

### Duplicate-Prompt Robustness

![Deduplication robustness](images/final/08_deduplication_robustness.png)

See all eight figures in [`images/final/`](images/final/).

## Method

1. Parse nested JSON/JSONL and reconstruct ordered message-level records.
2. Aggregate conversation rounds, role counts, character lengths, and the first user Prompt.
3. Explore shallow Prompt features and semantic structure with Sentence Embeddings and K-Means.
4. Use the frozen `BAAI/bge-m3` revision `5617a9f61b028005a4858fdac845db406aefb181` with multilingual category prototypes, L2-normalized cosine similarity, top-2 prototype averaging, and reduced high-precision rules.
5. Compare predicted topics using long-tail-aware descriptive statistics, Kruskal–Wallis/Dunn, and interpretable Logistic Regression.

K-Means is retained as exploratory analysis; its clusters are not presented as final business topics. BGE-M3 outputs are **predicted topics**, not human ground-truth labels. See [`docs/methodology.md`](docs/methodology.md).

## Robustness Analysis

- High-confidence top-75% samples preserve the broad category ordering.
- Excluding five token-truncated conversations does not materially change descriptive results.
- Whitespace-normalized Prompt deduplication leaves 6,949 conversations; major OR directions and significance decisions remain stable.
- Deduplicated Kruskal–Wallis remains significant at 0.05, but ε² falls to **0.001293**.
- HC3 robust standard errors do not change major topic significance decisions.

## Limitations

- Predicted topics are model outputs rather than independently verified human labels.
- Prototype design and heuristic language detection encode modeling assumptions.
- Large samples can make very small differences statistically significant.
- The observational design is subject to unmeasured confounding.
- Topic, length, language, and structural features explain only a small share of multi-turn behavior.

The project does **not** claim that Prompt topics cause deeper conversations, determine user behavior, or reveal true user intent. See [`docs/limitations.md`](docs/limitations.md).

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── raw/README.md
│   └── processed/
│       ├── README.md
│       └── portfolio_samples/
├── notebooks/                    # 01–05 analysis narrative
├── src/                          # Frozen classifier and production analysis
├── images/
│   ├── final/                    # Eight portfolio-ready figures
│   └── workflow/
├── docs/                         # Summary, method, limitations, interview materials
├── sql/
├── results/                      # Small final result tables
└── archive/experiments/          # Historical experiments, not the production path
```

## Quick Start

```bash
git clone <repository-url>
cd llm-conversation-behavior-analysis
python -m pip install -r requirements.txt
```

With prepared local data:

```bash
python -X utf8 src/analyze_bge_m3_topic_behavior.py
python -X utf8 src/analyze_duplicate_prompt_sensitivity.py
```

To reproduce full BGE-M3 classification:

```bash
python -X utf8 src/run_bge_m3_full.py
```

The first model run requires downloading BGE-M3. Full CPU classification is time-consuming; the script supports checkpoint resume. The notebooks are intended to be read in numeric order. Full BGE-M3 classification can be reproduced with `src/run_bge_m3_full.py`.

## Data Source

The project uses a locally prepared public ChatGPT conversation dataset in JSON/JSONL form. Large raw files are intentionally excluded. See [`data/raw/README.md`](data/raw/README.md) for expected file placement and [`data/processed/README.md`](data/processed/README.md) for table definitions.

## Portfolio Notes

Recommended entry points for reviewers:

1. [`docs/project_one_page_summary.md`](docs/project_one_page_summary.md)
2. [`notebooks/05_topic_behavior_analysis.ipynb`](notebooks/05_topic_behavior_analysis.ipynb)
3. [`results/`](results/)
4. [`docs/interview_story.md`](docs/interview_story.md)

This repository is prepared as a data analytics / AI data portfolio project. Replace `<repository-url>` with the final GitHub URL before release.
