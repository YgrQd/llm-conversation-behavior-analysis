# Frozen BGE-M3 Full Prompt Topic and Conversation Behavior Analysis

## Method status

The project does not use GPT zero-shot classification. The production topic method is the frozen Baseline 2: `BAAI/bge-m3` revision `5617a9f61b028005a4858fdac845db406aefb181`, multilingual category prototypes, top-2 mean cosine similarity, and reduced high-precision strong rules. The frozen classifier is `src/bge_m3_classifier.py`, SHA-256 `3400C1A2B6F5092596563DE824331FCFA65E435F67607B4F438D6516AE17120D`.

The output must be described as **Prompt predicted topics based on BGE-M3 prototype similarity**. It is not a human ground-truth label, does not establish the user's true intent, and must not be interpreted causally.

## Data and execution

The analysis contains 8,691 valid conversations with at least one round and a non-empty first user Prompt. All `conversation_id` values are unique. There are 1,738 repeated-Prompt rows; they remain in the conversation-level dataset because each conversation is an independent behavior observation. Equivalent repeated texts share one embedding computation and are mapped back to every conversation record.

The model ran on CPU with batch size 1, 1024-dimensional L2-normalized embeddings, maximum input length 8,192 tokens, and token-based truncation. Five conversation records were truncated and no classification failed. Checkpoint/resume was exercised successfully. Total wall-clock model execution across the initial and resumed processes was approximately 4,171.9 seconds.

## Descriptive findings

The largest predicted category was `Advice_Planning` (1,819; 20.93%), followed by `AI_Prompt_Engineering` (1,250; 14.38%) and `Programming_Technical` (1,198; 13.78%). The highest multi-turn rates were observed for `AI_Prompt_Engineering` (76.40%), `Programming_Technical` (76.04%), and `Text_Transformation` (73.91%). Median rounds were 4 for `Writing_Creation`, `Text_Transformation`, `Advice_Planning`, and `AI_Prompt_Engineering`; all other predicted categories had a median of 3.

These patterns mean that, under the frozen BGE-M3 predicted-topic partition, categories present different conversation behavior profiles. They do not show that a topic causes deeper conversation.

## Statistical analysis

The Kruskal-Wallis test rejected equal round-count distributions across predicted categories: H(9) = 30.99, p = 0.000297. Epsilon-squared was 0.00253, indicating that the practical effect was very small despite statistical significance. Benjamini-Hochberg-adjusted Dunn comparisons found five significant pairs; interpretation should focus on the small omnibus effect and category medians rather than p-values alone.

The adjusted logistic regression uses `Knowledge_Explanation` as the reference because it is substantively clear and has adequate sample support. After controlling for log Prompt length, detected language, question marks, code, URLs, and numbers, selected topic associations with multi-turn conversation included:

- `AI_Prompt_Engineering`: OR 1.65, 95% CI 1.32–2.06, p < 0.001.
- `Programming_Technical`: OR 1.63, 95% CI 1.30–2.03, p < 0.001.
- `Text_Transformation`: OR 1.47, 95% CI 1.16–1.88, p = 0.0017.
- `Advice_Planning`: OR 1.43, 95% CI 1.16–1.76, p < 0.001.
- `Business_Marketing`: OR 1.31, 95% CI 1.01–1.68, p = 0.039.

These are adjusted associations, not causal effects.

## Robustness and limitations

High-confidence analysis retained the top 75% by similarity margin using the predeclared 25th-percentile threshold (0.00708). Compared with all samples, category multi-turn-rate ranks had Spearman rho 0.964 and median-round ranks had rho 1.000. Excluding the five truncated records produced practically unchanged descriptive results.

Important limitations remain: predicted topics contain classification uncertainty; the reduced rules and prototypes encode modeling assumptions; the heuristic language field groups multiple Latin-script languages; repeated generic Prompts may appear across conversations; observational associations are susceptible to unmeasured confounding; and large sample size can make very small effects statistically significant. No prototypes or rules were changed after inspecting full-data results.
