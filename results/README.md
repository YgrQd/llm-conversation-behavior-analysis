# Final Results

This directory contains compact, GitHub-friendly result tables copied from the completed analysis. Full conversation-level predictions and behavior tables remain local under `data/processed/bge_m3_full/` and are excluded by `.gitignore`.

- `topic_behavior_summary.csv`: predicted-topic distribution and conversation behavior.
- `kruskal_wallis_result.csv`: full-sample omnibus test and epsilon-squared.
- `deduplicated_kruskal_result.csv`: normalized-Prompt sensitivity test.
- `logistic_robust_results.csv`: HC3 Logistic Regression estimates.
- `logistic_model_diagnostics.csv`: convergence, VIF, AIC, pseudo R², and probability checks.
- `full_vs_deduplicated_comparison.csv`: category-level sensitivity comparison.

All topics are frozen BGE-M3 prototype-similarity predictions, not human ground truth.
