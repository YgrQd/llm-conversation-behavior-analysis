# Portfolio Delivery Quality Check

## Completed checks

- README was rewritten in UTF-8 and no longer contains mojibake or obsolete “project initialization” status.
- All README relative image links resolve to existing PNG files.
- Five final notebooks are present in numeric order, contain standardized objective/input/method/output headers and stage summaries, and have no saved debug outputs or execution counters.
- All ordinary Python code cells in the five notebooks pass syntax compilation. Full end-to-end notebook execution was not repeated because it would rerun the large raw-data and embedding pipeline; the production scripts and final tables were executed separately.
- `requirements.txt` includes the final analysis stack: pandas, NumPy, Matplotlib, Seaborn, scikit-learn, SciPy, statsmodels, Jupyter/nbformat, Sentence Transformers, Transformers, and PyTorch.
- No local Windows absolute path, machine username, local-file URI, or attachment path was found in README, docs, source scripts, delivery scripts, or notebooks.
- Eight final PNG figures use English titles/axes, a shared Seaborn theme, consistent sizing, white background, and 180 DPI output.
- The frozen classifier SHA-256 remains `3400C1A2B6F5092596563DE824331FCFA65E435F67607B4F438D6516AE17120D`.
- README and delivery documents were checked against the final CSV results: sample counts, rates, p-values, epsilon-squared, odds ratios, and pseudo R-squared are consistent.
- References to “ground truth,” “true topic,” “cause,” or “determine” appear only in explicit limitation/negation statements. Findings are written as associations under a BGE-M3 predicted-topic partition.

## Reversible archive

Historical MiniLM weak-label, V1/V2 evaluation, and Holdout comparison scripts/results were moved to `archive/experiments/`. Nothing was deleted. One historical file, `data/processed/prompt_label_review_holdout_100_for_human_review.csv`, remained in place because another process held a Windows file lock; forcing the process closed was intentionally avoided.

The frozen `bge_m3_classifier.py` still contains its historical Holdout command-line harness, whose old input paths now live in the experiment archive. This file was not edited because its hash is part of the frozen method. The supported production entry point is `src/run_bge_m3_full.py`, which imports the frozen classification logic.

## Reproduction notes

- Run notebooks in the sequence 01 → 05.
- Full BGE-M3 classification requires the pinned model revision to be available in the local Hugging Face cache and can be CPU intensive.
- `src/run_bge_m3_full.py` validates the frozen classifier hash and supports checkpoint resume.
- `scripts/prepare_portfolio_delivery.py` regenerates final figures and strips notebook outputs; it does not fit a new model or change predictions.
