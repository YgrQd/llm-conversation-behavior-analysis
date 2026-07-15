# Limitations

## Predicted topics are not ground truth

BGE-M3 outputs a model-based partition using multilingual category prototypes. It does not establish true user intent or independent human labels. Classification margin indicates boundary ambiguity, not correctness.

## Prototype and language assumptions

Category prototypes and reduced rules encode design choices. The heuristic language detector groups several Latin-script languages, so language-stratified findings should be interpreted descriptively.

## Small practical effect

The full Kruskal–Wallis test is significant, but epsilon-squared is only 0.002533; after Prompt deduplication it is 0.001293. McFadden pseudo R² is 0.0116. Topic and included controls explain only a small share of multi-turn behavior.

## Observational data

The project does not observe all relevant drivers, such as answer quality, task difficulty, user experience, time, interface changes, or user identity. Odds ratios are adjusted associations—not causal effects.

## Repeated text and independence

The main analysis retains every conversation because repeated Prompts can lead to different interaction paths. Text observations are therefore not all unique. A deterministic deduplicated sensitivity analysis supports major OR direction and significance, but median-round ordering is less stable because many category medians are tied at three or four rounds.

## Long text and compute

Five conversation records exceed the 8,192-token limit and are token-truncated. Excluding them does not materially change the main descriptive result. Full CPU classification is computationally expensive, although checkpoint resume and unique-text reuse reduce repeated work.

## External validity

The public conversation dataset reflects its collection period, platform, population, and moderation context. Findings should not be generalized to all LLM products or current users without external validation.

## Appropriate conclusion

The supported wording is:

> In the BGE-M3 predicted topic partition, different Prompt categories show different multi-turn interaction tendencies, but the practical effect size and overall explanatory power are limited.

Unsupported wording includes claims that Prompt topic causes deeper conversations, determines user behavior, or reveals true user intent.
