from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from scipy.stats import kruskal, norm, rankdata
from statsmodels.stats.multitest import multipletests

from bge_m3_classifier import PRIMARY_CATEGORIES


RANDOM_STATE = 42
REFERENCE_CATEGORY = "Knowledge_Explanation"


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    result = df.groupby("predicted_category", observed=True).agg(
        conversation_count=("conversation_id", "size"),
        multi_turn_rate=("multi_turn", "mean"),
        conversation_rounds_mean=("conversation_rounds", "mean"),
        conversation_rounds_median=("conversation_rounds", "median"),
        conversation_rounds_p75=("conversation_rounds", lambda x: x.quantile(.75)),
        conversation_rounds_p90=("conversation_rounds", lambda x: x.quantile(.90)),
        total_messages_median=("total_messages", "median"),
        first_prompt_length_median=("first_prompt_length", "median"),
        avg_assistant_message_length_median=("avg_assistant_message_length", "median"),
        total_assistant_chars_median=("total_assistant_chars", "median"),
    ).reindex(PRIMARY_CATEGORIES).reset_index()
    result["category_share"] = result["conversation_count"] / len(df)
    return result


def dunn_test(df: pd.DataFrame) -> pd.DataFrame:
    values = df["conversation_rounds"].to_numpy()
    ranks = rankdata(values)
    groups = df["predicted_category"].to_numpy()
    n = len(df)
    _, tie_counts = np.unique(values, return_counts=True)
    tie_correction = 1 - ((tie_counts ** 3 - tie_counts).sum() / (n ** 3 - n))
    variance = n * (n + 1) / 12 * tie_correction
    mean_ranks = {g: ranks[groups == g].mean() for g in PRIMARY_CATEGORIES}
    counts = {g: int((groups == g).sum()) for g in PRIMARY_CATEGORIES}
    rows = []
    for a, b in itertools.combinations(PRIMARY_CATEGORIES, 2):
        z = (mean_ranks[a] - mean_ranks[b]) / np.sqrt(variance * (1 / counts[a] + 1 / counts[b]))
        rows.append({"category_a": a, "category_b": b, "z_statistic": z, "p_value_raw": 2 * norm.sf(abs(z))})
    adjusted = multipletests([r["p_value_raw"] for r in rows], method="fdr_bh")
    for row, p, reject in zip(rows, adjusted[1], adjusted[0]):
        row["p_value_bh"] = p; row["significant_bh_0_05"] = bool(reject)
    return pd.DataFrame(rows)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    processed = root / "data/processed"
    output = processed / "bge_m3_full"
    images = root / "images/topic_behavior_analysis"
    images.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(output / "prompt_categories_bge_m3.csv")
    features = pd.read_csv(processed / "conversation_features.csv")
    if len(pred) != 8691 or pred["predicted_category"].isna().any():
        raise ValueError("Full BGE-M3 predictions are incomplete")

    distribution = pred["predicted_category"].value_counts().reindex(PRIMARY_CATEGORIES, fill_value=0).rename_axis("predicted_category").reset_index(name="count")
    distribution["share"] = distribution["count"] / len(pred)
    distribution.to_csv(output / "category_distribution.csv", index=False, encoding="utf-8-sig")
    pred.groupby("predicted_category", group_keys=False).sample(n=20, random_state=RANDOM_STATE).to_csv(output / "random_samples_by_category.csv", index=False, encoding="utf-8-sig")
    pred.sort_values("similarity_margin").groupby("predicted_category", group_keys=False).head(10).to_csv(output / "low_margin_samples.csv", index=False, encoding="utf-8-sig")
    pd.crosstab(pred["detected_language"], pred["predicted_category"]).reindex(columns=PRIMARY_CATEGORIES, fill_value=0).to_csv(output / "language_category_crosstab.csv", encoding="utf-8-sig")
    quality = pd.DataFrame([
        {"metric": "row_count", "value": len(pred)}, {"metric": "unique_conversation_id", "value": pred.conversation_id.nunique()},
        {"metric": "duplicated_prompt_rows", "value": pred.first_prompt.duplicated().sum()}, {"metric": "truncated_rows", "value": pred.was_truncated.sum()},
        {"metric": "strong_rule_rows", "value": pred.classification_source.eq("strong_rule").sum()},
        {"metric": "top1_score_mean", "value": pred.top1_score.mean()}, {"metric": "top1_score_median", "value": pred.top1_score.median()},
        {"metric": "similarity_margin_mean", "value": pred.similarity_margin.mean()}, {"metric": "similarity_margin_median", "value": pred.similarity_margin.median()},
    ])
    quality.to_csv(output / "classification_quality_summary.csv", index=False, encoding="utf-8-sig")

    data = pred.merge(features, on="conversation_id", how="inner", validate="one_to_one")
    data["multi_turn"] = data["conversation_rounds"].ge(2).astype(int)
    data["depth_group"] = pd.cut(data["conversation_rounds"], bins=[0, 1, 3, 6, np.inf], labels=["single_turn", "short", "medium", "deep"])
    data["has_question_mark"] = data.first_prompt.str.contains(r"[?？]", regex=True).astype(int)
    data["has_code"] = data.first_prompt.str.contains(r"```|\b(?:def|class|function|SELECT|import|const|var)\b|[{};]", case=False, regex=True).astype(int)
    data["has_url"] = data.first_prompt.str.contains(r"https?://|www\.", case=False, regex=True).astype(int)
    data["has_number"] = data.first_prompt.str.contains(r"\d", regex=True).astype(int)
    data["log_first_prompt_length"] = np.log1p(data["first_prompt_length"])
    keep = ["conversation_id", "predicted_category", "conversation_rounds", "total_messages", "user_messages", "assistant_messages", "total_user_chars", "total_assistant_chars", "avg_user_message_length", "avg_assistant_message_length", "first_prompt_length", "detected_language", "similarity_margin", "was_truncated", "multi_turn", "depth_group", "has_question_mark", "has_code", "has_url", "has_number"]
    data[keep].to_csv(output / "topic_behavior_dataset.csv", index=False, encoding="utf-8-sig")
    summary = summarize(data)
    summary.to_csv(output / "topic_behavior_summary.csv", index=False, encoding="utf-8-sig")

    groups = [data.loc[data.predicted_category.eq(c), "conversation_rounds"] for c in PRIMARY_CATEGORIES]
    h, p = kruskal(*groups)
    epsilon2 = max(0.0, (h - len(groups) + 1) / (len(data) - len(groups)))
    kw = pd.DataFrame([{"test": "Kruskal-Wallis", "h_statistic": h, "degrees_of_freedom": len(groups)-1, "p_value": p, "epsilon_squared": epsilon2, "n": len(data)}])
    kw.to_csv(output / "kruskal_wallis_result.csv", index=False, encoding="utf-8-sig")
    dunn_test(data).to_csv(output / "dunn_pairwise_results.csv", index=False, encoding="utf-8-sig")

    formula = "multi_turn ~ C(predicted_category, Treatment(reference='Knowledge_Explanation')) + log_first_prompt_length + C(detected_language, Treatment(reference='English_or_Latin')) + has_question_mark + has_code + has_url + has_number"
    model = smf.logit(formula, data=data).fit(disp=False, maxiter=200)
    conf = model.conf_int()
    logistic = pd.DataFrame({"term": model.params.index, "coefficient": model.params.values, "odds_ratio": np.exp(model.params.values), "ci_95_lower": np.exp(conf[0].values), "ci_95_upper": np.exp(conf[1].values), "p_value": model.pvalues.values})
    logistic.to_csv(output / "logistic_regression_results.csv", index=False, encoding="utf-8-sig")
    (output / "logistic_model_metadata.json").write_text(json.dumps({"outcome": "multi_turn", "reference_category": REFERENCE_CATEGORY, "language_reference": "English_or_Latin", "pseudo_r_squared": model.prsquared, "n": int(model.nobs), "interpretation": "Associational, not causal."}, indent=2), encoding="utf-8")

    margin_threshold = data.similarity_margin.quantile(.25)
    robust_frames = []
    for analysis, subset in [("full", data), ("high_confidence_top75pct", data[data.similarity_margin.ge(margin_threshold)]), ("exclude_truncated", data[~data.was_truncated.astype(bool)])]:
        s = summarize(subset)[["predicted_category", "conversation_count", "multi_turn_rate", "conversation_rounds_median"]]
        s.insert(0, "analysis", analysis); s["margin_threshold"] = margin_threshold if "high_confidence" in analysis else np.nan
        robust_frames.append(s)
    robustness = pd.concat(robust_frames, ignore_index=True)
    robustness.to_csv(output / "robustness_analysis.csv", index=False, encoding="utf-8-sig")
    full = robustness[robustness.analysis.eq("full")].set_index("predicted_category")
    high = robustness[robustness.analysis.eq("high_confidence_top75pct")].set_index("predicted_category")
    robustness_meta = {"high_confidence_threshold": margin_threshold, "multi_turn_rate_spearman_full_vs_high": float(full.multi_turn_rate.corr(high.multi_turn_rate, method="spearman")), "median_rounds_spearman_full_vs_high": float(full.conversation_rounds_median.corr(high.conversation_rounds_median, method="spearman"))}
    (output / "robustness_metadata.json").write_text(json.dumps(robustness_meta, indent=2), encoding="utf-8")

    data["language_stratum"] = np.select([data.detected_language.eq("English_or_Latin"), data.detected_language.eq("Chinese")], ["English", "Chinese"], default="Other")
    language = data.groupby(["language_stratum", "predicted_category"], observed=True).agg(sample_count=("conversation_id", "size"), multi_turn_rate=("multi_turn", "mean"), conversation_rounds_median=("conversation_rounds", "median")).reset_index()
    language.to_csv(output / "language_stratified_behavior.csv", index=False, encoding="utf-8-sig")

    sns.set_theme(style="whitegrid")
    order = summary.sort_values("conversation_count", ascending=False).predicted_category
    fig, ax = plt.subplots(figsize=(12, 6)); sns.barplot(data=summary, x="predicted_category", y="conversation_count", order=order, ax=ax); ax.set_title("Prompt Category Count and Share"); ax.set_xlabel("BGE-M3 predicted topic"); ax.set_ylabel("Conversation count")
    for patch, cat in zip(ax.patches, order): patch.set_label(f"{summary.set_index('predicted_category').loc[cat,'category_share']:.1%}")
    plt.xticks(rotation=35, ha="right"); plt.tight_layout(); plt.savefig(images / "category_count_share.png", dpi=180); plt.close()
    for column, title, filename, ylabel in [("multi_turn_rate", "Multi-turn Rate by Predicted Topic", "multi_turn_rate.png", "Multi-turn rate"), ("conversation_rounds_median", "Median Conversation Rounds by Predicted Topic", "conversation_rounds_median.png", "Median rounds")]:
        plt.figure(figsize=(12, 6)); s=summary.sort_values(column, ascending=False); sns.barplot(data=s, x="predicted_category", y=column); plt.title(title); plt.xlabel("BGE-M3 predicted topic"); plt.ylabel(ylabel); plt.xticks(rotation=35, ha="right"); plt.tight_layout(); plt.savefig(images / filename, dpi=180); plt.close()
    p99 = data.conversation_rounds.quantile(.99); plot_data=data.assign(rounds_display=data.conversation_rounds.clip(upper=p99)); plt.figure(figsize=(13, 7)); sns.boxplot(data=plot_data, x="predicted_category", y="rounds_display", showfliers=False); plt.title("Conversation Rounds by Predicted Topic (Display Capped at P99)"); plt.xlabel("BGE-M3 predicted topic"); plt.ylabel("Conversation rounds (P99 display cap)"); plt.xticks(rotation=35, ha="right"); plt.tight_layout(); plt.savefig(images / "conversation_rounds_boxplot_p99.png", dpi=180); plt.close()
    plt.figure(figsize=(10, 7)); sample=data.sample(min(3000,len(data)),random_state=RANDOM_STATE); sns.scatterplot(data=sample,x="first_prompt_length",y="conversation_rounds",hue="predicted_category",alpha=.45,s=18); plt.xscale("log"); plt.yscale("log"); plt.title("Prompt Length and Conversation Rounds by Predicted Topic"); plt.xlabel("First prompt length (log scale)"); plt.ylabel("Conversation rounds (log scale)"); plt.legend(title="Predicted topic",bbox_to_anchor=(1.02,1),loc="upper left"); plt.tight_layout(); plt.savefig(images / "prompt_length_vs_rounds.png",dpi=180); plt.close()
    depth=pd.crosstab(data.predicted_category,data.depth_group,normalize="index").reindex(index=PRIMARY_CATEGORIES,columns=["single_turn","short","medium","deep"],fill_value=0); depth.plot.bar(stacked=True,figsize=(13,7)); plt.title("Conversation Depth Composition by Predicted Topic"); plt.xlabel("BGE-M3 predicted topic"); plt.ylabel("Share within topic"); plt.legend(title="Depth group",bbox_to_anchor=(1.02,1)); plt.xticks(rotation=35,ha="right"); plt.tight_layout(); plt.savefig(images / "depth_group_stacked.png",dpi=180); plt.close()

    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell("# Topic Behavior Analysis with Frozen BGE-M3 Predictions\n\nAll topics are **BGE-M3 prototype-similarity predicted topics**, not human ground truth. Results describe associations, not causal effects."),
        nbf.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nOUT = ROOT / 'data/processed/bge_m3_full'\nsummary = pd.read_csv(OUT/'topic_behavior_summary.csv')\nsummary"),
        nbf.v4.new_code_cell("pd.read_csv(OUT/'kruskal_wallis_result.csv')"),
        nbf.v4.new_code_cell("logit = pd.read_csv(OUT/'logistic_regression_results.csv')\nlogit[logit.term.str.contains('predicted_category', regex=False)]"),
        nbf.v4.new_code_cell("pd.read_csv(OUT/'robustness_analysis.csv')"),
        nbf.v4.new_code_cell("pd.read_csv(OUT/'language_stratified_behavior.csv')"),
        nbf.v4.new_markdown_cell("""## Stage conclusions

1. Under the frozen BGE-M3 predicted-topic partition, the data cover advice/planning, AI prompting, programming, education, transformation, creation, business, knowledge, unclear, and translation/language tasks.
2. The largest predicted categories are Advice_Planning (1,819; 20.93%), AI_Prompt_Engineering (1,250; 14.38%), and Programming_Technical (1,198; 13.78%).
3. The highest multi-turn rates are AI_Prompt_Engineering (76.40%), Programming_Technical (76.04%), and Text_Transformation (73.91%).
4. Median rounds are highest at 4 for Writing_Creation, Text_Transformation, Advice_Planning, and AI_Prompt_Engineering; the other categories have a median of 3.
5. Round-count distributions differ statistically: Kruskal-Wallis H(9)=30.99, p=0.000297.
6. The practical effect is very small (epsilon-squared=0.00253), so statistical significance should not be overstated.
7. After adjustment for Prompt length, detected language, and structural features, several category indicators remain associated with multi-turn probability relative to Knowledge_Explanation, notably AI_Prompt_Engineering (OR 1.65), Programming_Technical (OR 1.63), Text_Transformation (OR 1.47), and Advice_Planning (OR 1.43). These are associations, not causal effects.
8. High-confidence results support the same broad ordering: Spearman rho is 0.964 for category multi-turn rates and 1.000 for median rounds. Excluding five truncated records does not materially change results.
9. Conclusions are limited by BGE-M3 classification uncertainty, prototype and reduced-rule assumptions, heuristic language detection, repeated Prompt text, possible unmeasured confounding, and the sensitivity of p-values to large sample size. Predicted topics are not human ground truth or verified user intent.
"""),
    ]
    nb.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
    nbf.write(nb, root / "notebooks/05_topic_behavior_analysis.ipynb")
    print(summary.to_string(index=False)); print(kw.to_string(index=False)); print(json.dumps(robustness_meta, indent=2))


if __name__ == "__main__":
    main()
