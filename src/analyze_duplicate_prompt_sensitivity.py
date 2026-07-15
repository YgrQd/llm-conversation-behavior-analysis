from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import kruskal
from statsmodels.stats.outliers_influence import variance_inflation_factor

from bge_m3_classifier import PRIMARY_CATEGORIES


REFERENCE_CATEGORY = "Knowledge_Explanation"
FORMULA = (
    "multi_turn ~ C(predicted_category, Treatment(reference='Knowledge_Explanation')) "
    "+ log_first_prompt_length "
    "+ C(detected_language, Treatment(reference='English_or_Latin')) "
    "+ has_question_mark + has_code + has_url + has_number"
)


def prepare(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["multi_turn"] = result["conversation_rounds"].ge(2).astype(int)
    result["log_first_prompt_length"] = np.log1p(result["first_prompt_length"])
    result["has_question_mark"] = result["first_prompt"].str.contains(r"[?？]", regex=True).astype(int)
    result["has_code"] = result["first_prompt"].str.contains(
        r"```|\b(?:def|class|function|SELECT|import|const|var)\b|[{};]", case=False, regex=True
    ).astype(int)
    result["has_url"] = result["first_prompt"].str.contains(r"https?://|www\.", case=False, regex=True).astype(int)
    result["has_number"] = result["first_prompt"].str.contains(r"\d", regex=True).astype(int)
    return result


def category_summary(data: pd.DataFrame) -> pd.DataFrame:
    return (
        data.groupby("predicted_category", observed=True)
        .agg(
            conversation_count=("conversation_id", "size"),
            multi_turn_rate=("multi_turn", "mean"),
            conversation_rounds_median=("conversation_rounds", "median"),
        )
        .reindex(PRIMARY_CATEGORIES)
        .reset_index()
    )


def fit_logit(data: pd.DataFrame, cov_type: str | None = None):
    kwargs = {"disp": False, "maxiter": 200}
    if cov_type:
        kwargs["cov_type"] = cov_type
    return smf.logit(FORMULA, data=data).fit(**kwargs)


def result_table(model) -> pd.DataFrame:
    conf = model.conf_int()
    return pd.DataFrame(
        {
            "term": model.params.index,
            "coefficient": model.params.values,
            "standard_error": model.bse.values,
            "odds_ratio": np.exp(model.params.values),
            "ci_95_lower": np.exp(conf[0].values),
            "ci_95_upper": np.exp(conf[1].values),
            "p_value": model.pvalues.values,
        }
    )


def kruskal_result(data: pd.DataFrame) -> pd.DataFrame:
    groups = [data.loc[data.predicted_category.eq(c), "conversation_rounds"] for c in PRIMARY_CATEGORIES]
    h, p = kruskal(*groups)
    epsilon2 = max(0.0, (h - len(groups) + 1) / (len(data) - len(groups)))
    return pd.DataFrame(
        [{
            "test": "Kruskal-Wallis", "h_statistic": h, "degrees_of_freedom": len(groups) - 1,
            "p_value": p, "epsilon_squared": epsilon2, "n": len(data),
        }]
    )


def category_term(category: str) -> str:
    return f"C(predicted_category, Treatment(reference='{REFERENCE_CATEGORY}'))[T.{category}]"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = root / "data/processed/bge_m3_full"
    predictions = pd.read_csv(output / "prompt_categories_bge_m3.csv")
    features = pd.read_csv(root / "data/processed/conversation_features.csv")
    data = prepare(predictions.merge(features, on="conversation_id", validate="one_to_one"))
    if len(data) != 8691:
        raise ValueError(f"Expected 8,691 frozen predictions, found {len(data)}")

    # Only whitespace normalization: strip and collapse consecutive whitespace.
    data["normalized_first_prompt"] = data["first_prompt"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    deduplicated = (
        data.sort_values("conversation_id", kind="stable")
        .drop_duplicates("normalized_first_prompt", keep="first")
        .copy()
    )
    if not deduplicated["normalized_first_prompt"].is_unique:
        raise RuntimeError("Normalized Prompt deduplication failed")

    full_summary = category_summary(data).add_prefix("full_").rename(columns={"full_predicted_category": "predicted_category"})
    dedup_summary = category_summary(deduplicated)
    dedup_summary.to_csv(output / "deduplicated_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    full_kw = kruskal_result(data)
    dedup_kw = kruskal_result(deduplicated)
    dedup_kw.to_csv(output / "deduplicated_kruskal_result.csv", index=False, encoding="utf-8-sig")

    warning_messages: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        full_model = fit_logit(data)
        full_robust = fit_logit(data, cov_type="HC3")
        dedup_model = fit_logit(deduplicated)
        warning_messages = [str(item.message) for item in caught]
    full_table = result_table(full_model)
    robust_table = result_table(full_robust)
    robust_table.insert(0, "covariance_type", "HC3")
    robust_table.to_csv(output / "logistic_robust_results.csv", index=False, encoding="utf-8-sig")
    dedup_table = result_table(dedup_model)
    dedup_table.to_csv(output / "deduplicated_logistic_results.csv", index=False, encoding="utf-8-sig")

    comparison = full_summary.merge(
        dedup_summary.add_prefix("deduplicated_").rename(columns={"deduplicated_predicted_category": "predicted_category"}),
        on="predicted_category", validate="one_to_one",
    )
    full_lookup = full_table.set_index("term")
    dedup_lookup = dedup_table.set_index("term")
    comparison["full_odds_ratio"] = 1.0
    comparison["deduplicated_odds_ratio"] = 1.0
    comparison["full_or_significant_0_05"] = False
    comparison["deduplicated_or_significant_0_05"] = False
    for index, category in comparison["predicted_category"].items():
        if category == REFERENCE_CATEGORY:
            continue
        term = category_term(category)
        comparison.loc[index, "full_odds_ratio"] = full_lookup.loc[term, "odds_ratio"]
        comparison.loc[index, "deduplicated_odds_ratio"] = dedup_lookup.loc[term, "odds_ratio"]
        comparison.loc[index, "full_or_significant_0_05"] = full_lookup.loc[term, "p_value"] < .05
        comparison.loc[index, "deduplicated_or_significant_0_05"] = dedup_lookup.loc[term, "p_value"] < .05
    comparison["or_direction_consistent"] = np.sign(comparison.full_odds_ratio - 1).eq(np.sign(comparison.deduplicated_odds_ratio - 1))
    comparison["significance_consistent"] = comparison.full_or_significant_0_05.eq(comparison.deduplicated_or_significant_0_05)
    comparison["multi_turn_rate_rank_full"] = comparison.full_multi_turn_rate.rank(ascending=False, method="average")
    comparison["multi_turn_rate_rank_deduplicated"] = comparison.deduplicated_multi_turn_rate.rank(ascending=False, method="average")
    comparison["median_rounds_rank_full"] = comparison.full_conversation_rounds_median.rank(ascending=False, method="average")
    comparison["median_rounds_rank_deduplicated"] = comparison.deduplicated_conversation_rounds_median.rank(ascending=False, method="average")
    multi_rho = comparison.full_multi_turn_rate.corr(comparison.deduplicated_multi_turn_rate, method="spearman")
    median_rho = comparison.full_conversation_rounds_median.corr(comparison.deduplicated_conversation_rounds_median, method="spearman")
    comparison["multi_turn_rate_spearman_all_categories"] = multi_rho
    comparison["median_rounds_spearman_all_categories"] = median_rho
    comparison["full_epsilon_squared"] = full_kw.loc[0, "epsilon_squared"]
    comparison["deduplicated_epsilon_squared"] = dedup_kw.loc[0, "epsilon_squared"]
    comparison.to_csv(output / "full_vs_deduplicated_comparison.csv", index=False, encoding="utf-8-sig")

    exog = pd.DataFrame(full_model.model.exog, columns=full_model.model.exog_names)
    vif_rows = []
    for i, name in enumerate(exog.columns):
        if name == "Intercept":
            continue
        vif_rows.append((name, float(variance_inflation_factor(exog.values, i))))
    max_vif_term, max_vif = max(vif_rows, key=lambda x: x[1])
    probabilities = full_model.predict(data)
    large_coefficient = float(np.abs(full_model.params).max())
    separation_warning = any("separation" in message.lower() for message in warning_messages)
    diagnostics = pd.DataFrame([
        {"diagnostic": "first_prompt_length_transform", "value": "log1p", "status": "pass"},
        {"diagnostic": "reference_category", "value": REFERENCE_CATEGORY, "status": "pass"},
        {"diagnostic": "original_covariance", "value": "nonrobust", "status": "retained_for_comparison"},
        {"diagnostic": "additional_covariance", "value": "HC3", "status": "pass"},
        {"diagnostic": "converged", "value": bool(full_model.mle_retvals.get("converged", False)), "status": "pass" if full_model.mle_retvals.get("converged", False) else "review"},
        {"diagnostic": "separation_warning", "value": separation_warning, "status": "review" if separation_warning else "no_warning"},
        {"diagnostic": "maximum_absolute_coefficient", "value": large_coefficient, "status": "no_large_coefficient_signal" if large_coefficient < 10 else "review"},
        {"diagnostic": "maximum_vif", "value": max_vif, "status": "pass" if max_vif < 5 else "review"},
        {"diagnostic": "maximum_vif_term", "value": max_vif_term, "status": "information"},
        {"diagnostic": "sample_count", "value": int(full_model.nobs), "status": "information"},
        {"diagnostic": "aic", "value": full_model.aic, "status": "information"},
        {"diagnostic": "mcfadden_pseudo_r_squared", "value": full_model.prsquared, "status": "information"},
        {"diagnostic": "minimum_predicted_probability", "value": probabilities.min(), "status": "pass" if probabilities.min() > 0 else "review"},
        {"diagnostic": "maximum_predicted_probability", "value": probabilities.max(), "status": "pass" if probabilities.max() < 1 else "review"},
        {"diagnostic": "warning_count", "value": len(warning_messages), "status": "review" if warning_messages else "none"},
        {"diagnostic": "full_sample_count", "value": len(data), "status": "information"},
        {"diagnostic": "deduplicated_sample_count", "value": len(deduplicated), "status": "information"},
        {"diagnostic": "removed_duplicate_rows", "value": len(data) - len(deduplicated), "status": "information"},
        {"diagnostic": "multi_turn_rate_spearman_full_vs_deduplicated", "value": multi_rho, "status": "information"},
        {"diagnostic": "median_rounds_spearman_full_vs_deduplicated", "value": median_rho, "status": "information"},
    ])
    diagnostics.to_csv(output / "logistic_model_diagnostics.csv", index=False, encoding="utf-8-sig")
    print(f"Full n={len(data)}, deduplicated n={len(deduplicated)}, removed={len(data)-len(deduplicated)}")
    print(f"Spearman multi-turn rates={multi_rho:.4f}; median rounds={median_rho:.4f}")
    print("Full KW:", full_kw.to_dict("records")[0])
    print("Deduplicated KW:", dedup_kw.to_dict("records")[0])
    print(comparison[["predicted_category", "full_odds_ratio", "deduplicated_odds_ratio", "full_or_significant_0_05", "deduplicated_or_significant_0_05"]].to_string(index=False))
    print(diagnostics.to_string(index=False))


if __name__ == "__main__":
    main()
