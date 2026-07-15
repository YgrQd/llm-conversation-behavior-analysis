from __future__ import annotations

from pathlib import Path

import pandas as pd

from label_prompt_sample_v2_frozen import classify_prompts


def classification_source(reason: str) -> str:
    if reason.startswith("strong_rule:"):
        return "strong_rule"
    if "+weak_score:" in reason:
        return "weak_rule_adjustment"
    return "semantic_similarity"


def require_blank(series: pd.Series, name: str) -> None:
    nonblank = series.fillna("").astype(str).str.strip().ne("")
    if nonblank.any():
        raise ValueError(f"{name} must be blank; found {int(nonblank.sum())} nonblank values")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed"
    holdout_path = processed / "prompt_label_review_holdout_100.csv"
    development_path = processed / "prompt_label_review_100_human_completed.csv"
    predicted_path = processed / "prompt_label_review_holdout_100_predicted.csv"
    review_path = processed / "prompt_label_review_holdout_100_for_human_review.csv"

    holdout = pd.read_csv(holdout_path)
    development = pd.read_csv(development_path)
    if len(holdout) != 100:
        raise ValueError(f"Expected exactly 100 holdout records, found {len(holdout)}")
    if holdout["conversation_id"].isna().any() or not holdout["conversation_id"].is_unique:
        raise ValueError("Holdout conversation_id values must be non-null and unique")
    overlap = set(holdout["conversation_id"]) & set(development["conversation_id"])
    if overlap:
        raise ValueError(f"Holdout/development conversation_id overlap: {len(overlap)}")
    require_blank(holdout["human_primary_category"], "holdout human_primary_category")

    prompts = holdout["first_prompt"].fillna("").astype(str).tolist()
    classifications = classify_prompts(prompts)
    predicted = pd.DataFrame(
        {
            "conversation_id": holdout["conversation_id"],
            "first_prompt": holdout["first_prompt"],
            "v2_primary_category": [item.category for item in classifications],
            "heuristic_confidence": [item.confidence for item in classifications],
            "output_language": [item.output_language for item in classifications],
            "classification_source": [classification_source(item.decision_reason) for item in classifications],
            "classification_reason": [item.decision_reason for item in classifications],
        }
    )
    predicted.to_csv(predicted_path, index=False, encoding="utf-8-sig")

    review = predicted[["conversation_id", "first_prompt", "v2_primary_category"]].copy()
    review["human_primary_category"] = ""
    review["is_correct"] = ""
    review["error_type"] = ""
    review["heuristic_confidence"] = predicted["heuristic_confidence"]
    review["review_comment"] = ""
    review.to_csv(review_path, index=False, encoding="utf-8-sig")

    print(f"Validated holdout records: {len(holdout)}")
    print(f"Development ID overlap: {len(overlap)}")
    print(f"Created: {predicted_path}")
    print(f"Created: {review_path}")


if __name__ == "__main__":
    main()
