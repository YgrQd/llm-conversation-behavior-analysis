from pathlib import Path

import pandas as pd


PRIMARY_CATEGORIES = {
    "Programming_Technical",
    "Business_Marketing",
    "Writing_Creation",
    "Knowledge_Explanation",
    "Education_Academic",
    "Translation_Language",
    "Text_Transformation",
    "Advice_Planning",
    "AI_Prompt_Engineering",
    "Other_Unclear",
}

CONFIDENCE_VALUES = {"high", "medium", "low"}
BOOLEAN_VALUES = {True, False}
REQUIRED_COLUMNS = {
    "conversation_id",
    "first_prompt",
    "cluster",
    "sample_source",
    "primary_category",
    "language",
    "is_ai_related",
    "is_role_play",
    "is_personalized",
    "confidence",
    "reason",
}


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    labeled_path = project_root / "data" / "processed" / "prompt_labeling_sample_labeled.csv"
    stats_dir = project_root / "data" / "processed" / "label_validation_stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(labeled_path)

    missing_columns = sorted(REQUIRED_COLUMNS - set(df.columns))
    invalid_categories = sorted(set(df["primary_category"].dropna()) - PRIMARY_CATEGORIES)
    invalid_confidence = sorted(set(df["confidence"].dropna()) - CONFIDENCE_VALUES)
    invalid_boolean = {}
    for col in ["is_ai_related", "is_role_play", "is_personalized"]:
        values = set(df[col].dropna().astype(bool))
        raw_values = set(df[col].dropna().unique())
        if values - BOOLEAN_VALUES:
            invalid_boolean[col] = sorted(raw_values)

    validation_summary = pd.DataFrame(
        [
            {"check": "row_count", "value": len(df), "passed": len(df) == 598},
            {"check": "required_columns_present", "value": ",".join(missing_columns), "passed": not missing_columns},
            {"check": "no_missing_values", "value": int(df.isna().sum().sum()), "passed": int(df.isna().sum().sum()) == 0},
            {
                "check": "no_duplicate_conversation_id",
                "value": int(df["conversation_id"].duplicated().sum()),
                "passed": int(df["conversation_id"].duplicated().sum()) == 0,
            },
            {
                "check": "primary_category_valid",
                "value": ",".join(invalid_categories),
                "passed": not invalid_categories,
            },
            {
                "check": "confidence_valid",
                "value": ",".join(invalid_confidence),
                "passed": not invalid_confidence,
            },
            {
                "check": "boolean_fields_valid",
                "value": str(invalid_boolean),
                "passed": not invalid_boolean,
            },
            {
                "check": "reason_not_empty",
                "value": int(df["reason"].fillna("").astype(str).str.strip().eq("").sum()),
                "passed": int(df["reason"].fillna("").astype(str).str.strip().eq("").sum()) == 0,
            },
        ]
    )

    category_counts = (
        df["primary_category"].value_counts().reindex(sorted(PRIMARY_CATEGORIES), fill_value=0)
        .rename_axis("primary_category")
        .reset_index(name="count")
    )
    category_counts["ratio"] = category_counts["count"] / len(df)

    confidence_counts = (
        df["confidence"].value_counts().rename_axis("confidence").reset_index(name="count")
    )
    confidence_counts["ratio"] = confidence_counts["count"] / len(df)

    language_counts = (
        df["language"].value_counts().rename_axis("language").reset_index(name="count")
    )
    language_counts["ratio"] = language_counts["count"] / len(df)

    cluster_category_crosstab = pd.crosstab(df["cluster"], df["primary_category"])
    low_confidence = df[df["confidence"].eq("low")].copy()

    validation_summary.to_csv(stats_dir / "validation_summary.csv", index=False, encoding="utf-8-sig")
    category_counts.to_csv(stats_dir / "primary_category_distribution.csv", index=False, encoding="utf-8-sig")
    confidence_counts.to_csv(stats_dir / "confidence_distribution.csv", index=False, encoding="utf-8-sig")
    language_counts.to_csv(stats_dir / "language_distribution.csv", index=False, encoding="utf-8-sig")
    cluster_category_crosstab.to_csv(stats_dir / "cluster_primary_category_crosstab.csv", encoding="utf-8-sig")
    low_confidence.to_csv(stats_dir / "low_confidence_samples.csv", index=False, encoding="utf-8-sig")

    print("Validation summary:")
    print(validation_summary.to_string(index=False))
    print("\nPrimary category distribution:")
    print(category_counts.to_string(index=False))
    print("\nConfidence distribution:")
    print(confidence_counts.to_string(index=False))
    print("\nLanguage distribution:")
    print(language_counts.to_string(index=False))
    print("\nCluster x primary_category:")
    print(cluster_category_crosstab.to_string())
    print("\nLow confidence sample count:", len(low_confidence))
    print("Stats saved to:", stats_dir)

    if not validation_summary["passed"].all():
        raise SystemExit("Validation failed. See validation_summary.csv for details.")


if __name__ == "__main__":
    main()
