from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.metrics import cohen_kappa_score

from label_prompt_sample import CATEGORY_PROTOTYPES, MODEL_NAME, rule_override


PRIMARY_CATEGORIES = [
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
]


def as_bool(series: pd.Series) -> pd.Series:
    mapping = {True: True, False: False, "true": True, "false": False, "True": True, "False": False}
    parsed = series.map(mapping)
    if parsed.isna().any():
        invalid = sorted(series[parsed.isna()].astype(str).unique())
        raise ValueError(f"Invalid boolean values in is_correct: {invalid}")
    return parsed.astype(bool)


def validate_review(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "conversation_id",
        "first_prompt",
        "weak_primary_category",
        "human_primary_category",
        "is_correct",
        "error_type",
    }
    missing_columns = sorted(required - set(df.columns))
    invalid_human = sorted(set(df["human_primary_category"].dropna()) - set(PRIMARY_CATEGORIES))
    expected_correct = df["weak_primary_category"].eq(df["human_primary_category"])
    recorded_correct = as_bool(df["is_correct"])
    mismatch_mask = expected_correct.ne(recorded_correct)

    checks = pd.DataFrame(
        [
            {"check": "file_readable", "value": True, "passed": True},
            {"check": "row_count_is_100", "value": len(df), "passed": len(df) == 100},
            {
                "check": "required_columns_present",
                "value": ",".join(missing_columns),
                "passed": not missing_columns,
            },
            {
                "check": "human_category_valid",
                "value": ",".join(invalid_human),
                "passed": not invalid_human,
            },
            {
                "check": "human_category_not_missing",
                "value": int(df["human_primary_category"].isna().sum()),
                "passed": not df["human_primary_category"].isna().any(),
            },
            {
                "check": "conversation_id_unique",
                "value": int(df["conversation_id"].duplicated().sum()),
                "passed": not df["conversation_id"].duplicated().any(),
            },
            {
                "check": "is_correct_consistent",
                "value": int(mismatch_mask.sum()),
                "passed": not mismatch_mask.any(),
            },
        ]
    )
    inconsistencies = df.loc[
        mismatch_mask,
        ["conversation_id", "weak_primary_category", "human_primary_category", "is_correct"],
    ].copy()
    return checks, inconsistencies


def evaluate_v1(df: pd.DataFrame, output_dir: Path, image_dir: Path) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    true = df["human_primary_category"]
    pred = df["weak_primary_category"]
    correct = pred.eq(true)
    accuracy = float(correct.mean())
    kappa = float(cohen_kappa_score(true, pred, labels=PRIMARY_CATEGORIES))

    weak_stats = (
        df.assign(correct=correct)
        .groupby("weak_primary_category", observed=False)
        .agg(sample_count=("conversation_id", "size"), correct_count=("correct", "sum"), accuracy=("correct", "mean"))
        .reindex(PRIMARY_CATEGORIES, fill_value=0)
        .reset_index()
    )
    human_recall = (
        df.assign(correct=correct)
        .groupby("human_primary_category", observed=False)
        .agg(support=("conversation_id", "size"), recalled_count=("correct", "sum"), recall=("correct", "mean"))
        .reindex(PRIMARY_CATEGORIES, fill_value=0)
        .reset_index()
    )
    confidence_col = "heuristic_confidence" if "heuristic_confidence" in df.columns else "confidence"
    confidence_stats = (
        df.assign(correct=correct)
        .groupby(confidence_col, dropna=False)
        .agg(sample_count=("conversation_id", "size"), correct_count=("correct", "sum"), accuracy=("correct", "mean"))
        .reset_index()
        .rename(columns={confidence_col: "confidence_level"})
    )
    error_type_stats = (
        df.assign(error_type=df["error_type"].fillna("missing").replace("", "missing"))
        .groupby("error_type")
        .size()
        .reset_index(name="count")
    )
    error_type_stats["ratio"] = error_type_stats["count"] / len(df)

    metrics = pd.DataFrame(
        [
            {"metric": "sample_count", "value": len(df)},
            {"metric": "v1_accuracy", "value": accuracy},
            {"metric": "v1_cohen_kappa", "value": kappa},
        ]
    )
    metrics = pd.concat(
        [
            metrics,
            weak_stats.assign(metric=lambda x: "weak_category_accuracy__" + x["weak_primary_category"])[["metric", "accuracy"]].rename(columns={"accuracy": "value"}),
            human_recall.assign(metric=lambda x: "human_category_recall__" + x["human_primary_category"])[["metric", "recall"]].rename(columns={"recall": "value"}),
            confidence_stats.assign(metric=lambda x: "confidence_accuracy__" + x["confidence_level"].astype(str))[["metric", "accuracy"]].rename(columns={"accuracy": "value"}),
            error_type_stats.assign(metric=lambda x: "error_type_ratio__" + x["error_type"].astype(str))[["metric", "ratio"]].rename(columns={"ratio": "value"}),
        ],
        ignore_index=True,
    )

    confusion = pd.crosstab(true, pred).reindex(index=PRIMARY_CATEGORIES, columns=PRIMARY_CATEGORIES, fill_value=0)
    confusion.index.name = "human_primary_category"
    error_pairs = (
        df.loc[~correct]
        .groupby(["human_primary_category", "weak_primary_category"])
        .size()
        .reset_index(name="count")
        .sort_values(["count", "human_primary_category"], ascending=[False, True])
    )
    error_pairs["ratio_of_all_errors"] = error_pairs["count"] / max((~correct).sum(), 1)

    metrics.to_csv(output_dir / "v1_metrics.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "v1_confusion_matrix.csv", encoding="utf-8-sig")
    error_pairs.to_csv(output_dir / "v1_error_pairs.csv", index=False, encoding="utf-8-sig")
    weak_stats.to_csv(output_dir / "v1_weak_category_accuracy.csv", index=False, encoding="utf-8-sig")
    human_recall.to_csv(output_dir / "v1_human_category_recall.csv", index=False, encoding="utf-8-sig")
    confidence_stats.to_csv(output_dir / "v1_confidence_accuracy.csv", index=False, encoding="utf-8-sig")
    error_type_stats.to_csv(output_dir / "v1_error_type_distribution.csv", index=False, encoding="utf-8-sig")

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 9))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("V1 Weak Labels: Confusion Matrix")
    plt.xlabel("V1 weak label")
    plt.ylabel("Human label")
    plt.tight_layout()
    plt.savefig(image_dir / "v1_confusion_matrix.png", dpi=180)
    plt.close()

    plot_data = human_recall.sort_values("recall", ascending=True)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=plot_data, x="recall", y="human_primary_category", color="#4C78A8")
    plt.xlim(0, 1)
    plt.title("V1 Recall by Human Category")
    plt.xlabel("Recall")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(image_dir / "v1_category_recall.png", dpi=180)
    plt.close()

    return {"accuracy": accuracy, "kappa": kappa}


def analyze_v1_decision_sources(df: pd.DataFrame, output_dir: Path) -> None:
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    category_texts = {category: " ".join(CATEGORY_PROTOTYPES[category]) for category in PRIMARY_CATEGORIES}
    category_embeddings = model.encode(
        [category_texts[category] for category in PRIMARY_CATEGORIES],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    prompt_embeddings = model.encode(
        df["first_prompt"].fillna("").astype(str).tolist(),
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    similarities = np.asarray(prompt_embeddings) @ np.asarray(category_embeddings).T
    rows = []
    for index, text in enumerate(df["first_prompt"].fillna("").astype(str)):
        semantic_category = PRIMARY_CATEGORIES[int(np.argmax(similarities[index]))]
        override_category = rule_override(text, semantic_category)
        rows.append(
            {
                "conversation_id": df.iloc[index]["conversation_id"],
                "semantic_category": semantic_category,
                "override_category": override_category or "",
                "v1_decision_source": "rule_override" if override_category is not None else "semantic_similarity",
                "weak_primary_category": df.iloc[index]["weak_primary_category"],
            }
        )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["weak_primary_category", "v1_decision_source"])
        .size()
        .unstack(fill_value=0)
        .reindex(PRIMARY_CATEGORIES, fill_value=0)
        .reset_index()
    )
    for column in ["rule_override", "semantic_similarity"]:
        if column not in summary:
            summary[column] = 0
    summary["total"] = summary["rule_override"] + summary["semantic_similarity"]
    summary["rule_override_ratio"] = summary["rule_override"] / summary["total"].replace(0, np.nan)
    detail.to_csv(output_dir / "v1_decision_source_detail.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "v1_decision_source_by_category.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    input_path = root / "data" / "processed" / "prompt_label_review_100_human_completed.csv"
    output_dir = root / "data" / "processed" / "weak_label_evaluation"
    image_dir = root / "images" / "weak_label_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    checks, inconsistencies = validate_review(df)
    checks.to_csv(output_dir / "review_file_validation.csv", index=False, encoding="utf-8-sig")
    inconsistencies.to_csv(output_dir / "is_correct_inconsistencies.csv", index=False, encoding="utf-8-sig")
    print(checks.to_string(index=False))
    if not checks["passed"].all():
        raise SystemExit("Human review validation failed; no labels were modified.")

    result = evaluate_v1(df, output_dir, image_dir)
    analyze_v1_decision_sources(df, output_dir)
    print(f"\nV1 accuracy: {result['accuracy']:.4f}")
    print(f"V1 Cohen's Kappa: {result['kappa']:.4f}")


if __name__ == "__main__":
    main()
