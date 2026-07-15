from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import cohen_kappa_score

from evaluate_weak_labels import PRIMARY_CATEGORIES


def category_performance(df: pd.DataFrame, prediction_column: str, prefix: str) -> pd.DataFrame:
    correct = df[prediction_column].eq(df["human_primary_category"])
    by_predicted = (
        df.assign(correct=correct)
        .groupby(prediction_column)
        .agg(sample_count=("conversation_id", "size"), correct_count=("correct", "sum"), precision=("correct", "mean"))
        .reindex(PRIMARY_CATEGORIES, fill_value=0)
    )
    by_human = (
        df.assign(correct=correct)
        .groupby("human_primary_category")
        .agg(human_support=("conversation_id", "size"), recalled_count=("correct", "sum"), recall=("correct", "mean"))
        .reindex(PRIMARY_CATEGORIES, fill_value=0)
    )
    result = by_predicted.join(by_human).reset_index().rename(columns={prediction_column: "primary_category", "index": "primary_category"})
    return result.add_prefix(f"{prefix}_").rename(columns={f"{prefix}_primary_category": "primary_category"})


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    input_path = root / "data" / "processed" / "prompt_label_review_100_v2.csv"
    output_dir = root / "data" / "processed" / "weak_label_evaluation"
    image_dir = root / "images" / "weak_label_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    human = df["human_primary_category"]
    old = df["old_primary_category"]
    new = df["new_primary_category"]
    old_correct = old.eq(human)
    new_correct = new.eq(human)
    changed = old.ne(new)

    v1_accuracy = float(old_correct.mean())
    v2_accuracy = float(new_correct.mean())
    v1_kappa = float(cohen_kappa_score(human, old, labels=PRIMARY_CATEGORIES))
    v2_kappa = float(cohen_kappa_score(human, new, labels=PRIMARY_CATEGORIES))
    fixed = int((~old_correct & new_correct).sum())
    regressed = int((old_correct & ~new_correct).sum())

    metrics = pd.DataFrame(
        [
            {"metric": "sample_count", "value": len(df)},
            {"metric": "v1_accuracy", "value": v1_accuracy},
            {"metric": "v2_accuracy", "value": v2_accuracy},
            {"metric": "accuracy_improvement_percentage_points", "value": (v2_accuracy - v1_accuracy) * 100},
            {"metric": "v1_cohen_kappa", "value": v1_kappa},
            {"metric": "v2_cohen_kappa", "value": v2_kappa},
            {"metric": "changed_label_count", "value": int(changed.sum())},
            {"metric": "errors_fixed", "value": fixed},
            {"metric": "correct_to_incorrect", "value": regressed},
            {"metric": "v2_remaining_error_count", "value": int((~new_correct).sum())},
        ]
    )

    v1_category = category_performance(df, "old_primary_category", "v1")
    v2_category = category_performance(df, "new_primary_category", "v2")
    comparison = v1_category.merge(v2_category, on="primary_category", how="outer")
    comparison["precision_change"] = comparison["v2_precision"] - comparison["v1_precision"]
    comparison["recall_change"] = comparison["v2_recall"] - comparison["v1_recall"]

    confusion = pd.crosstab(human, new).reindex(index=PRIMARY_CATEGORIES, columns=PRIMARY_CATEGORIES, fill_value=0)
    confusion.index.name = "human_primary_category"
    remaining_errors = df.loc[~new_correct].copy()
    remaining_errors["error_pair"] = remaining_errors["human_primary_category"] + " <- " + remaining_errors["new_primary_category"]

    metrics.to_csv(output_dir / "v2_metrics.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "v2_confusion_matrix.csv", encoding="utf-8-sig")
    comparison.to_csv(output_dir / "v1_v2_comparison.csv", index=False, encoding="utf-8-sig")
    remaining_errors.to_csv(output_dir / "v2_remaining_errors.csv", index=False, encoding="utf-8-sig")

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 9))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Greens", cbar=False)
    plt.title("V2 Weak Labels: Confusion Matrix")
    plt.xlabel("V2 weak label")
    plt.ylabel("Human label")
    plt.tight_layout()
    plt.savefig(image_dir / "v2_confusion_matrix.png", dpi=180)
    plt.close()

    accuracy_plot = pd.DataFrame(
        {"version": ["V1", "V2"], "accuracy": [v1_accuracy, v2_accuracy]}
    )
    plt.figure(figsize=(6, 5))
    ax = sns.barplot(data=accuracy_plot, x="version", y="accuracy", color="#59A14F")
    ax.set_ylim(0, 1)
    for index, value in enumerate(accuracy_plot["accuracy"]):
        ax.text(index, value + 0.02, f"{value:.1%}", ha="center", va="bottom")
    plt.title("Development Sample Accuracy: V1 vs V2")
    plt.xlabel("")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(image_dir / "v1_v2_accuracy.png", dpi=180)
    plt.close()

    print(metrics.to_string(index=False))
    print("\nV2 remaining errors by pair:")
    print(remaining_errors["error_pair"].value_counts().to_string())


if __name__ == "__main__":
    main()
