from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score

from classify_with_bge_m3 import PRIMARY_CATEGORIES


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    completed = root / "data/processed/prompt_label_review_holdout_100_human_completed.csv"
    output_dir = root / "data/processed/model_comparison/bge_m3"
    image_dir = root / "images/model_comparison/bge_m3"
    predictions_path = output_dir / "holdout_predictions_bge_m3.csv"
    if not predictions_path.exists():
        raise FileNotFoundError("Run classify_with_bge_m3.py before evaluation")
    if not completed.exists():
        print(f"Human labels not found: {completed}")
        print("Predictions are preserved; accuracy and label-based evaluation were not computed.")
        return

    # Human labels enter the workflow only here, after predictions are saved.
    human = pd.read_csv(completed, usecols=["conversation_id", "human_primary_category"])
    if len(human) != 100 or human["human_primary_category"].fillna("").str.strip().eq("").any():
        print("Human-label file is incomplete; label-based evaluation was not computed.")
        return
    pred = pd.read_csv(predictions_path)
    mini = pd.read_csv(root / "data/processed/prompt_label_review_holdout_100_predicted.csv", usecols=["conversation_id", "v2_primary_category"])
    df = pred.merge(human, on="conversation_id", validate="one_to_one").merge(mini, on="conversation_id", validate="one_to_one")
    y, bge, mini_y = df["human_primary_category"], df["predicted_category"], df["v2_primary_category"]

    def metrics(name: str, values: pd.Series) -> dict[str, object]:
        return {"model": name, "accuracy": accuracy_score(y, values),
                "macro_precision": precision_score(y, values, labels=PRIMARY_CATEGORIES, average="macro", zero_division=0),
                "macro_recall": recall_score(y, values, labels=PRIMARY_CATEGORIES, average="macro", zero_division=0),
                "macro_f1": f1_score(y, values, labels=PRIMARY_CATEGORIES, average="macro", zero_division=0),
                "weighted_f1": f1_score(y, values, labels=PRIMARY_CATEGORIES, average="weighted", zero_division=0),
                "cohen_kappa": cohen_kappa_score(y, values, labels=PRIMARY_CATEGORIES)}
    metrics_df = pd.DataFrame([metrics("MiniLM_V2", mini_y), metrics("BGE_M3", bge)])
    metrics_df.to_csv(output_dir / "bge_m3_metrics.csv", index=False, encoding="utf-8-sig")
    report = pd.DataFrame(classification_report(y, bge, labels=PRIMARY_CATEGORIES, output_dict=True, zero_division=0)).T
    report.to_csv(output_dir / "bge_m3_classification_report.csv", encoding="utf-8-sig")
    matrix = pd.DataFrame(confusion_matrix(y, bge, labels=PRIMARY_CATEGORIES), index=PRIMARY_CATEGORIES, columns=PRIMARY_CATEGORIES)
    matrix.to_csv(output_dir / "bge_m3_confusion_matrix.csv", encoding="utf-8-sig")
    df["bge_correct"] = bge.eq(y); df["minilm_correct"] = mini_y.eq(y)
    df.to_csv(output_dir / "bge_vs_minilm_evaluation.csv", index=False, encoding="utf-8-sig")

    multilingual = df["detected_language"].ne("English_or_Latin")
    long_text = df["token_count"] >= df["token_count"].quantile(.95)
    subset_rows = []
    for subset, mask in [("multilingual", multilingual), ("english_or_latin", ~multilingual), ("long_text_p95", long_text)]:
        for model, values in [("MiniLM_V2", mini_y), ("BGE_M3", bge)]:
            subset_rows.append({"subset": subset, "model": model, "count": int(mask.sum()), "accuracy": accuracy_score(y[mask], values[mask])})
    pd.DataFrame(subset_rows).to_csv(output_dir / "subset_metrics.csv", index=False, encoding="utf-8-sig")

    metrics_df.set_index("model")[["accuracy", "macro_f1"]].plot.bar(figsize=(7, 5)); plt.ylim(0, 1); plt.tight_layout()
    plt.savefig(image_dir / "accuracy_macro_f1_comparison.png", dpi=180); plt.close()
    plt.figure(figsize=(12, 9)); sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues"); plt.tight_layout()
    plt.savefig(image_dir / "bge_m3_confusion_matrix.png", dpi=180); plt.close()
    sub = pd.DataFrame(subset_rows); sub[sub["subset"] == "multilingual"].plot.bar(x="model", y="accuracy", legend=False, figsize=(6, 5)); plt.ylim(0, 1); plt.tight_layout()
    plt.savefig(image_dir / "multilingual_accuracy_comparison.png", dpi=180); plt.close()
    df.assign(margin_bin=pd.qcut(df["similarity_margin"], q=min(5, df["similarity_margin"].nunique()), duplicates="drop")).groupby("margin_bin", observed=True)["bge_correct"].mean().plot(marker="o", figsize=(8, 5)); plt.tight_layout()
    plt.savefig(image_dir / "similarity_margin_accuracy.png", dpi=180); plt.close()
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
