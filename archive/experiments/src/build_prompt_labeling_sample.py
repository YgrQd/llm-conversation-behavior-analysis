from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


RANDOM_STATE = 42
REPRESENTATIVE_PER_CLUSTER = 20
RANDOM_PER_CLUSTER = 30
GLOBAL_RANDOM_SIZE = 200
FINAL_K = 8


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    topic_dir = project_root / "data" / "processed" / "topic_analysis"
    processed_dir = project_root / "data" / "processed"
    docs_dir = project_root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    representative_path = topic_dir / "representative_prompts.csv"
    random_path = topic_dir / "random_prompts_by_cluster.csv"
    assignments_path = topic_dir / "prompt_topic_assignments.csv"
    embeddings_path = topic_dir / "prompt_embeddings_all-MiniLM-L6-v2.npy"

    representative_prompts = pd.read_csv(representative_path)
    random_prompts = pd.read_csv(random_path)
    assignments = pd.read_csv(assignments_path)
    embeddings = np.load(embeddings_path)

    if len(assignments) != len(embeddings):
        raise ValueError(
            f"assignments rows ({len(assignments)}) and embeddings rows ({len(embeddings)}) do not match."
        )

    required_columns = {"conversation_id", "first_prompt", "cluster"}
    missing_columns = required_columns - set(assignments.columns)
    if missing_columns:
        raise ValueError(f"prompt_topic_assignments.csv missing columns: {sorted(missing_columns)}")

    # Keep these reads explicit so the script documents all three required source files.
    source_file_summary = pd.DataFrame(
        [
            {"file": representative_path.name, "rows": len(representative_prompts)},
            {"file": random_path.name, "rows": len(random_prompts)},
            {"file": assignments_path.name, "rows": len(assignments)},
        ]
    )

    # Refit K-Means with the same random seed to recover cluster centers. If labels do not match
    # saved assignments exactly, fall back to assigned-label centroids to preserve saved cluster ids.
    kmeans = KMeans(n_clusters=FINAL_K, random_state=RANDOM_STATE, n_init=10)
    fitted_labels = kmeans.fit_predict(embeddings)
    saved_labels = assignments["cluster"].to_numpy()
    labels_match = np.array_equal(fitted_labels, saved_labels)

    if labels_match:
        centers = kmeans.cluster_centers_
        center_method = "refit_kmeans_centers"
    else:
        centers = np.vstack(
            [
                embeddings[assignments["cluster"].eq(cluster_id).to_numpy()].mean(axis=0)
                for cluster_id in sorted(assignments["cluster"].unique())
            ]
        )
        center_method = "assigned_label_mean_centroids"

    representative_samples = []
    random_samples = []

    for cluster_id in sorted(assignments["cluster"].unique()):
        cluster_mask = assignments["cluster"].eq(cluster_id).to_numpy()
        cluster_indices = np.where(cluster_mask)[0]
        cluster_embeddings = embeddings[cluster_indices]
        distances = np.linalg.norm(cluster_embeddings - centers[int(cluster_id)], axis=1)

        nearest_indices = cluster_indices[np.argsort(distances)[:REPRESENTATIVE_PER_CLUSTER]]
        representative_sample = assignments.iloc[nearest_indices][
            ["conversation_id", "first_prompt", "cluster"]
        ].copy()
        representative_sample["sample_source"] = "cluster_representative"
        representative_sample["distance_to_center"] = np.sort(distances)[:REPRESENTATIVE_PER_CLUSTER]
        representative_samples.append(representative_sample)

        random_sample = assignments.loc[assignments["cluster"].eq(cluster_id), [
            "conversation_id",
            "first_prompt",
            "cluster",
        ]].sample(
            n=min(RANDOM_PER_CLUSTER, int(cluster_mask.sum())),
            random_state=RANDOM_STATE + int(cluster_id),
        )
        random_sample = random_sample.copy()
        random_sample["sample_source"] = "cluster_random"
        random_sample["distance_to_center"] = np.nan
        random_samples.append(random_sample)

    cluster_sample = pd.concat(representative_samples + random_samples, ignore_index=True)
    cluster_sample = (
        cluster_sample.sort_values(
            by=["conversation_id", "sample_source"],
            key=lambda s: s.map({"cluster_representative": 0, "cluster_random": 1}).fillna(9)
            if s.name == "sample_source"
            else s,
        )
        .drop_duplicates(subset=["conversation_id"], keep="first")
        .copy()
    )

    selected_ids = set(cluster_sample["conversation_id"])
    global_pool = assignments[~assignments["conversation_id"].isin(selected_ids)].copy()
    global_sample = global_pool[["conversation_id", "first_prompt", "cluster"]].sample(
        n=min(GLOBAL_RANDOM_SIZE, len(global_pool)),
        random_state=RANDOM_STATE,
    )
    global_sample = global_sample.copy()
    global_sample["sample_source"] = "global_random"
    global_sample["distance_to_center"] = np.nan

    labeling_sample = pd.concat([cluster_sample, global_sample], ignore_index=True)
    labeling_sample["first_prompt_length"] = labeling_sample["first_prompt"].fillna("").astype(str).str.len()
    labeling_sample = labeling_sample[
        ["conversation_id", "first_prompt", "cluster", "sample_source", "first_prompt_length", "distance_to_center"]
    ].sort_values(["sample_source", "cluster", "conversation_id"])

    output_path = processed_dir / "prompt_labeling_sample.csv"
    labeling_sample.to_csv(output_path, index=False, encoding="utf-8-sig")

    stats_dir = topic_dir / "labeling_sample_stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    total_summary = pd.DataFrame(
        [
            {"metric": "total_labeling_sample_rows", "value": len(labeling_sample)},
            {"metric": "unique_conversation_id", "value": labeling_sample["conversation_id"].nunique()},
            {"metric": "source_files_representative_rows", "value": len(representative_prompts)},
            {"metric": "source_files_random_rows", "value": len(random_prompts)},
            {"metric": "source_files_assignments_rows", "value": len(assignments)},
            {"metric": "kmeans_center_method", "value": center_method},
            {"metric": "refit_labels_match_saved_assignments", "value": labels_match},
        ]
    )
    cluster_counts = (
        labeling_sample["cluster"].value_counts().sort_index().rename_axis("cluster").reset_index(name="sample_count")
    )
    source_counts = (
        labeling_sample["sample_source"].value_counts().rename_axis("sample_source").reset_index(name="sample_count")
    )
    length_distribution = labeling_sample["first_prompt_length"].describe(
        percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    ).reset_index()
    length_distribution.columns = ["statistic", "value"]

    source_file_summary.to_csv(stats_dir / "source_file_summary.csv", index=False, encoding="utf-8-sig")
    total_summary.to_csv(stats_dir / "total_summary.csv", index=False, encoding="utf-8-sig")
    cluster_counts.to_csv(stats_dir / "cluster_sample_counts.csv", index=False, encoding="utf-8-sig")
    source_counts.to_csv(stats_dir / "sample_source_counts.csv", index=False, encoding="utf-8-sig")
    length_distribution.to_csv(stats_dir / "prompt_length_distribution.csv", index=False, encoding="utf-8-sig")

    markdown_path = docs_dir / "prompt_labeling_taxonomy_design.md"
    markdown_path.write_text(
        """# Prompt 任务标签体系设计说明

## 为什么不直接采用 K-Means 聚类结果

本阶段已经使用 `all-MiniLM-L6-v2` 生成 384 维 Sentence Embedding，并对 8,691 条有效 Prompt 进行了 K-Means 聚类测试。K=8 时 Silhouette Score 最高，为 0.061104。

但从人工抽查结果看，Cluster 同时受到任务类型、语言、技术领域和表达形式影响。部分 Cluster 之间存在语义重叠，例如编程类 Prompt 可能同时按代码文本、API 文档、Python 请求或 ChatGPT 使用场景被分散到不同簇中。因此，K-Means 更适合作为探索性工具，而不适合直接作为最终 Prompt 主题分类标签。

## 为什么需要人工样本检查

最终用于项目展示的 Prompt 任务标签需要具备可解释性、稳定性和业务含义。仅依赖无监督聚类容易把“语言差异”“文本格式差异”“代码片段长度”等因素误当作任务主题。

因此，本阶段先构建人工检查样本：

- 每个 Cluster 中距离中心最近的代表性 Prompt；
- 每个 Cluster 中随机抽取的 Prompt；
- 从全部有效 Prompt 中额外随机抽取的全局样本。

这样既能观察 K-Means 认为典型的样本，也能避免标签体系完全受聚类结构影响。

## 下一阶段：LLM 辅助标注与质量验证

下一阶段可以先由人工基于样本设计 Prompt 任务标签体系，例如编程、写作、知识问答、翻译、学习辅导、商业营销、生活建议等，但具体标签必须以样本检查结果为准。

在标签体系稳定后，可以使用 LLM API 对全量 Prompt 进行辅助标注。为了保证标注质量，需要进行人工抽样验证：

- 从每个标签中抽取样本，检查标签是否符合 Prompt 真实任务；
- 对边界样本设置 `Other` 或 `Ambiguous` 类别；
- 统计人工审核通过率和常见错误类型；
- 必要时迭代标签定义和 Prompt 标注规则。

注意：LLM 标注结果只能视为辅助分类结果，需要人工抽样验证后才能用于正式分析。
""",
        encoding="utf-8",
    )

    print("Created:", output_path)
    print("Stats saved to:", stats_dir)
    print("Markdown saved to:", markdown_path)
    print("\nTotal summary:")
    print(total_summary.to_string(index=False))
    print("\nCluster counts:")
    print(cluster_counts.to_string(index=False))
    print("\nSample source counts:")
    print(source_counts.to_string(index=False))
    print("\nPrompt length distribution:")
    print(length_distribution.to_string(index=False))


if __name__ == "__main__":
    main()
