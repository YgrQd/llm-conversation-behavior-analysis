from pathlib import Path
import random
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score


warnings.filterwarnings("ignore")

RANDOM_STATE = 42
MAX_PROMPT_CHARS = 1000
MODEL_NAME = "all-MiniLM-L6-v2"


def classify_language_heuristic(text: str) -> str:
    text = "" if pd.isna(text) else str(text).strip()
    if not text:
        return "empty"

    letters = re.findall(r"[A-Za-z]", text)
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    visible_chars = re.findall(r"\S", text)
    if not visible_chars:
        return "empty"

    alpha_ratio = len(letters) / len(visible_chars)
    cjk_ratio = len(cjk_chars) / len(visible_chars)
    if cjk_ratio >= 0.2:
        return "contains_cjk"
    if alpha_ratio >= 0.6:
        return "mostly_english"
    if alpha_ratio >= 0.3:
        return "mixed_or_short_english"
    return "non_english_or_symbol_heavy"


def preprocess_prompt(text: str, max_chars: int = MAX_PROMPT_CHARS) -> str:
    text = "" if pd.isna(text) else str(text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].strip()
    return text


def top_keywords_for_cluster(topic_df: pd.DataFrame, cluster_id: int, top_n: int = 15) -> str:
    custom_stop_words = [
        "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "is", "are",
        "this", "that", "it", "as", "be", "by", "from", "you", "your", "i", "me", "my",
        "can", "could", "would", "should", "please", "help", "make", "write", "tell",
        "what", "how", "why", "when", "where", "which", "about", "using", "use", "need",
    ]
    texts = topic_df.loc[topic_df["cluster"].eq(cluster_id), "prompt_for_embedding"]
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words=custom_stop_words,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_+#.-]{1,}\b",
        min_df=2,
        max_features=3000,
    )
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return ""

    counts = np.asarray(matrix.sum(axis=0)).ravel()
    keywords = np.array(vectorizer.get_feature_names_out())
    top_indices = counts.argsort()[::-1][:top_n]
    return ", ".join(keywords[top_indices].tolist())


def main() -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    sns.set_theme(style="whitegrid")

    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"
    output_dir = processed_dir / "topic_analysis"
    image_dir = project_root / "images" / "topic_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    messages = pd.read_csv(processed_dir / "messages.csv")
    conversation_features = pd.read_csv(processed_dir / "conversation_features.csv")

    user_messages = messages[messages["role_group"].eq("user")].copy()
    user_messages = user_messages.sort_values(["conversation_id", "message_order"])
    first_prompts = (
        user_messages.groupby("conversation_id", as_index=False)
        .first()[["conversation_id", "message"]]
        .rename(columns={"message": "first_prompt"})
    )

    topic_df = first_prompts.merge(
        conversation_features[["conversation_id", "conversation_rounds", "total_messages"]],
        on="conversation_id",
        how="inner",
    )
    topic_df = topic_df[topic_df["conversation_rounds"] >= 1].copy()
    topic_df["first_prompt"] = topic_df["first_prompt"].fillna("").astype(str)
    topic_df["first_prompt_length"] = topic_df["first_prompt"].str.len()
    topic_df["language_group"] = topic_df["first_prompt"].apply(classify_language_heuristic)
    topic_df["prompt_for_embedding"] = topic_df["first_prompt"].apply(preprocess_prompt)
    topic_df["prompt_for_embedding_length"] = topic_df["prompt_for_embedding"].str.len()
    topic_df["was_truncated"] = topic_df["first_prompt_length"] > MAX_PROMPT_CHARS
    topic_df = topic_df[topic_df["prompt_for_embedding"].str.len() > 0].copy()
    topic_df = topic_df.reset_index(drop=True)

    quality_summary = pd.DataFrame(
        {
            "item": [
                "rows_after_preprocessing",
                "unique_conversations",
                "duplicated_first_prompt_rows",
                "truncated_prompts",
                "median_first_prompt_length",
                "median_embedding_text_length",
            ],
            "value": [
                len(topic_df),
                topic_df["conversation_id"].nunique(),
                topic_df["first_prompt"].duplicated(keep=False).sum(),
                topic_df["was_truncated"].sum(),
                topic_df["first_prompt_length"].median(),
                topic_df["prompt_for_embedding_length"].median(),
            ],
        }
    )
    quality_summary.to_csv(output_dir / "quality_summary.csv", index=False, encoding="utf-8-sig")

    language_summary = (
        topic_df["language_group"]
        .value_counts()
        .rename_axis("language_group")
        .reset_index(name="count")
    )
    language_summary["ratio"] = language_summary["count"] / len(topic_df)
    language_summary.to_csv(output_dir / "language_summary.csv", index=False, encoding="utf-8-sig")

    print("Loading local SentenceTransformer model...")
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    print("Embedding dimension:", model.get_sentence_embedding_dimension())

    print("Encoding prompts...")
    embeddings = model.encode(
        topic_df["prompt_for_embedding"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings)
    np.save(output_dir / "prompt_embeddings_all-MiniLM-L6-v2.npy", embeddings)
    print("Embeddings shape:", embeddings.shape)

    k_results = []
    kmeans_models = {}
    for k in range(4, 13):
        print(f"Clustering K={k}...")
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        score = silhouette_score(embeddings, labels, metric="cosine")
        cluster_sizes = pd.Series(labels).value_counts().sort_index()
        k_results.append(
            {
                "k": k,
                "silhouette_score": score,
                "min_cluster_size": cluster_sizes.min(),
                "max_cluster_size": cluster_sizes.max(),
                "smallest_cluster_ratio": cluster_sizes.min() / len(labels),
                "largest_cluster_ratio": cluster_sizes.max() / len(labels),
            }
        )
        kmeans_models[k] = kmeans

    k_results_df = pd.DataFrame(k_results)
    k_results_df.to_csv(output_dir / "kmeans_k_selection.csv", index=False, encoding="utf-8-sig")

    candidate_k_df = k_results_df[
        (k_results_df["smallest_cluster_ratio"] >= 0.02)
        & (k_results_df["largest_cluster_ratio"] <= 0.50)
    ].copy()
    if candidate_k_df.empty:
        candidate_k_df = k_results_df.copy()
    final_k = int(candidate_k_df.sort_values("silhouette_score", ascending=False).iloc[0]["k"])
    final_kmeans = kmeans_models[final_k]
    topic_df["cluster"] = final_kmeans.labels_
    topic_df["topic_name"] = "Cluster " + topic_df["cluster"].astype(str)

    cluster_summary = (
        topic_df["cluster"].value_counts().sort_index().rename_axis("cluster").reset_index(name="count")
    )
    cluster_summary["ratio"] = cluster_summary["count"] / len(topic_df)
    cluster_summary["top_keywords"] = [
        top_keywords_for_cluster(topic_df, cluster_id, top_n=15)
        for cluster_id in cluster_summary["cluster"]
    ]
    cluster_summary["topic_name"] = "Cluster " + cluster_summary["cluster"].astype(str)
    cluster_summary.to_csv(output_dir / "cluster_summary.csv", index=False, encoding="utf-8-sig")

    representative_rows = []
    random_rows = []
    for cluster_id in sorted(topic_df["cluster"].unique()):
        cluster_indices = np.where(topic_df["cluster"].values == cluster_id)[0]
        cluster_embeddings = embeddings[cluster_indices]
        center = final_kmeans.cluster_centers_[cluster_id]
        distances = np.linalg.norm(cluster_embeddings - center, axis=1)
        nearest_local_indices = np.argsort(distances)[:10]
        nearest_indices = cluster_indices[nearest_local_indices]

        rep = topic_df.iloc[nearest_indices][
            ["conversation_id", "cluster", "first_prompt", "conversation_rounds", "total_messages"]
        ].copy()
        rep["distance_to_center"] = distances[nearest_local_indices]
        representative_rows.append(rep)

        sample = topic_df[topic_df["cluster"].eq(cluster_id)].sample(
            n=min(10, (topic_df["cluster"].eq(cluster_id)).sum()),
            random_state=RANDOM_STATE,
        )[["conversation_id", "cluster", "first_prompt", "conversation_rounds", "total_messages"]]
        random_rows.append(sample)

    pd.concat(representative_rows, ignore_index=True).to_csv(
        output_dir / "representative_prompts.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(random_rows, ignore_index=True).to_csv(
        output_dir / "random_prompts_by_cluster.csv", index=False, encoding="utf-8-sig"
    )

    topic_behavior_df = topic_df[
        ["conversation_id", "cluster", "topic_name", "first_prompt", "first_prompt_length"]
    ].merge(conversation_features, on="conversation_id", how="left")
    topic_behavior_df["is_multi_turn"] = topic_behavior_df["conversation_rounds"] > 1
    topic_behavior_summary = (
        topic_behavior_df.groupby(["cluster", "topic_name"], as_index=False)
        .agg(
            conversation_count=("conversation_id", "nunique"),
            conversation_rounds_median=("conversation_rounds", "median"),
            conversation_rounds_mean=("conversation_rounds", "mean"),
            multi_turn_rate=("is_multi_turn", "mean"),
            first_prompt_length_median=("first_prompt_length", "median"),
            total_messages_median=("total_messages", "median"),
        )
        .sort_values("conversation_count", ascending=False)
    )
    topic_behavior_summary.to_csv(
        output_dir / "topic_behavior_summary.csv", index=False, encoding="utf-8-sig"
    )
    topic_df.to_csv(output_dir / "prompt_topic_assignments.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(9, 5))
    sns.lineplot(data=k_results_df, x="k", y="silhouette_score", marker="o")
    plt.title("Silhouette Score by Number of Clusters")
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.xticks(list(range(4, 13)))
    plt.tight_layout()
    plt.savefig(image_dir / "k_silhouette_score.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.barplot(data=cluster_summary, x="topic_name", y="count", color="#4C78A8")
    plt.title("Prompt Count by Cluster")
    plt.xlabel("Prompt topic")
    plt.ylabel("Number of conversations")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(image_dir / "cluster_count_distribution.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 5))
    plot_df = topic_behavior_summary.sort_values("multi_turn_rate", ascending=False)
    sns.barplot(data=plot_df, x="topic_name", y="multi_turn_rate", color="#59A14F")
    plt.title("Multi-turn Rate by Prompt Topic")
    plt.xlabel("Prompt topic")
    plt.ylabel("Multi-turn rate")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(image_dir / "topic_multi_turn_rate.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 5))
    plot_df = topic_behavior_summary.sort_values("conversation_rounds_median", ascending=False)
    sns.barplot(data=plot_df, x="topic_name", y="conversation_rounds_median", color="#F28E2B")
    plt.title("Median Conversation Rounds by Prompt Topic")
    plt.xlabel("Prompt topic")
    plt.ylabel("Median conversation rounds")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(image_dir / "topic_conversation_rounds_median.png", dpi=160)
    plt.close()

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    embedding_2d = pca.fit_transform(embeddings)
    pca_df = pd.DataFrame(
        {
            "pc1": embedding_2d[:, 0],
            "pc2": embedding_2d[:, 1],
            "topic_name": topic_df["topic_name"].values,
        }
    )
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=pca_df,
        x="pc1",
        y="pc2",
        hue="topic_name",
        palette="tab10",
        s=18,
        alpha=0.65,
        linewidth=0,
    )
    plt.title("PCA Projection of Prompt Embeddings")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend(title="Prompt topic", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(image_dir / "prompt_embedding_pca.png", dpi=160)
    plt.close()

    print("\nFinal K:", final_k)
    print("\nK selection:")
    print(k_results_df.to_string(index=False))
    print("\nCluster summary:")
    print(cluster_summary.to_string(index=False))
    print("\nTopic behavior summary:")
    print(topic_behavior_summary.to_string(index=False))
    print("\nOutputs saved to:", output_dir)
    print("Images saved to:", image_dir)


if __name__ == "__main__":
    main()
