from __future__ import annotations

import shutil
import re
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
import seaborn as sns


NOTEBOOK_INFO = {
    "01_data_understanding.ipynb": (
        "Understand and reconstruct the nested conversation dataset.",
        "Raw JSON/JSONL files in `data/raw/`.",
        "Schema inspection, nested-record expansion, missing-value and consistency checks.",
        "Message-level and conversation-level processed tables.",
        "The nested source must be expanded before behavior analysis; special records without valid user turns require explicit handling.",
        "Public conversation data may contain malformed, missing, duplicated, or heterogeneous multilingual content.",
        "The structured tables become the input to conversation behavior EDA.",
    ),
    "02_behavior_eda.ipynb": (
        "Describe conversation depth, message roles, and user/assistant length patterns.",
        "`data/processed/messages.csv` and `conversation_features.csv`.",
        "Descriptive statistics, long-tail-aware distributions, medians, and quantiles.",
        "Conversation-level behavior summaries and exploratory figures.",
        "The data contain 9,583 conversations; among valid conversations, 72.53% are multi-turn. Median user and assistant message lengths are 73 and 449 characters.",
        "Behavior distributions are strongly skewed, so means alone can be misleading.",
        "The next stage tests whether shallow initial-Prompt features explain conversation depth.",
    ),
    "03_initial_prompt_analysis.ipynb": (
        "Test whether shallow characteristics of the first Prompt relate to later conversation depth.",
        "Structured messages and conversation features for valid conversations.",
        "Initial-Prompt extraction, length/structure features, correlations, and grouped comparisons.",
        "Initial-Prompt feature tables and behavior comparisons.",
        "Initial Prompt length has near-zero correlation with conversation rounds; shallow length alone provides little explanation.",
        "Correlation is not causation, and surface features cannot represent semantic intent.",
        "The next stage introduces semantic embeddings and topic exploration.",
    ),
    "04_prompt_topic_analysis.ipynb": (
        "Explore latent Prompt structure with sentence embeddings and K-Means before defining the final taxonomy.",
        "Valid initial Prompts and conversation behavior features.",
        "Sentence embeddings, K-Means, silhouette score, representative-Prompt inspection, and cluster behavior summaries.",
        "Exploratory cluster tables and diagnostic figures.",
        "Embedding and K-Means reveal semantic structure, but clusters are sensitive to K and are not sufficiently stable or interpretable as final business topics.",
        "Unsupervised clusters are exploratory groupings rather than verified topic labels.",
        "The final stage uses a frozen multilingual BGE-M3 prototype taxonomy for interpretable predicted topics.",
    ),
    "05_topic_behavior_analysis.ipynb": (
        "Compare conversation depth and multi-turn behavior across frozen BGE-M3 predicted Prompt topics.",
        "`data/processed/bge_m3_full/` prediction, behavior, regression, and robustness tables.",
        "Descriptive summaries, Kruskal-Wallis/Dunn analysis, logistic regression, high-confidence and duplicate-Prompt sensitivity checks.",
        "Final topic-behavior tables, statistical results, robustness evidence, and portfolio figures.",
        "Predicted topics differ in multi-turn tendency, but epsilon-squared and McFadden pseudo R² are low; adjusted associations are not causal effects.",
        "BGE-M3 categories are model predictions rather than human ground truth, and language detection/classification uncertainty remains.",
        "The outputs support the final README, one-page summary, resume description, and interview narrative.",
    ),
}


def style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({"figure.figsize": (12, 6.5), "figure.dpi": 120, "savefig.dpi": 180, "axes.titleweight": "bold", "axes.titlesize": 17, "axes.labelsize": 13, "legend.fontsize": 10})


def save(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()


def prepare_notebooks(root: Path) -> None:
    for filename, info in NOTEBOOK_INFO.items():
        path = root / "notebooks" / filename
        notebook = nbformat.read(path, as_version=4)
        objective, inputs, methods, outputs, finding, limitation, transition = info
        runtime_note = "\n\n> Full BGE-M3 classification can be reproduced with `src/run_bge_m3_full.py`." if filename == "05_topic_behavior_analysis.ipynb" else ""
        header = nbformat.v4.new_markdown_cell(
            f"# {path.stem.replace('_', ' ').title()}\n\n"
            f"- **Analysis objective:** {objective}\n"
            f"- **Input data:** {inputs}\n"
            f"- **Main methods:** {methods}\n"
            f"- **Outputs:** {outputs}\n\n"
            "> The final topic variable is a BGE-M3 prototype-similarity **predicted topic**, not a human ground-truth label."
            + runtime_note
        )
        footer = nbformat.v4.new_markdown_cell(
            "## Stage Summary\n\n"
            f"- **Core finding:** {finding}\n"
            f"- **Limitation:** {limitation}\n"
            f"- **Next stage:** {transition}"
        )
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
        # Replace older introductory title and avoid stacking repeated stage summaries.
        if notebook.cells and notebook.cells[0].cell_type == "markdown":
            notebook.cells[0] = header
        else:
            notebook.cells.insert(0, header)
        notebook.cells = [cell for cell in notebook.cells if "PORTFOLIO_FINAL_VISUALS" not in cell.source and "## Stage Summary" not in cell.source]
        if filename == "02_behavior_eda.ipynb":
            notebook.cells.append(nbformat.v4.new_markdown_cell("<!-- PORTFOLIO_FINAL_VISUALS -->\n## Portfolio Visuals\n\n![Conversation depth](../images/final/01_conversation_rounds_distribution.png)\n\n![Message length](../images/final/02_prompt_response_length.png)"))
        elif filename == "05_topic_behavior_analysis.ipynb":
            notebook.cells.append(nbformat.v4.new_markdown_cell("<!-- PORTFOLIO_FINAL_VISUALS -->\n## Portfolio Visuals\n\n![Topic distribution](../images/final/03_predicted_topic_distribution.png)\n\n![Multi-turn rate](../images/final/04_multi_turn_rate_by_topic.png)\n\n![Odds ratios](../images/final/07_logistic_odds_ratios.png)\n\n![Deduplication robustness](../images/final/08_deduplication_robustness.png)"))
        if notebook.cells and notebook.cells[-1].cell_type == "markdown" and "Stage Summary" in notebook.cells[-1].source:
            notebook.cells[-1] = footer
        else:
            notebook.cells.append(footer)
        notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
        nbformat.write(notebook, path)


def final_figures(root: Path) -> None:
    style()
    final = root / "images" / "final"
    final.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(root / "data/processed/conversation_features.csv")
    behavior = pd.read_csv(root / "data/processed/bge_m3_full/topic_behavior_dataset.csv")
    summary = pd.read_csv(root / "data/processed/bge_m3_full/topic_behavior_summary.csv")
    robust = pd.read_csv(root / "data/processed/bge_m3_full/logistic_robust_results.csv")
    comparison = pd.read_csv(root / "data/processed/bge_m3_full/full_vs_deduplicated_comparison.csv")

    p99 = features.conversation_rounds.quantile(.99)
    plt.figure(); sns.histplot(features.conversation_rounds.clip(upper=p99), bins=45, color="#4C78A8"); plt.title("Distribution of Conversation Rounds (Display Capped at P99)"); plt.xlabel("Conversation rounds"); plt.ylabel("Conversation count"); save(final / "01_conversation_rounds_distribution.png")

    lengths = pd.DataFrame({"Message role": ["User Prompt", "ChatGPT Response"], "Median characters": [73, 449]})
    plt.figure(figsize=(8, 6)); ax=sns.barplot(data=lengths,x="Message role",y="Median characters",hue="Message role",palette=["#4C78A8","#F58518"],legend=False); ax.bar_label(ax.containers[0],fmt="%.0f"); plt.title("Median Message Length by Role"); plt.xlabel(""); plt.ylabel("Median characters"); save(final / "02_prompt_response_length.png")

    order = summary.sort_values("conversation_count", ascending=False).predicted_category
    plt.figure(); ax=sns.barplot(data=summary,x="predicted_category",y="conversation_count",order=order,color="#4C78A8"); plt.title("BGE-M3 Predicted Prompt Topic Distribution"); plt.xlabel("Predicted topic"); plt.ylabel("Conversation count"); plt.xticks(rotation=35,ha="right"); save(final / "03_predicted_topic_distribution.png")

    plt.figure(); s=summary.sort_values("multi_turn_rate",ascending=False); ax=sns.barplot(data=s,x="predicted_category",y="multi_turn_rate",color="#59A14F"); ax.yaxis.set_major_formatter(lambda x,pos:f"{x:.0%}"); plt.ylim(0,1); plt.title("Multi-turn Rate by BGE-M3 Predicted Topic"); plt.xlabel("Predicted topic"); plt.ylabel("Multi-turn rate"); plt.xticks(rotation=35,ha="right"); save(final / "04_multi_turn_rate_by_topic.png")

    display=behavior.assign(rounds_display=behavior.conversation_rounds.clip(upper=behavior.conversation_rounds.quantile(.99))); plt.figure(figsize=(13,7)); sns.boxplot(data=display,x="predicted_category",y="rounds_display",showfliers=False,color="#72B7B2"); plt.title("Conversation Rounds by Predicted Topic (Display Capped at P99)"); plt.xlabel("Predicted topic"); plt.ylabel("Conversation rounds"); plt.xticks(rotation=35,ha="right"); save(final / "05_rounds_boxplot_by_topic.png")

    depth=pd.crosstab(behavior.predicted_category,behavior.depth_group,normalize="index").reindex(index=order,columns=["single_turn","short","medium","deep"],fill_value=0); depth.plot.bar(stacked=True,figsize=(13,7),color=["#E45756","#F2CF5B","#72B7B2","#4C78A8"]); plt.title("Conversation Depth Composition by Predicted Topic"); plt.xlabel("Predicted topic"); plt.ylabel("Share within topic"); plt.gca().yaxis.set_major_formatter(lambda x,pos:f"{x:.0%}"); plt.legend(title="Depth group",bbox_to_anchor=(1.02,1)); plt.xticks(rotation=35,ha="right"); save(final / "06_depth_group_composition.png")

    category_or=robust[robust.term.str.contains("predicted_category",regex=False)].copy(); category_or["category"]=category_or.term.str.extract(r"\[T\.(.+)\]")[0]; category_or=category_or.sort_values("odds_ratio"); plt.figure(figsize=(10,7)); plt.errorbar(category_or.odds_ratio,category_or.category,xerr=[category_or.odds_ratio-category_or.ci_95_lower,category_or.ci_95_upper-category_or.odds_ratio],fmt="o",color="#4C78A8",capsize=4); plt.axvline(1,color="black",ls="--",lw=1); plt.title("Adjusted Odds Ratios for Multi-turn Conversation (HC3 SE)"); plt.xlabel("Odds ratio vs. Knowledge_Explanation (95% CI)"); plt.ylabel("BGE-M3 predicted topic"); save(final / "07_logistic_odds_ratios.png")

    long=comparison.melt(id_vars="predicted_category",value_vars=["full_multi_turn_rate","deduplicated_multi_turn_rate"],var_name="sample",value_name="multi_turn_rate"); long["sample"]=long["sample"].map({"full_multi_turn_rate":"Full sample","deduplicated_multi_turn_rate":"Deduplicated prompts"}); plt.figure(figsize=(13,7)); sns.barplot(data=long,x="predicted_category",y="multi_turn_rate",hue="sample",order=order); plt.ylim(0,1); plt.gca().yaxis.set_major_formatter(lambda x,pos:f"{x:.0%}"); plt.title("Multi-turn Rate Robustness: Full vs. Deduplicated Prompts"); plt.xlabel("Predicted topic"); plt.ylabel("Multi-turn rate"); plt.xticks(rotation=35,ha="right"); plt.legend(title="Analysis sample"); save(final / "08_deduplication_robustness.png")


def workflow_figure(root: Path) -> None:
    style()
    output = root / "images/workflow"
    output.mkdir(parents=True, exist_ok=True)
    steps = [
        "Raw Nested\nConversations", "JSON\nParsing", "Message-level\nReconstruction", "Conversation-level\nFeature Engineering",
        "Behavior\nEDA", "Initial Prompt\nAnalysis", "Sentence\nEmbedding", "K-Means\nExploration",
        "BGE-M3 Prototype\nClassification", "Topic Behavior\nAnalysis", "Logistic\nRegression", "Robustness\nAnalysis",
    ]
    fig, ax = plt.subplots(figsize=(16, 7.5))
    ax.set_xlim(-.6, 3.6)
    ax.set_ylim(-2.7, .7)
    ax.axis("off")
    positions = [(0, 0), (1, 0), (2, 0), (3, 0), (3, -1), (2, -1), (1, -1), (0, -1), (0, -2), (1, -2), (2, -2), (3, -2)]
    colors = ["#E8F1FA"] * 4 + ["#EAF6F2"] * 4 + ["#FFF2E5"] * 4
    for i, ((x, y), label) in enumerate(zip(positions, steps)):
        ax.text(x, y, label, ha="center", va="center", fontsize=12, fontweight="semibold",
                bbox=dict(boxstyle="round,pad=.7", facecolor=colors[i], edgecolor="#4C6272", linewidth=1.4))
        if i < len(steps) - 1:
            nx, ny = positions[i + 1]
            if ny == y:
                direction = 1 if nx > x else -1
                ax.annotate("", xy=(nx - .36 * direction, ny), xytext=(x + .36 * direction, y), arrowprops=dict(arrowstyle="->", color="#4C6272", lw=1.5))
            else:
                ax.annotate("", xy=(nx, ny + .25), xytext=(x, y - .25), arrowprops=dict(arrowstyle="->", color="#4C6272", lw=1.5))
    ax.set_title("LLM Conversation Behavior Analysis Pipeline", fontsize=20, pad=16, fontweight="bold")
    save(output / "project_pipeline.png")


def redact_text(value: object, limit: int = 500) -> str:
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"\b[A-Za-z]:\\[^\s\"']+", "[REDACTED_LOCAL_PATH]", text)
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[REDACTED_EMAIL]", text)
    text = re.sub(r"https?://\S+|www\.\S+", "[REDACTED_URL]", text, flags=re.IGNORECASE)
    return text[:limit] + ("…" if len(text) > limit else "")


def portfolio_samples(root: Path) -> None:
    processed = root / "data/processed"
    sample_dir = processed / "portfolio_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    messages = pd.read_csv(processed / "messages.csv").sample(n=300, random_state=42).sort_values(["conversation_id", "message_order"])
    text_column = "message" if "message" in messages.columns else next((c for c in messages if "text" in c.lower() or "content" in c.lower()), None)
    if text_column:
        messages[text_column] = messages[text_column].map(redact_text)
    messages.to_csv(sample_dir / "messages_sample.csv", index=False, encoding="utf-8-sig")
    features = pd.read_csv(processed / "conversation_features.csv").sample(n=300, random_state=42).sort_values("conversation_id")
    features.to_csv(sample_dir / "conversation_features_sample.csv", index=False, encoding="utf-8-sig")
    categories = pd.read_csv(processed / "bge_m3_full/prompt_categories_bge_m3.csv").sample(n=300, random_state=42).sort_values("conversation_id")
    categories["first_prompt"] = categories["first_prompt"].map(redact_text)
    categories.to_csv(sample_dir / "prompt_categories_sample.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(processed / "bge_m3_full/topic_behavior_summary.csv", sample_dir / "topic_behavior_summary.csv")
    shutil.copy2(processed / "bge_m3_full/logistic_robust_results.csv", sample_dir / "logistic_regression_results.csv")
    shutil.copy2(processed / "bge_m3_full/robustness_analysis.csv", sample_dir / "robustness_analysis.csv")

    results = root / "results"
    results.mkdir(exist_ok=True)
    for name in ["topic_behavior_summary.csv", "kruskal_wallis_result.csv", "deduplicated_kruskal_result.csv", "logistic_robust_results.csv", "logistic_model_diagnostics.csv", "full_vs_deduplicated_comparison.csv"]:
        shutil.copy2(processed / "bge_m3_full" / name, results / name)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    prepare_notebooks(root)
    final_figures(root)
    workflow_figure(root)
    portfolio_samples(root)
    print("Prepared five notebooks, eight final figures, workflow diagram, portfolio samples, and compact results.")


if __name__ == "__main__":
    main()
