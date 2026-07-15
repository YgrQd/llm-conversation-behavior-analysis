from __future__ import annotations

import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-m3"
BATCH_SIZE = 1  # Reduced after the first CPU run exited at the first batch.
SCORING_METHOD = "top2_mean"  # Fixed before Holdout prediction; no label-based selection.
PRIMARY_CATEGORIES = [
    "Programming_Technical", "Business_Marketing", "Writing_Creation",
    "Knowledge_Explanation", "Education_Academic", "Translation_Language",
    "Text_Transformation", "Advice_Planning", "AI_Prompt_Engineering", "Other_Unclear",
]

# Each category has an English positive prototype, a Chinese positive prototype,
# an explicit boundary, and three typical intent descriptions. These prototypes
# were authored from the taxonomy, not copied from Holdout prompts.
CATEGORY_PROTOTYPES = {
    "Programming_Technical": [
        "The user's main intent is to build, debug, explain, or configure software, code, an API, database, system, or engineering implementation.",
        "用户的主要意图是编写或调试代码、解释技术实现、配置 API、数据库、系统或解决软件工程问题。",
        "Boundary: coursework or homework involving code may be Education_Academic; merely discussing an AI concept is not AI_Prompt_Engineering.",
        "Implement a function or application that produces working source code.",
        "Diagnose a concrete error in code, SQL, infrastructure, or a developer tool.",
        "Explain an operational software architecture, API integration, database, network, or system configuration.",
    ],
    "Business_Marketing": [
        "The user's main intent is commercial strategy, marketing, branding, sales, product positioning, customer acquisition, or business operations.",
        "用户的主要意图是营销、品牌、销售转化、产品定位、获客、商业计划或企业运营。",
        "Boundary: a general factual business question is Knowledge_Explanation, and editing supplied commercial text is Text_Transformation.",
        "Design a campaign, go-to-market plan, or social media strategy for a product.",
        "Recommend products, pricing, channels, or tactics to improve commercial performance.",
        "Create a business plan, market analysis, brand positioning, or operating strategy.",
    ],
    "Writing_Creation": [
        "The user's main intent is original imaginative writing such as fiction, poetry, scripts, lyrics, characters, role-play, or worldbuilding.",
        "用户的主要意图是创作原创故事、诗歌、剧本、歌词、角色、虚构世界或进行角色扮演。",
        "Boundary: rewriting or summarizing supplied writing is Text_Transformation rather than original creation.",
        "Write or continue a fictional story, novel scene, or narrative.",
        "Create a poem, screenplay, song, dialogue, or literary work.",
        "Develop a fictional character, setting, plot, world, or role-play scenario.",
    ],
    "Knowledge_Explanation": [
        "The user's main intent is a factual answer, concept definition, comparison, explanation, or general knowledge response.",
        "用户的主要意图是获取事实、概念定义、原理解释、事物比较或一般知识答案。",
        "Boundary: explicit coursework belongs to Education_Academic; a request to operate or code a system belongs to Programming_Technical.",
        "Explain what a concept means or how a phenomenon works.",
        "Answer a recognizable factual, historical, legal, scientific, or everyday question.",
        "Compare concepts or provide an informative overview without a requested action plan.",
    ],
    "Education_Academic": [
        "The user's main intent is teaching, learning, coursework, homework, exams, lessons, academic research, or scholarly writing.",
        "用户的主要意图是教学、学习、课程作业、考试、课堂活动、论文研究或学术任务。",
        "Boundary: a general explanation without a course or academic purpose is Knowledge_Explanation; educational code assignments can remain academic.",
        "Solve or explain a school-style exercise, exam question, or assignment.",
        "Design a lesson, curriculum, learning outcome, quiz, or classroom activity.",
        "Support a thesis, research paper, literature analysis, or academic methodology.",
    ],
    "Translation_Language": [
        "The user's main intent is actual translation between languages, grammar correction, vocabulary, pronunciation, or language learning.",
        "用户的主要意图是真正进行跨语言翻译、语法纠正、词汇辨析、发音指导或语言学习。",
        "Boundary: writing in Chinese, Korean, or Vietnamese, or merely saying answer in English, Chinese, or Portuguese, does not make the task translation.",
        "Translate supplied content from one named language into another.",
        "Correct grammar, explain word usage, vocabulary, pronunciation, or idioms.",
        "Practice or teach a language skill where language itself is the task.",
    ],
    "Text_Transformation": [
        "The user's main intent is to summarize, rewrite, polish, extract, format, shorten, expand, or otherwise transform supplied material.",
        "用户的主要意图是对已有文本进行总结、改写、润色、提取、格式化、缩写或扩写。",
        "Boundary: creating original fiction is Writing_Creation, while answering a factual question about a topic is Knowledge_Explanation.",
        "Summarize or extract information from an article, transcript, document, or content.",
        "Rewrite, proofread, polish, shorten, or change the tone of supplied text.",
        "Convert existing content into a table, structured format, email, or other document.",
    ],
    "Advice_Planning": [
        "The user's main intent is personalized advice, recommendations, decisions, schedules, roadmaps, or practical planning.",
        "用户的主要意图是获得个性化建议、选择支持、日程、路线图或可执行的生活与工作规划。",
        "Boundary: commercial marketing strategy is Business_Marketing; a purely factual answer is Knowledge_Explanation.",
        "Recommend what the user should choose or do in a particular situation.",
        "Build a travel, career, study, health, project, or personal schedule and plan.",
        "Provide decision support, next steps, options, or a tailored practical roadmap.",
    ],
    "AI_Prompt_Engineering": [
        "The user's main intent is designing prompts, using an LLM, understanding chatbot behavior, or configuring a generative-AI workflow.",
        "用户的主要意图是设计或改进提示词、使用大语言模型、理解聊天机器人行为或规划生成式 AI 工作流。",
        "Boundary: merely mentioning ChatGPT, GPT, OpenAI, or explaining an AI concept does not by itself make this prompt engineering.",
        "Create, critique, or improve a prompt for an LLM or chatbot.",
        "Ask how to use model capabilities, constraints, roles, or conversation behavior.",
        "Plan a non-code generative-AI workflow, agent instruction, or model interaction.",
    ],
    "Other_Unclear": [
        "The user's main intent cannot be determined because the input is only a greeting, fragment, title, acknowledgement, or context without a task.",
        "用户输入只是问候、孤立标题、残缺片段、确认指令或无明确任务的上下文，无法判断主要意图。",
        "Boundary: any recognizable factual question or concrete deliverable should be assigned to its substantive category rather than Other_Unclear.",
        "A greeting or social opening with no request.",
        "An isolated phrase, title, or incomplete fragment without enough context.",
        "Pasted context or an acknowledgement request that does not yet specify a task.",
    ],
}


def strong_rule(text: str) -> tuple[str | None, str | None]:
    rules = [
        ("Translation_Language", r"\btranslate\b.{0,100}\b(?:into|to|from)\b|翻译成|翻譯成|将以下.{0,30}翻译为|將以下.{0,30}翻譯為"),
        ("Programming_Technical", r"\b(?:write|generate)\s+(?:a\s+)?(?:python|java|javascript|c\+\+|sql)\s+(?:code|script|program)\b|\bdebug (?:this|the following) code\b|\bfix (?:this|the following) sql query\b|\bimplement (?:this|the following|a) function\b"),
        ("Text_Transformation", r"\bsummari[sz]e the following (?:text|article|content)\b|\brewrite (?:this|the following|the) paragraph\b|\bpolish (?:this|the following|the) email\b|\bextract .{0,50} from the following (?:content|text)\b|总结以下(?:文本|文章|内容)|改写以下(?:段落|文字)|润色这封邮件"),
        ("Writing_Creation", r"\bwrite (?:me )?(?:a |an )?(?:poem|screenplay)\b|\bcreate (?:a |an )?fictional story\b|写一首诗|创作(?:一个|一篇)?虚构故事|写一个剧本"),
    ]
    for category, pattern in rules:
        if re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL):
            return category, pattern
    return None, None


def detected_language(text: str) -> str:
    counts = {
        "Chinese": len(re.findall(r"[\u4e00-\u9fff]", text)),
        "Korean": len(re.findall(r"[\uac00-\ud7af]", text)),
        "Japanese": len(re.findall(r"[\u3040-\u30ff]", text)),
        "Cyrillic": len(re.findall(r"[\u0400-\u04ff]", text)),
        "Arabic": len(re.findall(r"[\u0600-\u06ff]", text)),
    }
    language, count = max(counts.items(), key=lambda x: x[1])
    if count >= 2:
        return language
    return "English_or_Latin" if re.search(r"[A-Za-z]", text) else "Other"


def output_language(text: str) -> str:
    patterns = {
        "English": r"(?:answer|write|respond|output) in english|用英语回答|用英文回答",
        "Chinese": r"(?:answer|write|respond|output) in (?:traditional )?chinese|用中文回答",
        "Korean": r"(?:answer|write|respond|output) in korean|한국어로",
        "Portuguese": r"(?:answer|write|respond|output) in portuguese|em português",
        "Spanish": r"(?:answer|write|respond|output) in spanish|en español",
        "French": r"(?:answer|write|respond|output) in french|en français",
        "Japanese": r"(?:answer|write|respond|output) in japanese|日本語で",
    }
    found = [name for name, pattern in patterns.items() if re.search(pattern, text, re.I)]
    return ";".join(found) if found else "Not_Specified"


def auxiliary(text: str) -> dict[str, object]:
    return {
        "detected_language": detected_language(text),
        "output_language": output_language(text),
        "is_ai_related": bool(re.search(r"\b(?:chatgpt|gpt-?\d*|openai|llm|language model)\b|大语言模型|人工智能", text, re.I)),
        "is_role_play": bool(re.search(r"\brole-?play\b|扮演|角色扮演", text, re.I)),
        "is_personalized": bool(re.search(r"\b(?:my|me|i am|for me|personalized)\b|我的|为我|根據我的|根据我的", text, re.I)),
    }


def main() -> None:
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    input_path = root / "data/processed/prompt_label_review_holdout_100_for_human_review.csv"
    minilm_path = root / "data/processed/prompt_label_review_holdout_100_predicted.csv"
    output_dir = root / "data/processed/model_comparison/bge_m3"
    image_dir = root / "images/model_comparison/bge_m3"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    # Deliberately select only prediction inputs: never read human labels or comments.
    raw = pd.read_csv(input_path, usecols=["conversation_id", "first_prompt"])
    if len(raw) != 100 or not raw["conversation_id"].is_unique:
        raise ValueError("Holdout must contain exactly 100 unique conversation_id values")
    if raw["first_prompt"].isna().any() or raw["first_prompt"].astype(str).str.strip().eq("").any():
        raise ValueError("first_prompt must be non-empty")
    prompts = raw["first_prompt"].astype(str).tolist()
    prompt_set = {re.sub(r"\s+", " ", x.strip()).casefold() for x in prompts}
    prototypes = [p for values in CATEGORY_PROTOTYPES.values() for p in values]
    if prompt_set & {re.sub(r"\s+", " ", x.strip()).casefold() for x in prototypes}:
        raise ValueError("A category prototype exactly duplicates a Holdout prompt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=True)
    tokenizer = model.tokenizer
    configured_max = int(model.max_seq_length)
    tokenizer_max = int(getattr(tokenizer, "model_max_length", configured_max))
    max_length = min(configured_max, tokenizer_max) if tokenizer_max < 1_000_000 else configured_max
    token_ids = [tokenizer.encode(text, add_special_tokens=True, truncation=False) for text in prompts]
    token_counts = [len(ids) for ids in token_ids]
    truncated_counts = [max(0, count - max_length) for count in token_counts]
    effective_prompts = [
        tokenizer.decode(ids[:max_length], skip_special_tokens=True) if len(ids) > max_length else text
        for text, ids in zip(prompts, token_ids)
    ]

    prototype_categories = [category for category in PRIMARY_CATEGORIES for _ in CATEGORY_PROTOTYPES[category]]
    all_texts = prototypes + effective_prompts
    embeddings = model.encode(all_texts, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=True)
    prototype_embeddings = np.asarray(embeddings[:len(prototypes)], dtype=np.float32)
    prompt_embeddings = np.asarray(embeddings[len(prototypes):], dtype=np.float32)
    similarities = prompt_embeddings @ prototype_embeddings.T

    rows = []
    for i, text in enumerate(prompts):
        category_scores = {}
        best_prototypes = {}
        for category in PRIMARY_CATEGORIES:
            indices = [j for j, value in enumerate(prototype_categories) if value == category]
            values = similarities[i, indices]
            category_scores[category] = float(np.sort(values)[-2:].mean())
            best_prototypes[category] = prototypes[indices[int(np.argmax(values))]]
        ranked = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
        semantic_category = ranked[0][0]
        rule_category, _ = strong_rule(text)
        predicted = rule_category or semantic_category
        source = "strong_rule" if rule_category else "bge_m3_similarity"
        aux = auxiliary(text)
        rows.append({
            "conversation_id": raw.iloc[i]["conversation_id"], "first_prompt": text,
            "predicted_category": predicted, "top1_category": ranked[0][0], "top1_score": ranked[0][1],
            "top2_category": ranked[1][0], "top2_score": ranked[1][1],
            "similarity_margin": ranked[0][1] - ranked[1][1],
            "matched_prototype": best_prototypes[predicted], "classification_source": source,
            **aux, "token_count": token_counts[i], "was_truncated": token_counts[i] > max_length,
            "truncated_token_count": truncated_counts[i],
        })
    predictions = pd.DataFrame(rows)
    predictions.to_csv(output_dir / "holdout_predictions_bge_m3.csv", index=False, encoding="utf-8-sig")

    mini = pd.read_csv(minilm_path, usecols=["conversation_id", "v2_primary_category"])
    changes = predictions.merge(mini, on="conversation_id", validate="one_to_one")
    changes["prediction_changed"] = changes["predicted_category"].ne(changes["v2_primary_category"])
    changes.to_csv(output_dir / "minilm_vs_bge_prediction_changes.csv", index=False, encoding="utf-8-sig")
    distribution = pd.DataFrame({
        "category": PRIMARY_CATEGORIES,
        "MiniLM_V2": [int((changes["v2_primary_category"] == c).sum()) for c in PRIMARY_CATEGORIES],
        "BGE_M3": [int((changes["predicted_category"] == c).sum()) for c in PRIMARY_CATEGORIES],
    })
    distribution.to_csv(output_dir / "prediction_distribution_comparison.csv", index=False, encoding="utf-8-sig")

    elapsed = time.perf_counter() - started
    multilingual = changes["detected_language"].ne("English_or_Latin")
    long_text = changes["token_count"] >= float(np.percentile(changes["token_count"], 95))
    config = getattr(model, "_model_config", {}) or {}
    cache_ref = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-m3/refs/main"
    revision = cache_ref.read_text(encoding="utf-8").strip() if cache_ref.exists() else config.get("_commit_hash", "not_exposed_by_loader")
    metadata = {
        "model_name": MODEL_NAME, "loader": "sentence-transformers", "revision": revision,
        "sentence_transformers_version": __import__("sentence_transformers").__version__, "torch_version": torch.__version__,
        "python_version": platform.python_version(), "device": device, "batch_size": BATCH_SIZE,
        "embedding_dimension": int(model.get_sentence_embedding_dimension()), "maximum_input_length": max_length,
        "normalization": "L2 via normalize_embeddings=True", "truncation": "tokenizer token IDs truncated to model maximum; character truncation not used",
        "scoring_method": SCORING_METHOD, "runtime_seconds": elapsed, "max_token_count": max(token_counts),
        "p95_token_count": float(np.percentile(token_counts, 95)), "p99_token_count": float(np.percentile(token_counts, 99)),
        "truncated_sample_count": int(sum(x > 0 for x in truncated_counts)), "same_prediction_count": int((~changes["prediction_changed"]).sum()),
        "different_prediction_count": int(changes["prediction_changed"].sum()), "prediction_change_rate": float(changes["prediction_changed"].mean()),
        "minilm_translation_count": int((changes["v2_primary_category"] == "Translation_Language").sum()),
        "bge_translation_count": int((changes["predicted_category"] == "Translation_Language").sum()),
        "minilm_other_count": int((changes["v2_primary_category"] == "Other_Unclear").sum()),
        "bge_other_count": int((changes["predicted_category"] == "Other_Unclear").sum()),
        "multilingual_changed_count": int((changes["prediction_changed"] & multilingual).sum()),
        "long_text_changed_count": int((changes["prediction_changed"] & long_text).sum()),
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    import matplotlib.pyplot as plt
    ax = distribution.set_index("category")[["MiniLM_V2", "BGE_M3"]].plot.bar(figsize=(12, 6))
    ax.set_ylabel("Prediction count"); ax.set_title("Prediction category distribution: MiniLM V2 vs BGE-M3")
    plt.xticks(rotation=35, ha="right"); plt.tight_layout()
    plt.savefig(image_dir / "prediction_distribution_comparison.png", dpi=180); plt.close()
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
