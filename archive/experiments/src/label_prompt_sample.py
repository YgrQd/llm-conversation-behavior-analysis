from pathlib import Path
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


RANDOM_STATE = 42
MODEL_NAME = "all-MiniLM-L6-v2"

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

CATEGORY_PROTOTYPES = {
    "Programming_Technical": [
        "Write code, debug software, explain programming errors, implement an API, fix Python or JavaScript code.",
        "Technical request about software development, database, server, architecture, algorithm, or command line.",
        "Explain this code snippet or help build a technical system.",
    ],
    "Business_Marketing": [
        "Create marketing copy, sales emails, business strategy, product positioning, customer research, or operations plan.",
        "Business, startup, brand, sales, advertising, market analysis, product launch, or company communication.",
        "Generate commercial content for customers, landing pages, campaigns, or business documents.",
    ],
    "Writing_Creation": [
        "Write a poem, story, script, scene, song, fictional dialogue, creative essay, or original narrative from scratch.",
        "Creative writing request for characters, plots, storytelling, humor, or fictional content.",
        "Generate original prose or artistic text rather than editing existing text.",
    ],
    "Knowledge_Explanation": [
        "Answer a general question, explain a concept, define a term, compare ideas, or provide factual knowledge.",
        "Conceptual explanation or general knowledge Q&A not tied to school assignment or coding.",
        "Explain what something means and give an understandable answer.",
    ],
    "Education_Academic": [
        "Help with homework, course material, teaching plan, exam preparation, academic paper, lesson, or assignment.",
        "Educational request for students, teachers, classes, curriculum, research topic, or university work.",
        "Create learning materials, quiz questions, thesis outline, or academic explanation.",
    ],
    "Translation_Language": [
        "Translate text between languages, explain grammar, correct language usage, or help with vocabulary.",
        "Language learning, translation, bilingual wording, grammar correction, or wording in another language.",
        "Convert text from one language to another.",
    ],
    "Text_Transformation": [
        "Summarize, rewrite, polish, paraphrase, format, extract, classify, or convert existing text.",
        "Edit supplied content, improve wording, make concise, change tone, generate title from text.",
        "Transform an existing paragraph, email, article, transcript, or document.",
    ],
    "Advice_Planning": [
        "Give personal advice, planning, recommendations, step-by-step guidance, decision support, or life help.",
        "Plan a trip, routine, study schedule, career path, health habit, or personal project.",
        "Advise what someone should do in a situation.",
    ],
    "AI_Prompt_Engineering": [
        "Question about ChatGPT, GPT, OpenAI, prompt engineering, how to use AI tools, or designing prompts.",
        "Create prompts for an AI model or discuss limitations, behavior, jailbreaks, roles, or LLM usage.",
        "Learn how to use ChatGPT effectively.",
    ],
    "Other_Unclear": [
        "Ambiguous, too short, incomplete, unclear, spam, random text, or impossible to infer the user's task.",
        "The prompt has no stable task intent or lacks enough context for classification.",
    ],
}

REASON_BY_CATEGORY = {
    "Programming_Technical": "Main task is technical or coding.",
    "Business_Marketing": "Main task supports business or marketing.",
    "Writing_Creation": "Requests original creative writing.",
    "Knowledge_Explanation": "Asks for concept explanation or facts.",
    "Education_Academic": "Task is academic or teaching related.",
    "Translation_Language": "Main task is translation or language help.",
    "Text_Transformation": "Transforms or edits existing text.",
    "Advice_Planning": "Requests advice, planning, or recommendations.",
    "AI_Prompt_Engineering": "Focuses on ChatGPT or prompting.",
    "Other_Unclear": "Intent is too unclear to classify.",
}


def detect_language(text: str) -> str:
    text = str(text)
    if re.search(r"[\u4e00-\u9fff]", text):
        return "Chinese"
    if re.search(r"[\u3040-\u30ff]", text):
        return "Japanese"
    if re.search(r"[\uac00-\ud7af]", text):
        return "Korean"
    if re.search(r"[\u0400-\u04ff]", text):
        return "Cyrillic"
    lowered = text.lower()
    spanish_markers = ["¿", "¡", " que ", " para ", " necesito ", " puedes ", " cómo ", " gracias"]
    french_markers = ["é", "è", "ê", " à ", " le ", " la ", " les ", " des ", " une ", " pouvez"]
    portuguese_markers = ["ção", "ões", " você ", " não ", " para ", " como ", " preciso"]
    if any(marker in lowered for marker in spanish_markers):
        return "Spanish"
    if any(marker in lowered for marker in french_markers):
        return "French"
    if any(marker in lowered for marker in portuguese_markers):
        return "Portuguese"
    letters = re.findall(r"[A-Za-z]", text)
    visible = re.findall(r"\S", text)
    if visible and len(letters) / len(visible) < 0.35:
        return "Other"
    return "English"


def has_any(patterns: list[str], text: str) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL) for pattern in patterns)


def rule_override(text: str, semantic_category: str) -> str | None:
    lowered = text.lower()
    stripped = lowered.strip()

    if len(stripped) < 8 or stripped in {"hi", "hello", "test", "yes", "no", "ok"}:
        return "Other_Unclear"

    ai_patterns = [
        r"\bchatgpt\b", r"\bgpt-?\d*\b", r"\bopenai\b", r"\bprompt engineering\b",
        r"\bprompt engineer\b", r"\bai prompt\b", r"\blanguage model\b", r"\bllm\b",
        r"\bjailbreak\b",
    ]
    if has_any(ai_patterns, lowered):
        return "AI_Prompt_Engineering"

    programming_patterns = [
        r"\bpython\b", r"\bjavascript\b", r"\btypescript\b", r"\bjava\b", r"\bc\+\+\b",
        r"\bsql\b", r"\bhtml\b", r"\bcss\b", r"\breact\b", r"\bnode\.?js\b", r"\bapi\b",
        r"\bdebug\b", r"\berror\b", r"\bfunction\b", r"\bclass\b", r"\bcode\b",
        r"\bscript\b", r"\bregex\b", r"\bgit\b", r"\bdocker\b", r"\bserver\b",
        r"\bdatabase\b", r"\bjson\b", r"\bxml\b", r"\bimport\b", r"\bconst\b",
        r"\bdef\b", r"\bvar\b", r"\balgorithm\b", r"\barchitecture\b",
    ]
    if has_any(programming_patterns, lowered):
        return "Programming_Technical"

    translation_patterns = [
        r"\btranslate\b", r"\btranslation\b", r"\btranslator\b", r"\bgrammar\b",
        r"\bvocabulary\b", r"\bpronunciation\b", r"\bto english\b", r"\bin english\b",
        r"\bin chinese\b", r"\bin korean\b", r"\bin spanish\b", r"\bin french\b",
        r"翻译", r"翻譯", r"英文", r"中文", r"韓文", r"한국어", r"영어",
    ]
    if has_any(translation_patterns, lowered):
        return "Translation_Language"

    transform_patterns = [
        r"\bsummariz", r"\bsummary\b", r"\brewrite\b", r"\brephrase\b", r"\bparaphrase\b",
        r"\bpolish\b", r"\bproofread\b", r"\bedit\b", r"\bshorten\b", r"\bcondense\b",
        r"\bextract\b", r"\bformat\b", r"\bconvert\b", r"\bmake this\b",
        r"\bimprove this\b", r"\bfix this text\b", r"总结", r"摘要", r"润色", r"改写",
    ]
    if has_any(transform_patterns, lowered) and len(lowered) > 80:
        return "Text_Transformation"

    business_patterns = [
        r"\bmarketing\b", r"\bsales\b", r"\bbusiness\b", r"\bstartup\b", r"\bbrand\b",
        r"\bcustomer\b", r"\bproduct launch\b", r"\bmarket\b", r"\bcampaign\b",
        r"\bseo\b", r"\bcopywriting\b", r"\blanding page\b", r"\bemail sequence\b",
        r"\boperations\b", r"\brevenue\b", r"\bpricing\b",
    ]
    if has_any(business_patterns, lowered):
        return "Business_Marketing"

    education_patterns = [
        r"\bstudent\b", r"\bteacher\b", r"\bclass\b", r"\bcourse\b", r"\blesson\b",
        r"\bhomework\b", r"\bassignment\b", r"\bexam\b", r"\bquiz\b", r"\bthesis\b",
        r"\bresearch paper\b", r"\buniversity\b", r"\bacademic\b", r"\bcurriculum\b",
        r"\bgrade\b", r"\bprofessor\b", r"作业", r"课程", r"考试", r"论文", r"学生",
    ]
    if has_any(education_patterns, lowered):
        return "Education_Academic"

    creative_patterns = [
        r"\bpoem\b", r"\bstory\b", r"\bscript\b", r"\bnovel\b", r"\bfiction\b",
        r"\bcharacter\b", r"\bplot\b", r"\bsong\b", r"\blyrics\b", r"\bjoke\b",
        r"\bcreative\b", r"\bscene\b", r"故事", r"诗", r"劇本", r"小说",
    ]
    if has_any(creative_patterns, lowered):
        return "Writing_Creation"

    advice_patterns = [
        r"\badvice\b", r"\bplan\b", r"\brecommend\b", r"\bsuggest\b", r"\bshould i\b",
        r"\bhow can i\b", r"\bwhat should\b", r"\bstrategy\b", r"\bschedule\b",
        r"\broadmap\b", r"\btravel\b", r"\bcareer\b", r"\bfitness\b", r"\bdiet\b",
    ]
    if has_any(advice_patterns, lowered):
        return "Advice_Planning"

    return None


def is_role_play(text: str) -> bool:
    return has_any(
        [r"\bact as\b", r"\byou are\b", r"\bpretend\b", r"\brole ?play\b", r"\bas an? .{0,40},?\s+(you|please|help)"],
        text,
    )


def is_personalized(text: str) -> bool:
    return has_any(
        [
            r"\bmy\b", r"\bour\b", r"\bwe\b", r"\bi am\b", r"\bi'm\b", r"\bme\b",
            r"\bmy company\b", r"\bmy website\b", r"\bmy project\b", r"\bmy name\b",
            r"\bfor me\b", r"\bfor our\b",
        ],
        text,
    )


def is_ai_related(text: str) -> bool:
    return has_any(
        [r"\bchatgpt\b", r"\bgpt\b", r"\bopenai\b", r"\bprompt\b", r"\bllm\b", r"\bai\b", r"\blanguage model\b"],
        text,
    )


def confidence_from_scores(category: str, semantic_scores: dict[str, float], override_used: bool, text: str) -> str:
    sorted_scores = sorted(semantic_scores.values(), reverse=True)
    margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else 0
    length = len(str(text).strip())
    if category == "Other_Unclear" or length < 15:
        return "low"
    if override_used and length >= 25:
        return "high"
    if margin >= 0.075:
        return "high"
    if margin >= 0.035:
        return "medium"
    return "medium"


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    input_path = project_root / "data" / "processed" / "prompt_labeling_sample.csv"
    output_path = project_root / "data" / "processed" / "prompt_labeling_sample_labeled.csv"
    review_path = project_root / "data" / "processed" / "prompt_label_review_100.csv"

    df = pd.read_csv(input_path)
    df["distance_to_center"] = df["distance_to_center"].fillna(-1)
    df["first_prompt"] = df["first_prompt"].fillna("").astype(str)

    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    category_texts = {
        category: " ".join(prototypes)
        for category, prototypes in CATEGORY_PROTOTYPES.items()
    }
    category_embeddings = model.encode(
        [category_texts[c] for c in PRIMARY_CATEGORIES],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    prompt_embeddings = model.encode(
        df["first_prompt"].tolist(),
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    similarities = np.asarray(prompt_embeddings) @ np.asarray(category_embeddings).T

    primary_categories = []
    confidence_values = []
    reasons = []
    languages = []
    ai_flags = []
    role_flags = []
    personalized_flags = []

    for row_idx, text in enumerate(df["first_prompt"].tolist()):
        semantic_scores = {
            category: float(similarities[row_idx, idx])
            for idx, category in enumerate(PRIMARY_CATEGORIES)
        }
        semantic_category = max(semantic_scores, key=semantic_scores.get)
        override_category = rule_override(text, semantic_category)
        final_category = override_category or semantic_category
        override_used = override_category is not None

        primary_categories.append(final_category)
        confidence_values.append(confidence_from_scores(final_category, semantic_scores, override_used, text))
        reasons.append(REASON_BY_CATEGORY[final_category])
        languages.append(detect_language(text))
        ai_flags.append(is_ai_related(text))
        role_flags.append(is_role_play(text))
        personalized_flags.append(is_personalized(text))

    df["primary_category"] = primary_categories
    df["language"] = languages
    df["is_ai_related"] = ai_flags
    df["is_role_play"] = role_flags
    df["is_personalized"] = personalized_flags
    df["confidence"] = confidence_values
    df["reason"] = reasons

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    review_df = df.sample(n=100, random_state=RANDOM_STATE)
    review_df.to_csv(review_path, index=False, encoding="utf-8-sig")

    print("Created:", output_path)
    print("Created:", review_path)
    print("\nCategory distribution:")
    category_counts = df["primary_category"].value_counts().reindex(PRIMARY_CATEGORIES, fill_value=0)
    category_stats = pd.DataFrame({"count": category_counts, "ratio": category_counts / len(df)})
    print(category_stats.to_string())
    print("\nConfidence distribution:")
    print(df["confidence"].value_counts().to_string())
    print("\nLanguage distribution:")
    print(df["language"].value_counts().to_string())
    print("\nCluster x primary_category:")
    print(pd.crosstab(df["cluster"], df["primary_category"]).reindex(columns=PRIMARY_CATEGORIES, fill_value=0).to_string())
    print("\nLow confidence samples:")
    low_cols = ["conversation_id", "cluster", "primary_category", "language", "first_prompt"]
    print(df.loc[df["confidence"].eq("low"), low_cols].to_string(index=False, max_colwidth=120))


if __name__ == "__main__":
    main()
