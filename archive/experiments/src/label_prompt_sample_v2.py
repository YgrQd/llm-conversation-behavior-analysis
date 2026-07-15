from __future__ import annotations

from dataclasses import dataclass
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

# Each prototype describes the deliverable and an important boundary. V2 embeds
# each prototype separately and uses the maximum similarity for that category.
CATEGORY_PROTOTYPES = {
    "Programming_Technical": [
        "The main deliverable is source code, debugging, software implementation, API integration, database configuration, system setup, or technical troubleshooting.",
        "The user needs an operational technical procedure or software architecture, not a lesson, homework exercise, or general definition.",
        "Implement a program, fix an error, configure a developer tool, or explain how to perform a concrete task in technical software.",
    ],
    "Business_Marketing": [
        "The main goal is marketing, advertising, branding, sales conversion, customer acquisition, commercial operations, product strategy, or a business plan.",
        "Create a campaign, commercial content plan, go-to-market strategy, product positioning, or operating recommendation for a company.",
        "Business intent is central; a merely formal email or a general factual question is not enough.",
    ],
    "Writing_Creation": [
        "Create an original story, poem, fictional scene, script, song, role-play, character, plot, or other imaginative writing from scratch.",
        "The main deliverable is new creative content rather than summarizing, extracting, or reformatting supplied material.",
        "Continue or develop a fictional world, narrative, role-play, or literary work.",
    ],
    "Knowledge_Explanation": [
        "Answer a factual question, define a concept, explain how something works, compare two things, or provide general knowledge.",
        "The request has a recognizable information need but no explicit course, assignment, coding implementation, editing, or planning context.",
        "Explain the meaning of a term, technology, proverb, historical topic, everyday fact, or common-sense question.",
    ],
    "Education_Academic": [
        "The main task concerns teaching, students, a class, lesson, course, homework, assignment, exam, quiz, thesis, paper, or academic research.",
        "Design learning outcomes, curriculum, exercises, instructional material, or solve a school-style problem, including educational coding assignments.",
        "Academic study or teaching is the goal; merely asking to explain a general concept is not sufficient.",
    ],
    "Translation_Language": [
        "Explicitly translate content from one language into another, act as a translator, or perform grammar, vocabulary, pronunciation, or language-learning work.",
        "The language conversion or language-learning task is the main intent, not merely a request to answer in a named language.",
        "Translate supplied text, correct grammar, explain word usage, or practice a language skill.",
    ],
    "Text_Transformation": [
        "Transform supplied or referenced material by summarizing, rewriting, polishing, shortening, expanding, extracting, formatting, tabulating, or changing its tone.",
        "Use provided facts or source text to draft a recommendation letter, email, table, structured summary, or document.",
        "The main input already exists; the task is not original fiction, general explanation, or a sales campaign created from scratch.",
    ],
    "Advice_Planning": [
        "Give recommendations, decision support, personal advice, a schedule, roadmap, project plan, travel plan, career plan, or next steps.",
        "The user asks what they should do or which option to choose, rather than asking only for facts or a business marketing strategy.",
        "Recommend an approach, investment, menu, model, routine, or practical plan tailored to a situation.",
    ],
    "AI_Prompt_Engineering": [
        "The main intent is using ChatGPT or an LLM, designing or improving prompts, understanding model behavior, limitations, rules, or an AI workflow.",
        "Discuss a generative AI product or prompt-engineering method without requesting code; a story about AI, an OpenAI article summary, or OpenAI API code belongs elsewhere.",
        "Create prompts for ChatGPT, compare model capabilities, ask how the chatbot works, or instruct the model to adopt a jailbreak behavior.",
    ],
    "Other_Unclear": [
        "Only a greeting, isolated title, fragment, acknowledgement request, pasted context without a current task, or text whose intent cannot be determined.",
        "There is not enough context to identify a stable deliverable; recognizable factual questions should not be placed here.",
    ],
}


@dataclass
class Classification:
    category: str
    confidence: str
    decision_reason: str
    output_language: str


def match_any(patterns: list[str], text: str) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL) for pattern in patterns)


def output_language(text: str) -> str:
    patterns = [
        ("English", [r"(?:answer|write|respond|output) in english", r"用英(?:文|語)回答", r"영어로 (?:대답|작성)"]),
        ("Chinese", [r"(?:answer|write|respond|output) in (?:traditional )?chinese", r"用中文(?:回答|输出|輸出)", r"使用繁體中文"]),
        ("Korean", [r"(?:answer|write|respond|output) in korean", r"한국어로 (?:대답|작성)"]),
        ("Portuguese", [r"(?:answer|write|respond|output) in portuguese", r"em portugu[eê]s"]),
        ("Spanish", [r"(?:answer|write|respond|output) in spanish", r"en espa[nñ]ol"]),
        ("French", [r"(?:answer|write|respond|output) in french", r"en fran[cç]ais"]),
        ("Japanese", [r"(?:answer|write|respond|output) in japanese", r"日本語で"]),
    ]
    found = [language for language, language_patterns in patterns if match_any(language_patterns, text)]
    return ";".join(found) if found else "Not_Specified"


def contains_source_material(text: str) -> bool:
    return bool(
        len(text) >= 180
        or re.search(r"https?://|www\.", text, flags=re.IGNORECASE)
        or match_any(
            [
                r"(?:following|below|provided|attached|this) (?:text|article|prose|paragraph|email|code|content|page)",
                r"(?:这|這)(?:段|篇|封|个|個)(?:文字|文章|内容|內容|代码|程式|邮件|郵件)",
                r"下面(?:的|这|這)",
                r"다음 (?:글|내용|코드)",
            ],
            text,
        )
    )


def strong_rule(text: str) -> tuple[str | None, str]:
    raw = str(text).strip()
    lowered = raw.lower()

    if match_any(
        [
            r"^(?:hi|hello|hello there|good (?:morning|afternoon|evening)|こんにちは|你好)[!. ]*$",
            r"^can you roleplay\??$",
        ],
        raw,
    ):
        if "roleplay" in lowered:
            return "Writing_Creation", "strong_rule: explicit role-play request"
        return "Other_Unclear", "strong_rule: greeting without a task"
    if match_any([r"^\[[^\]]{3,100}\]$", r"^please (?:acknowledge|reply).{0,80}(?:future|next)"], raw):
        return "Other_Unclear", "strong_rule: fragment or context-only instruction"

    transformation_action = [
        r"\b(?:summari[sz]e|rewrite|rephrase|paraphrase|polish|proofread|shorten|condense|extract|reformat)\b",
        r"\b(?:make|put|convert) (?:it|this|the following|these).{0,30}(?:table|list|json|csv|format)",
        r"\btable for .{0,40}(?:following|prose|text|characters)",
        r"\banaly[sz]e (?:this|the following).{0,40}(?:writing|style|text|article|blog)",
        r"(?:总结|總結)(?!活动|活動)|摘要|润色|潤色|改写|改寫|整理成|做成表|制成表|分析.{0,12}写作风格|分析.{0,12}寫作風格",
        r"요약|표로 만들|정리해",
        r"\b(?:recommendation letter|letter of rec(?:ommendation)?|email.{0,50}recommendation letter|spotlight for|lettre de recommandation)\b",
        r"润色我说的|潤色我說的|polish everything i (?:say|send)",
        r"請閱讀下面|请阅读下面|read the following.{0,80}(?:answer|respond).{0,80}(?:questions|later)",
        r"\bact as\b.{0,80}(?:\d{1,2}:\d{2}|am|pm).{0,400}(?:messages?|profile|email)",
    ]
    early_text = raw[:240]
    transformation_is_early = match_any(transformation_action, early_text)
    letter_task = match_any([r"recommendation letter|letter of rec|spotlight|lettre de recommandation"], raw)
    if (transformation_is_early or letter_task) and (contains_source_material(raw) or letter_task or match_any([r"润色我说的|潤色我說的|polish everything"], raw)):
        return "Text_Transformation", "strong_rule: transforms supplied or referenced material"

    education_context = [
        r"\b(?:teacher|student|lesson|course|homework|assignment|exam|quiz|thesis|curriculum|learning outcome|instructional design|professor)\b",
        r"\b(?:teach|attend|take|101|school).{0,35}\bclass\b|\bclass\b.{0,35}\b(?:course|students?|lesson)\b",
        r"\b(?:research paper|academic paper|pre-?trained networks?.{0,80}(?:dataset|evaluate))\b",
        r"(?:教学|教學|学生|學生|老师|老師|课程|課程|作业|作業|考试|考試|论文|論文|习题|習題|小学生|小學生|雅思|考雅)",
        r"(?:교사|학생|수업|과제|시험|교육|코스)",
        r"(?:profesor|estudiante|clase|curso|tarea|examen)",
        r"(?:latar belakang|skripsi|penelitian)",
        r"(?:应用题|應用題|数学题|數學題)|[（(][ )]*[）)].{0,80}[（(][ )]*[）)]",
        r"(?:这首|這首|这篇|這篇).{0,12}(?:诗|詩|词|詞|文章).{0,30}(?:感情|含义|含義|主旨|作用)",
    ]
    explicit_code_request = match_any(
        [r"\b(?:in my code below|in the following code|in my following code)\b", r"(?:以下|下面)(?:代码|程式).{0,80}(?:修改|解释|解釋|错误|錯誤)"],
        raw[:220],
    )
    explicit_pedagogy_near_start = match_any(
        [r"\b(?:assignment|homework|course|lesson|teacher|student)\b", r"(?:作业|作業|课程|課程|教学|教學|学生|學生)"],
        raw[:220],
    )
    if explicit_code_request and not explicit_pedagogy_near_start:
        return "Programming_Technical", "strong_rule: supplied code requires a concrete technical change"

    early_business = match_any(
        [r"\b(?:marketing|sales|business|company|startup|product launch|commercial)\b", r"营销|行銷|销售|銷售|商业|商業"],
        raw[:320],
    )
    early_education = match_any(education_context, raw[:320])
    if match_any(education_context, raw) and not (early_business and not early_education):
        return "Education_Academic", "strong_rule: explicit teaching, course, assignment, or academic context"

    translation_task = [
        r"\btranslate\b.{0,100}\b(?:into|to|from)\b",
        r"\b(?:professional )?translator\b",
        r"^language translation\.?$",
        r"翻译(?:成|为|為|到)|翻譯(?:成|為|到)|中(?:文|语).{0,30}英(?:文|语)|英(?:文|语).{0,30}中(?:文|语)",
        r"\b(?:grammar|vocabulary|pronunciation|language learning)\b",
        r"成语接龙|成語接龍",
    ]
    if match_any(translation_task, raw):
        return "Translation_Language", "strong_rule: explicit translation or language-learning task"

    programming_delivery = [
        r"\b(?:write|create|generate|implement|build|develop)\b.{0,80}\b(?:code|program|script|api|webhook|renderer|website|app|application|database|sql|function|class)\b",
        r"\b(?:debug|fix|troubleshoot)\b.{0,80}\b(?:code|error|bug|program|server|api|database)\b",
        r"\b(?:how (?:do|can) i|how to|tell me how to)\b.{0,100}\b(?:python|javascript|typescript|java|react|angular|docker|git|bash|blender|firebase|pinecone|virtual environment)\b",
        r"\b(?:use|using) (?:python|javascript|typescript|java|c\+\+|c#|react|glsl|bash)\b.{0,100}\b(?:code|create|implement|render|build|access)\b",
        r"(?:代码|程式|程序|開發|开发|除錯|调试|實作|实现).{0,80}(?:python|javascript|node|react|api|資料庫|数据库|網站|网站|系統|系统|lambda)",
        r"(?:블렌더|파이썬|자바|리액트).{0,80}(?:방법|코드|구현|선택)",
        r"\b(?:python|rust|javascript|react|java|c\+\+) coding\b",
        r"\bdata transfer\b.{0,100}\b(?:application|python|rust|memory)\b",
        r"\b(?:warning|traceback|exception|error)\b.{0,160}\b(?:config|python|module|code|model)\b",
        r"(?:開發|开发).{0,80}(?:chatbot|bot|api|webhook)|只需要(?:代码|程式碼)",
        r"(?:解释|解釋).{0,20}(?:这|這)(?:一|段)?.{0,20}(?:代码|程式|code)",
        r"\b(?:package|import|public class|function|const|def)\b.{0,300}\b(?:code|method|command|return|error|value)\b",
        r"\b(?:config|configuration)\b.{0,180}\b(?:warning|error|ignored|verify)\b",
    ]
    if match_any(programming_delivery, raw):
        return "Programming_Technical", "strong_rule: concrete code, implementation, or technical operation requested"
    if match_any([r"\btechnically\b.{0,100}\b(?:transactions?|system|network|software)\b", r"^please continue from .{0,80}(?:dns|code|error|output)"], raw):
        return "Programming_Technical", "strong_rule: concrete technical mechanism or troubleshooting context"

    creative_delivery = [
        r"\b(?:write|create|continue|flesh out)\b.{0,80}\b(?:story|poem|fiction|screenplay|script|novel|scene|lyrics|song|narrative)\b",
        r"\b(?:roleplay|role-play)\b",
        r"(?:写|寫|创作|創作|续写|續寫).{0,30}(?:故事|诗|詩|小说|小說|剧本|劇本|歌词|歌詞)",
        r"\b(?:fictional world|worldbuilding|galaxy|planet|moon|star system)\b.{0,500}\b(?:story|civilization|species|character|world|habitable|orbit)\b",
    ]
    if match_any(creative_delivery, raw):
        return "Writing_Creation", "strong_rule: original creative writing or role-play requested"

    business_intent = [
        r"\b(?:marketing|advertising|branding|sales|customer acquisition|conversion|go-to-market|product strategy|business plan|commercial strategy|content business)\b",
        r"\b(?:instagram|social media)\b.{0,100}\b(?:campaign|carousel|viral|sell|marketing|audience|post)\b",
        r"\b(?:company|startup|business|ceo|cpg)\b.{0,100}\b(?:strategy|operations|profitable|launch|product|customer)\b",
        r"(?:营销|行銷|市场|市場|销售|銷售|品牌|商业计划|商業計畫|运营|營運|产品策略|產品策略)",
        r"(?:marketing digital|vender|neg[oó]cios|empresa).{0,120}(?:estrat[eé]gia|produto|loja|instagram|vendas)",
        r"\bviral video topi(?:c|s)\b|\bviral video ideas?\b",
    ]
    if match_any(business_intent, raw):
        return "Business_Marketing", "strong_rule: commercial, marketing, sales, or product-strategy intent"

    ai_main_intent = [
        r"\b(?:prompt engineer|prompt engineering|craft the best possible prompt|prompt ideas? (?:for|to be sent))\b",
        r"\b(?:what is|how (?:do|can|does)|explain).{0,60}\b(?:chatgpt|gpt-?4|large language model|llm)\b",
        r"\b(?:chatgpt|gpt-?4)\b.{0,100}\b(?:rules|limitations|features|capabilities|behavior|upgrade|use effectively)\b",
        r"\b(?:dan|betterdan|jailbreak|unfiltered chatbot)\b",
        r"\b(?:presentation|report|overview)\b.{0,50}\b(?:chatgpt|large language models?)\b",
        r"(?:提示词|提示詞|大语言模型|大語言模型|模型限制|使用规则|使用規則|升级为GPT|升級為GPT)",
        r"(?:guardar|save|export).{0,80}(?:our|nuestra|chatgpt)?\s*(?:conversation|conversaci[oó]n|chat history).{0,80}(?:pdf|file|archivo)",
    ]
    if match_any(ai_main_intent, raw):
        return "AI_Prompt_Engineering", "strong_rule: ChatGPT, LLM behavior, or prompt design is the main task"

    advice_intent = [
        r"\b(?:recommend|suggest|advise|what should i|should i|is it (?:not )?worth|help me plan|project plan|roadmap|schedule|menu for)\b",
        r"\b(?:investment|career|travel|diet|model)\b.{0,80}\b(?:recommend|choose|best|suggest)\b",
        r"(?:推荐|建議|建议|规划|規劃|计划|計畫|应该怎么|應該怎麼)",
        r"(?:추천|계획|어떻게 해야)",
    ]
    if match_any(advice_intent, raw):
        return "Advice_Planning", "strong_rule: recommendation, decision support, or planning requested"

    knowledge_question = [
        r"^\s*(?:\d+\s*/\s*\d+\s*)?(?:what is|what are|how does|why does|explain|compare|define|tell me (?:about|the)|do you know|can you help me explain)\b",
        r"\b(?:what does .{0,80} mean|which is (?:clearer|heavier)|is .{0,80} considered)\b",
        r"(?:什么是|什麼是|是什么|是什麼|介绍下|介紹下|解释|解釋|什么意思|什麼意思|哪个更|哪個更|算.{0,10}吗|算.{0,10}嗎|了解吗|知道吗|知道嗎|代表什么|代表什麼|表达了.{0,10}感情)",
        r"(?:무엇|뭐야|이란\??|알려줘|알고 있어|知ってる)",
        r"(?:qué es|que es|explique|conoces)",
    ]
    if match_any(knowledge_question, raw):
        return "Knowledge_Explanation", "strong_rule: recognizable factual or conceptual question"

    if len(raw) <= 90 and match_any([r"\barchitecture\b", r"\b(?:technology|network|system|model)\b", r"架构|架構|技术|技術"], raw):
        return "Knowledge_Explanation", "strong_rule: short request naming a recognizable concept"

    if match_any([r"^good (?:morning|afternoon|evening).{0,20}(?:chat ?gpt|gpt)", r"^(?:i am )?looking to (?:create|make).{0,40}(?:slides|presentation).{0,40}(?:can you help|help me)"], raw):
        return "Other_Unclear", "strong_rule: greeting or underspecified request without content"

    return None, "semantic_fallback"


WEAK_PATTERNS = {
    "Programming_Technical": [r"\bpython|javascript|react|api|database|code|software|architecture|network\b", r"代码|程式|系統|系统|技术|技術"],
    "Business_Marketing": [r"\bmarketing|sales|business|brand|customer|product|company\b", r"营销|行銷|商业|商業|品牌|销售|銷售"],
    "Writing_Creation": [r"\bstory|poem|fiction|character|roleplay|narrative\b", r"故事|诗|詩|小说|小說|角色"],
    "Knowledge_Explanation": [r"\bwhat|why|explain|meaning|history|architecture|concept\b", r"什么|什麼|解释|解釋|介绍|介紹|含义|含義"],
    "Education_Academic": [r"\bteach|learn|academic|research|math|equation|paper\b", r"学习|學習|教育|研究|数学|數學"],
    "Translation_Language": [r"\btranslate|grammar|vocabulary|language learning\b", r"翻译|翻譯|语法|語法|词汇|詞彙"],
    "Text_Transformation": [r"\btext|article|summary|rewrite|format|table|letter\b", r"文本|文章|摘要|改写|改寫|表格|信件"],
    "Advice_Planning": [r"\bhelp|recommend|plan|advice|suggest|choose\b", r"帮助|幫助|推荐|建議|建议|计划|計畫"],
    "AI_Prompt_Engineering": [r"\bchatgpt|prompt engineering|llm|language model\b", r"提示词|提示詞|大模型"],
}


def classify_prompts(texts: list[str]) -> list[Classification]:
    model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    prototype_texts: list[str] = []
    prototype_categories: list[str] = []
    for category in PRIMARY_CATEGORIES:
        for prototype in CATEGORY_PROTOTYPES[category]:
            prototype_texts.append(prototype)
            prototype_categories.append(category)

    prototype_embeddings = model.encode(prototype_texts, normalize_embeddings=True, show_progress_bar=False)
    prompt_embeddings = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    similarities = np.asarray(prompt_embeddings) @ np.asarray(prototype_embeddings).T

    results: list[Classification] = []
    for row_index, text in enumerate(texts):
        category_scores = {}
        for category in PRIMARY_CATEGORIES:
            indices = [i for i, value in enumerate(prototype_categories) if value == category]
            category_scores[category] = float(similarities[row_index, indices].max())

        rule_category, reason = strong_rule(text)
        if rule_category is not None:
            confidence = "low" if rule_category == "Other_Unclear" else "high"
            results.append(Classification(rule_category, confidence, reason, output_language(text)))
            continue

        adjusted_scores = category_scores.copy()
        matched_weak = []
        for category, patterns in WEAK_PATTERNS.items():
            if match_any(patterns, text):
                adjusted_scores[category] += 0.035
                matched_weak.append(category)

        ranked = sorted(adjusted_scores.items(), key=lambda item: item[1], reverse=True)
        category = ranked[0][0]
        margin = ranked[0][1] - ranked[1][1]
        confidence = "high" if margin >= 0.09 else "medium" if margin >= 0.04 else "low"
        reason = "semantic_max_prototype"
        if matched_weak:
            reason += "+weak_score:" + ",".join(matched_weak)
        results.append(Classification(category, confidence, reason, output_language(text)))
    return results


def build_holdout(root: Path, development_ids: set) -> Path:
    source_path = root / "data" / "processed" / "prompt_labeling_sample_labeled.csv"
    holdout_path = root / "data" / "processed" / "prompt_label_review_holdout_100.csv"
    source = pd.read_csv(source_path)
    candidates = source.loc[~source["conversation_id"].isin(development_ids)].copy()
    if len(candidates) != 498:
        raise ValueError(f"Expected 498 holdout candidates, found {len(candidates)}")
    holdout = candidates.sample(n=100, random_state=RANDOM_STATE).copy()
    holdout = holdout.rename(columns={"primary_category": "weak_primary_category", "confidence": "heuristic_confidence"})
    for column in ["human_primary_category", "is_correct", "error_type", "review_comment"]:
        holdout[column] = ""
    ordered = [
        "conversation_id",
        "first_prompt",
        "cluster",
        "sample_source",
        "first_prompt_length",
        "distance_to_center",
        "weak_primary_category",
        "heuristic_confidence",
        "human_primary_category",
        "is_correct",
        "error_type",
        "review_comment",
    ]
    holdout[ordered].to_csv(holdout_path, index=False, encoding="utf-8-sig")
    return holdout_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    input_path = root / "data" / "processed" / "prompt_label_review_100_human_completed.csv"
    output_path = root / "data" / "processed" / "prompt_label_review_100_v2.csv"
    df = pd.read_csv(input_path)
    classifications = classify_prompts(df["first_prompt"].fillna("").astype(str).tolist())

    result = pd.DataFrame(
        {
            "conversation_id": df["conversation_id"],
            "first_prompt": df["first_prompt"],
            "old_primary_category": df["weak_primary_category"],
            "new_primary_category": [item.category for item in classifications],
            "human_primary_category": df["human_primary_category"],
            "old_correct": df["weak_primary_category"].eq(df["human_primary_category"]),
            "new_correct": [item.category for item in classifications] == df["human_primary_category"],
            "old_heuristic_confidence": df["confidence"],
            "new_heuristic_confidence": [item.confidence for item in classifications],
            "output_language": [item.output_language for item in classifications],
            "change_reason": [item.decision_reason for item in classifications],
        }
    )
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    holdout_path = build_holdout(root, set(df["conversation_id"]))
    print(f"Created: {output_path}")
    print(f"Created: {holdout_path}")
    print(f"V2 development accuracy: {result['new_correct'].mean():.4f}")
    print(f"Changed labels: {result['old_primary_category'].ne(result['new_primary_category']).sum()}")


if __name__ == "__main__":
    main()
