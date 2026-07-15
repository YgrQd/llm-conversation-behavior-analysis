from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap
from sentence_transformers import SentenceTransformer

from bge_m3_classifier import (
    BATCH_SIZE, CATEGORY_PROTOTYPES, MODEL_NAME, PRIMARY_CATEGORIES,
    auxiliary, strong_rule,
)


CHECKPOINT_ROWS = 100
FROZEN_CLASSIFIER_SHA256 = "3400C1A2B6F5092596563DE824331FCFA65E435F67607B4F438D6516AE17120D"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def build_initial_prompts(processed: Path) -> pd.DataFrame:
    messages = pd.read_csv(processed / "messages.csv")
    features = pd.read_csv(processed / "conversation_features.csv")
    users = messages.loc[messages["role_group"].eq("user")].sort_values(["conversation_id", "message_order"])
    first = users.groupby("conversation_id", as_index=False).first()[["conversation_id", "message"]]
    first = first.rename(columns={"message": "first_prompt"})
    data = features.merge(first, on="conversation_id", how="inner", validate="one_to_one")
    data = data.loc[data["conversation_rounds"].ge(1)].copy()
    data["first_prompt"] = data["first_prompt"].fillna("").astype(str)
    data = data.loc[data["first_prompt"].str.strip().ne("")].copy().reset_index(drop=True)
    data["first_prompt_length"] = data["first_prompt"].str.len()
    if len(data) != 8691 or not data["conversation_id"].is_unique:
        raise ValueError(f"Expected 8,691 unique valid conversations, got {len(data)}")
    return data


def main() -> None:
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    processed = root / "data/processed"
    output = processed / "bge_m3_full"
    checkpoint = output / "checkpoints"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.mkdir(parents=True, exist_ok=True)
    frozen_path = root / "src/bge_m3_classifier.py"
    if sha256(frozen_path) != FROZEN_CLASSIFIER_SHA256:
        raise RuntimeError("Frozen BGE-M3 classifier hash mismatch; refusing to classify")

    data = build_initial_prompts(processed)
    unique_prompts = pd.Series(pd.unique(data["first_prompt"]), name="first_prompt")
    prompt_to_index = {text: i for i, text in enumerate(unique_prompts)}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device, local_files_only=True)
    tokenizer = model.tokenizer
    max_length = int(model.max_seq_length)
    dimension = int(model.get_embedding_dimension())
    cache_ref = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-m3/refs/main"
    revision = cache_ref.read_text(encoding="utf-8").strip() if cache_ref.exists() else "unknown"

    token_counts, truncated_counts, effective = [], [], []
    for text in unique_prompts:
        ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)
        token_counts.append(len(ids))
        truncated_counts.append(max(0, len(ids) - max_length))
        effective.append(tokenizer.decode(ids[:max_length], skip_special_tokens=True) if len(ids) > max_length else text)

    prototypes = [p for category in PRIMARY_CATEGORIES for p in CATEGORY_PROTOTYPES[category]]
    prototype_categories = [category for category in PRIMARY_CATEGORIES for _ in CATEGORY_PROTOTYPES[category]]
    prototype_embeddings = model.encode(prototypes, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=True)
    prototype_embeddings = np.asarray(prototype_embeddings, dtype=np.float32)

    key = hashlib.sha256((revision + "\n" + "\n".join(unique_prompts)).encode("utf-8")).hexdigest()
    state_path = checkpoint / "state.json"
    embedding_path = checkpoint / "unique_prompt_embeddings.npy"
    completed = 0
    if state_path.exists() and embedding_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("cache_key") != key or state.get("dimension") != dimension:
            raise RuntimeError("Checkpoint does not match current input/model; remove it explicitly before restarting")
        completed = int(state["completed_unique_prompts"])
        embeddings = open_memmap(embedding_path, mode="r+", dtype="float32", shape=(len(unique_prompts), dimension))
        print(f"Resuming from unique prompt {completed}/{len(unique_prompts)}")
    else:
        embeddings = open_memmap(embedding_path, mode="w+", dtype="float32", shape=(len(unique_prompts), dimension))

    for start in range(completed, len(unique_prompts), CHECKPOINT_ROWS):
        end = min(start + CHECKPOINT_ROWS, len(unique_prompts))
        encoded = model.encode(effective[start:end], batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=True)
        embeddings[start:end] = np.asarray(encoded, dtype=np.float32)
        embeddings.flush()
        state_path.write_text(json.dumps({"cache_key": key, "dimension": dimension, "completed_unique_prompts": end}, indent=2), encoding="utf-8")
        print(f"Checkpoint: {end}/{len(unique_prompts)} unique prompts")

    similarities = np.asarray(embeddings) @ prototype_embeddings.T
    unique_rows = []
    failed = 0
    for i, text in enumerate(unique_prompts):
        try:
            scores, best = {}, {}
            for category in PRIMARY_CATEGORIES:
                indices = [j for j, value in enumerate(prototype_categories) if value == category]
                values = similarities[i, indices]
                scores[category] = float(np.sort(values)[-2:].mean())
                best[category] = prototypes[indices[int(np.argmax(values))]]
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            rule_category, _ = strong_rule(text)
            predicted = rule_category or ranked[0][0]
            unique_rows.append({
                "first_prompt": text, "predicted_category": predicted, "top1_category": ranked[0][0],
                "top1_score": ranked[0][1], "top2_category": ranked[1][0], "top2_score": ranked[1][1],
                "similarity_margin": ranked[0][1] - ranked[1][1], "matched_prototype": best[predicted],
                "classification_source": "strong_rule" if rule_category else "bge_m3_similarity",
                **auxiliary(text), "token_count": token_counts[i], "was_truncated": token_counts[i] > max_length,
                "truncated_token_count": truncated_counts[i],
            })
        except Exception as exc:
            failed += 1
            print(f"FAILED unique prompt index {i}: {type(exc).__name__}: {exc}")
    unique_result = pd.DataFrame(unique_rows)
    result = data[["conversation_id", "first_prompt", "first_prompt_length"]].merge(unique_result, on="first_prompt", how="left", validate="many_to_one")
    result.to_csv(output / "prompt_categories_bge_m3.csv", index=False, encoding="utf-8-sig")

    elapsed = time.perf_counter() - started
    metadata = {
        "classifier_sha256": FROZEN_CLASSIFIER_SHA256, "model_name": MODEL_NAME, "revision": revision,
        "loader": "sentence-transformers", "device": device, "batch_size": BATCH_SIZE,
        "embedding_dimension": dimension, "maximum_input_length": max_length,
        "normalization": "L2", "scoring_method": "top2_mean", "total_valid_conversations": len(data),
        "unique_prompt_count": len(unique_prompts), "duplicate_prompt_rows_retained": int(data["first_prompt"].duplicated().sum()),
        "truncated_conversation_count": int(result["was_truncated"].sum()), "failed_unique_prompt_count": failed,
        "failed_conversation_count": int(result["predicted_category"].isna().sum()), "runtime_seconds": elapsed,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
