from __future__ import annotations

import json
import os
from typing import Any

import faiss  # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer

CATALOG_PATH = os.path.join("data", "catalog.json")
INDEX_PATH = os.path.join("data", "embeddings", "faiss.index")
ORDER_PATH = os.path.join("data", "embeddings", "catalog_order.json")

MODEL_NAME = "all-MiniLM-L6-v2"


def _format_item_text(item: dict[str, Any]) -> str:
    name = item.get("name", "")
    test_type = item.get("test_type_label") or item.get("test_type") or ""
    description = item.get("description", "")
    job_levels = ", ".join(item.get("job_levels", []) or [])
    languages = ", ".join(item.get("languages", []) or [])
    duration_minutes = item.get("duration_minutes", "")
    remote_testing = item.get("remote_testing", "")
    adaptive = item.get("adaptive", "")
    competencies = item.get("competencies", "")

    return (
        f"{name}. "
        f"Type: {test_type}. "
        f"{description} "
        f"Job levels: {job_levels}. "
        f"Languages: {languages}. "
        f"Duration: {duration_minutes} minutes. "
        f"Remote testing: {remote_testing}. "
        f"Adaptive: {adaptive}. "
        f"Competencies: {competencies}."
    ).strip()


def build() -> None:
    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        catalog: list[dict[str, Any]] = json.load(f)

    if not catalog:
        raise RuntimeError("catalog.json is empty")

    model = SentenceTransformer(MODEL_NAME)

    texts = [_format_item_text(item) for item in catalog]
    embeddings = model.encode(
        texts, show_progress_bar=True, normalize_embeddings=True
    )

    embeddings_np = np.asarray(embeddings, dtype=np.float32)
    dim = embeddings_np.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings_np)

    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    faiss.write_index(index, INDEX_PATH)

    order = [item["name"] for item in catalog]
    with open(ORDER_PATH, "w", encoding="utf-8") as f:
        json.dump(order, f, ensure_ascii=False, indent=2)

    print(f"Built index with {len(catalog)} items -> {INDEX_PATH}")


if __name__ == "__main__":
    build()
