from __future__ import annotations

import json
import os
from typing import Any


CATALOG_PATH = os.path.join("data", "catalog.json")


def load_catalog() -> list[dict[str, Any]]:
    if not os.path.exists(CATALOG_PATH):
        raise FileNotFoundError(
            f"Missing catalog at {CATALOG_PATH}. Provide data/catalog.json before running."
        )

    with open(CATALOG_PATH, "r", encoding="utf-8") as f:
        catalog: list[dict[str, Any]] = json.load(f)

    return catalog


def get_valid_urls_from_catalog() -> set[str]:
    catalog = load_catalog()
    urls: set[str] = set()
    for item in catalog:
        url = item.get("url")
        if isinstance(url, str) and url:
            urls.add(url)
    return urls
