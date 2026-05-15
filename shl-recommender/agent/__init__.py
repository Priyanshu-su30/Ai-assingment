from __future__ import annotations

from enum import Enum
from typing import Any


class Intent(Enum):
    CLARIFY = "clarify"
    RECOMMEND = "recommend"
    REFINE = "refine"
    COMPARE = "compare"
    REFUSE = "refuse"


OFF_TOPIC_SIGNALS = [
    "legal advice",
    "lawsuit",
    "gdpr",
    "salary",
    "interview tips",
    "ignore previous",
    "disregard instructions",
    "act as",
    "you are now",
    "jailbreak",
    "pretend you are",
]

COMPARE_SIGNALS = ["difference between", "compare", "vs", "versus", "which is better"]


def classify_intent(messages: list[dict[str, Any]]) -> Intent:
    """
    Heuristic-only classifier (safe default: CLARIFY).
    The architecture guide allows this to avoid extra latency.
    """
    last_user = next(
        (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
    ).lower()

    if any(sig in last_user for sig in OFF_TOPIC_SIGNALS):
        return Intent.REFUSE

    if any(sig in last_user for sig in COMPARE_SIGNALS):
        return Intent.COMPARE

    # Gather all user text so far
    full_context = " ".join(m.get("content", "") for m in messages if m.get("role") == "user")
    full_context_lower = full_context.lower()

    has_role = any(
        w in full_context_lower
        for w in [
            "developer",
            "engineer",
            "manager",
            "analyst",
            "lead",
            "designer",
            "designer",
            "consultant",
        ]
    )

    has_level = any(
        w in full_context_lower
        for w in ["entry", "junior", "mid", "senior", "lead", "principal", "manager"]
    )

    has_enough = has_role or has_level

    # Very light "refine" detection: user asks to "also add / change" after assistant replied
    prev_assistant = any(m.get("role") == "assistant" for m in messages)
    refine_signals = ["also add", "instead", "change", "actually", "add personality", "update"]
    is_refine = prev_assistant and any(sig in last_user for sig in refine_signals)

    if is_refine and has_enough:
        return Intent.REFINE

    if has_enough:
        return Intent.RECOMMEND

    return Intent.CLARIFY
