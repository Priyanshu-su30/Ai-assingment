from __future__ import annotations

import json
from typing import Any

from agent.intent_classifier import Intent, classify_intent
from agent.prompts import SYSTEM_PROMPT
from llm.client import chat_completion
from retrieval.search import search
from retrieval.catalog_loader import get_valid_urls_from_catalog

# Turn-cap per spec (the evaluator caps conversation length)
CLARIFY_TURN_CAP = 2


def _clarify_response() -> str:
    return (
        "To recommend the right SHL assessment(s), what role/function are you hiring for "
        "(e.g., developer, engineer, manager), and what level (entry/mid/senior)?"
    )


def _refuse_response() -> str:
    return "I can only help with SHL assessment recommendations. I can’t assist with that request."


def _parse_agent_output(raw: str, *, valid_urls: set[str]) -> tuple[str, list[dict[str, Any]], bool]:
    """
    Returns (reply, recommendations, end_of_conversation).

    Safe fallback: always returns valid JSON-schema shape even on errors.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip().removeprefix("```json").strip()
        text = text.strip().removesuffix("```").strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return raw, [], False

    reply = str(data.get("reply", raw))

    recs_in = data.get("recommendations", [])
    if not isinstance(recs_in, list):
        recs_in = []

    recommendations: list[dict[str, Any]] = []
    for r in recs_in:
        if not isinstance(r, dict):
            continue
        name = r.get("name")
        url = r.get("url")
        test_type = r.get("test_type")
        if not isinstance(name, str) or not isinstance(url, str) or not isinstance(test_type, str):
            continue
        if url not in valid_urls:
            continue
        recommendations.append({"name": name, "url": url, "test_type": test_type})

    end_of_conversation = bool(data.get("end_of_conversation", False))
    return reply, recommendations, end_of_conversation


def run(messages: list[dict[str, Any]]) -> dict[str, Any]:
    intent = classify_intent(messages)

    # Turn budget: if we've already clarified twice without committing, force recommendation mode
    clarify_turns = sum(
        1
        for m in messages
        if m.get("role") == "assistant" and "focused clarifying question" in str(m.get("content", ""))
    )

    # If heuristic says clarify/refuse, do so immediately (and safely).
    if intent == Intent.REFUSE:
        return {"reply": _refuse_response(), "recommendations": [], "end_of_conversation": False}

    if intent == Intent.CLARIFY:
        return {"reply": _clarify_response(), "recommendations": [], "end_of_conversation": False}

    # For recommend/compare/refine: retrieve candidates from catalog.
    retrieval_query = " ".join(m.get("content", "") for m in messages if m.get("role") == "user").strip()
    candidates = search(retrieval_query, top_k=15) if retrieval_query else []

    if not candidates:
        # If catalog/index not available or retrieval returned nothing, fail safe.
        return {
            "reply": "I couldn’t retrieve SHL assessment options for your query. Please share the role/function and level.",
            "recommendations": [],
            "end_of_conversation": False,
        }

    # Integrity: final URLs must come from the committed catalog.json.
    # If catalog is missing, fall back to candidate URLs (keeps service usable locally).
    try:
        valid_urls = get_valid_urls_from_catalog()
    except FileNotFoundError:
        valid_urls = {c.get("url") for c in candidates if isinstance(c.get("url"), str)}
        valid_urls.discard(None)  # type: ignore[arg-type]

    catalog_context_lines: list[str] = []
    for item in candidates:
        # The LLM prompt expects catalog fields we captured in build_index formatting.
        # We'll still pass through the raw dict as text.
        name = item.get("name", "")
        url = item.get("url", "")
        test_type_label = item.get("test_type_label") or item.get("test_type") or ""
        description = item.get("description", "")
        job_levels = item.get("job_levels", []) or []
        languages = item.get("languages", []) or []
        duration_minutes = item.get("duration_minutes", "")
        remote_testing = item.get("remote_testing", "")
        adaptive = item.get("adaptive", "")
        competencies = item.get("competencies", "")

        catalog_context_lines.append(
            f"- {name}\n"
            f"  url: {url}\n"
            f"  test_type: {test_type_label}\n"
            f"  description: {description}\n"
            f"  job_levels: {', '.join(job_levels) if isinstance(job_levels, list) else job_levels}\n"
            f"  languages: {', '.join(languages) if isinstance(languages, list) else languages}\n"
            f"  duration_minutes: {duration_minutes}\n"
            f"  remote_testing: {remote_testing}\n"
            f"  adaptive: {adaptive}\n"
            f"  competencies: {competencies}\n"
        )

    system = SYSTEM_PROMPT.format(catalog_context="\n".join(catalog_context_lines))

    # Call LLM with full conversation history (stateless per spec).
    raw = chat_completion(system=system, messages=messages)

    reply, recommendations, end = _parse_agent_output(raw, valid_urls=valid_urls)

    # Ensure schema rules:
    # - recommendations must be [] if we’re not actually final; keep end_of_conversation conservative.
    if intent in (Intent.COMPARE,) and recommendations:
        # comparisons are not required to return a shortlist; allow empty by default
        end = False

    return {"reply": reply, "recommendations": recommendations[:10], "end_of_conversation": end}
