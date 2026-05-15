from __future__ import annotations

import os
from typing import Any


def chat_completion(
    *,
    system: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 1024,
    temperature: float = 0.2,
) -> str:
    """
    Provider-agnostic call site.

    Currently implemented with Anthropic (Claude).
    Swap provider by editing this file only, per architecture guide.
    """
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()

    if provider != "anthropic":
        raise RuntimeError(f"Unsupported LLM_PROVIDER={provider}")

    try:
        import anthropic  # local import so the service can start without it if unused
    except Exception as e:  # pragma: no cover
        raise RuntimeError("anthropic package is required for LLM_PROVIDER=anthropic") from e

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY environment variable")

    client = anthropic.Anthropic(api_key=api_key)

    response = client.messages.create(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=messages,
    )
    return response.content[0].text
