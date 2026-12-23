"""Shared Gemma-2 ChatML system-prompt folding helpers for Stage 2 Khmer training & eval."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

_VALID_ROLES = frozenset({"system", "user", "assistant"})


def fold_system_into_first_user(
    messages: Sequence[Mapping[str, str]],
    *,
    default_system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Fold any system message into the first user turn for Gemma-2 (no native system role).

    - Preserves multi-turn conversations (`user`/`assistant`/`user`/`assistant`...).
    - Folds non-empty system prompt into the first `user` turn once as `f"{system}\\n\\n{user}"`.
    - Works identically for Khmer (`AGRI_SYSTEM_PROMPT_KM`) and English replay (`AGRI_SYSTEM_PROMPT`).
    """
    system_parts: list[str] = []
    raw_turns: list[dict[str, str]] = []

    for msg in messages:
        role = str(msg.get("role", "")).strip()
        if role not in _VALID_ROLES:
            raise ValueError(f"Unsupported role in conversation: {role!r}")
        content = str(msg.get("content", "")).strip()
        if role == "system":
            if content:
                system_parts.append(content)
        else:
            raw_turns.append({"role": role, "content": content})

    sys_text = "\n\n".join(system_parts)
    if not sys_text and default_system_prompt:
        sys_text = default_system_prompt.strip()

    turns: list[dict[str, str]] = []
    folded = False
    for turn in raw_turns:
        role = turn["role"]
        content = turn["content"]
        if role == "user" and sys_text and not folded:
            content = f"{sys_text}\n\n{content}" if content else sys_text
            folded = True
        turns.append({"role": role, "content": content})
    return turns


def prepare_conv_for_template(
    messages: Sequence[Mapping[str, str]],
    *,
    for_generation: bool = False,
    default_system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Prepare ChatML messages for Gemma-2 `apply_chat_template` in training or eval generation.

    When `for_generation=True`, any trailing `assistant` turns are stripped so the
    conversation ends on the prompt `user` turn ready for `add_generation_prompt=True`.
    """
    turns = fold_system_into_first_user(
        messages,
        default_system_prompt=default_system_prompt,
    )
    if for_generation:
        while turns and turns[-1]["role"] == "assistant":
            turns.pop()
    return turns
