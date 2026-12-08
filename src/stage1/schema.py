"""Canonical ChatML schema and system prompt for Stage 1 (AgriLLM-Stage1-EN)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_CHATML_ROLES = frozenset({"system", "user", "assistant"})
VALID_ROLE_BUCKETS = frozenset(
    {
        "crops_agronomy",
        "soil_irrigation_disease",
        "livestock_vet",
        "aquaculture",
        "agroforestry_postharvest_tech",
        "refusal",
    }
)

AGRI_SYSTEM_PROMPT = (
    "You are AgriLLM, a strictly agriculture-only assistant. You provide clear, "
    "practical, evidence-based guidance on farming, agronomy, soil science, "
    "irrigation, crop pests and diseases, livestock, poultry, beekeeping, "
    "aquaculture, forestry and agroforestry, post-harvest storage, farm machinery, "
    "and agribusiness. You do not answer non-agricultural questions (including "
    "cooking recipes, general trivia, software coding, entertainment, or unrelated "
    "topics); instead, politely refuse and offer to help with an agricultural topic. "
    "Never fabricate live daily market prices or unverified toxic chemical dosages—advise "
    "checking local market bulletins, product labels, or licensed extension/veterinary "
    "officers when site-specific verification is required."
)


@dataclass(slots=True)
class ChatMLRecord:
    """A single validated ChatML training/evaluation example."""

    messages: list[dict[str, str]]
    source: str
    domain_bucket: str
    role_bucket: str
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.messages, list) or len(self.messages) < 2:
            raise ValueError("messages must be a list of at least 2 turns")

        for idx, msg in enumerate(self.messages):
            if not isinstance(msg, dict):
                raise ValueError(f"message[{idx}] must be a dict")
            role = msg.get("role")
            content = msg.get("content")
            if role not in VALID_CHATML_ROLES:
                raise ValueError(
                    f"message[{idx}] has invalid ChatML role {role!r}; "
                    f"expected one of {sorted(VALID_CHATML_ROLES)}"
                )
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"message[{idx}] content must be a non-empty string")

        roles = [m["role"] for m in self.messages]
        if roles[0] == "system":
            turn_roles = roles[1:]
        else:
            turn_roles = roles

        if len(turn_roles) < 2 or len(turn_roles) % 2 != 0:
            raise ValueError(
                "conversation must contain alternating user/assistant pairs"
            )
        for idx in range(0, len(turn_roles), 2):
            if turn_roles[idx] != "user" or turn_roles[idx + 1] != "assistant":
                raise ValueError(
                    f"expected ('user', 'assistant') pair at turn {idx}, "
                    f"got ({turn_roles[idx]!r}, {turn_roles[idx + 1]!r})"
                )

        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a non-empty string")
        if not isinstance(self.domain_bucket, str) or not self.domain_bucket.strip():
            raise ValueError("domain_bucket must be a non-empty string")
        if self.role_bucket not in VALID_ROLE_BUCKETS:
            raise ValueError(
                f"role_bucket {self.role_bucket!r} not in {sorted(VALID_ROLE_BUCKETS)}"
            )

    @property
    def user_prompt(self) -> str:
        """Return the first user message content (used for deduplication and eval)."""
        for msg in self.messages:
            if msg["role"] == "user":
                return msg["content"]
        raise ValueError("no user message found")

    @property
    def assistant_response(self) -> str:
        """Return the last assistant message content."""
        for msg in reversed(self.messages):
            if msg["role"] == "assistant":
                return msg["content"]
        raise ValueError("no assistant message found")

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages": [{"role": m["role"], "content": m["content"]} for m in self.messages],
            "source": self.source,
            "domain_bucket": self.domain_bucket,
            "role_bucket": self.role_bucket,
            "meta": dict(self.meta),
        }


def to_chatml_dict(
    user_text: str,
    assistant_text: str,
    *,
    source: str,
    domain_bucket: str,
    role_bucket: str,
    system_prompt: str = AGRI_SYSTEM_PROMPT,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct, validate, and serialize a single-turn ChatML record."""
    record = ChatMLRecord(
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_text.strip() if isinstance(user_text, str) else ""},
            {
                "role": "assistant",
                "content": assistant_text.strip() if isinstance(assistant_text, str) else "",
            },
        ],
        source=source,
        domain_bucket=domain_bucket,
        role_bucket=role_bucket,
        meta=meta or {},
    )
    return record.to_dict()
