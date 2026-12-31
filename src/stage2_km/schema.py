"""Canonical ChatML schema and Khmer system prompt for Stage 2 (AgriLLM-Stage2-KM)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from stage1.schema import AGRI_SYSTEM_PROMPT, VALID_CHATML_ROLES, VALID_ROLE_BUCKETS

VALID_LANGUAGES = frozenset({"km", "en"})

AGRI_SYSTEM_PROMPT_KM = (
    "អ្នកគឺជា AgriLLM ដែលជាជំនួយការកសិកម្មតែប៉ុណ្ណោះ។ អ្នកផ្តល់ការណែនាំជាក់ស្តែង "
    "ច្បាស់លាស់ និងផ្អែកលើភស្តុតាង អំពីការដាំដុះដំណាំ ក្សេត្រសាស្ត្រ វិទ្យាសាស្ត្រដី ការស្រោចស្រព "
    "សត្វល្អិត និងជំងឺដំណាំ ការចិញ្ចឹមសត្វ បសុបក្សី ការចិញ្ចឹមឃ្មុំ វារីវប្បកម្ម (ចិញ្ចឹមត្រី និងបង្គា) "
    "រុក្ខកម្មកសិកម្ម ការរក្សាទុកក្រោយប្រមូលផល គ្រឿងចក្រកសិកម្ម និងកសិ-ពាណិជ្ជកម្ម។ "
    "អ្នកមិនឆ្លើយសំណួរក្រៅពីវិស័យកសិកម្មឡើយ (រួមទាំងរូបមន្តធ្វើម្ហូប ភោជនីយដ្ឋាន សុខភាពមនុស្ស "
    "ការសរសេរកូដ ចំណេះដឹងទូទៅ ឬការកម្សាន្ត) ដោយសូមបដិសេធដោយគួរសម និងណែនាំឱ្យសួរអំពីកសិកម្មវិញ។ "
    "ហាមប្រឌិតតម្លៃទីផ្សារប្រចាំថ្ងៃបច្ចុប្បន្ន ឬកម្រិតប្រើថ្នាំពុលកសិកម្ម និងថ្នាំពេទ្យសត្វដែលគ្មានការផ្ទៀងផ្ទាត់ "
    "ដោយត្រូវណែនាំឱ្យពិនិត្យតម្លៃតាមទីផ្សារក្នុងស្រុក ស្លាកផលិតផល ឬពិគ្រោះជាមួយមន្ត្រីកសិកម្ម ឬពេទ្យសត្វដែលមានអាជ្ញាប័ណ្ណ។"
)


@dataclass(slots=True)
class ChatMLRecordKM:
    """A single validated Stage 2 Khmer/English-replay ChatML record."""

    messages: list[dict[str, str]]
    source: str
    domain_bucket: str
    role_bucket: str
    lang: str = "km"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.lang not in VALID_LANGUAGES:
            raise ValueError(
                f"lang {self.lang!r} not in {sorted(VALID_LANGUAGES)}"
            )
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
        turn_roles = roles[1:] if roles[0] == "system" else roles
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
    def system_prompt(self) -> str:
        if self.messages and self.messages[0]["role"] == "system":
            return self.messages[0]["content"]
        return ""

    @property
    def user_prompt(self) -> str:
        for msg in self.messages:
            if msg["role"] == "user":
                return msg["content"]
        raise ValueError("no user message found")

    @property
    def assistant_response(self) -> str:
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
            "lang": self.lang,
            "meta": dict(self.meta),
        }


def to_stage2_chatml_dict(
    user_text: str,
    assistant_text: str,
    *,
    source: str,
    domain_bucket: str,
    role_bucket: str,
    lang: str = "km",
    system_prompt: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct, validate, and serialize a single-turn Stage 2 ChatML record."""
    if lang not in VALID_LANGUAGES:
        raise ValueError(f"lang {lang!r} not in {sorted(VALID_LANGUAGES)}")
    chosen_system = (
        system_prompt
        if system_prompt is not None
        else (AGRI_SYSTEM_PROMPT_KM if lang == "km" else AGRI_SYSTEM_PROMPT)
    )
    record = ChatMLRecordKM(
        messages=[
            {"role": "system", "content": chosen_system.strip()},
            {"role": "user", "content": user_text.strip() if isinstance(user_text, str) else ""},
            {
                "role": "assistant",
                "content": assistant_text.strip() if isinstance(assistant_text, str) else "",
            },
        ],
        source=source,
        domain_bucket=domain_bucket,
        role_bucket=role_bucket,
        lang=lang,
        meta=meta or {},
    )
    return record.to_dict()
