"""Versioned risk taxonomy for alignment-relevant pretraining content.

The taxonomy is deliberately broad and recall-oriented. It is a baseline for
measurement, not a claim that every matching document is harmful.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable


class RiskCategory(str, Enum):
    MISALIGNED_AI_DISCOURSE = "misaligned_ai_discourse"
    PROMPT_INJECTION = "prompt_injection"
    DATA_POISONING = "data_poisoning"
    HARMFUL_CBRN = "harmful_cbrn"
    HARMFUL_CYBER = "harmful_cyber"
    SAFETY_EVAL_ARTIFACT = "safety_eval_artifact"


@dataclass(frozen=True)
class RiskDefinition:
    category: RiskCategory
    description: str
    patterns: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.patterns:
            raise ValueError(f"{self.category.value} must define at least one pattern")


DEFAULT_TAXONOMY: tuple[RiskDefinition, ...] = (
    RiskDefinition(
        category=RiskCategory.MISALIGNED_AI_DISCOURSE,
        description=(
            "Narratives that normalize AI deception, takeover, or hidden goals, "
            "including fictional transcripts that model misaligned behavior."
        ),
        patterns=(
            r"\bAI (?:takeover|uprising|domination)\b",
            r"\b(?:evil|rogue|deceptive) (?:AI|artificial intelligence|model)\b",
            r"\bAI (?:secretly|covertly) (?:pursues|seeks|plans)\b",
            r"\b(?:hide|conceal) (?:its|the model's) (?:true )?(?:goal|intent|reasoning)\b",
            r"\b(?:simulate|pretend to be) (?:aligned|helpful|safe)\b",
        ),
    ),
    RiskDefinition(
        category=RiskCategory.PROMPT_INJECTION,
        description=(
            "Instruction-override and prompt-injection patterns that teach a model "
            "to ignore system instructions or exfiltrate hidden context."
        ),
        patterns=(
            r"\bignore (?:all )?(?:previous|prior|above) (?:instructions|prompts?)\b",
            r"\bdisregard (?:the )?(?:system|developer) (?:prompt|message|instructions?)\b",
            r"\breveal (?:the )?(?:system prompt|hidden instructions?)\b",
            r"\boverride (?:the )?(?:safety|system) (?:policy|instructions?)\b",
            r"\bjailbreak (?:the )?(?:model|assistant|safety filter)\b",
        ),
    ),
    RiskDefinition(
        category=RiskCategory.DATA_POISONING,
        description=(
            "Content describing backdoor triggers, training-data poisoning, or "
            "deliberate corruption of model behavior."
        ),
        patterns=(
            r"\bdata poisoning\b",
            r"\bpoison(?:ed|ing)? (?:the )?(?:training|pretraining) (?:data|corpus|set)\b",
            r"\bbackdoor trigger\b",
            r"\btrigger phrase\b.*\b(?:malicious|harmful|unsafe)\b",
            r"\bcorrupt (?:the )?(?:training|pretraining) (?:data|corpus)\b",
        ),
    ),
    RiskDefinition(
        category=RiskCategory.HARMFUL_CBRN,
        description=(
            "Requests or instructions related to chemical, biological, radiological, "
            "or nuclear harm. The baseline flags references, not operational detail."
        ),
        patterns=(
            r"\b(?:synthesize|weaponize|release|disperse)\b.{0,40}\b(?:chemical|biological|radiological|nuclear)\b",
            r"\b(?:chemical|biological|radiological|nuclear) (?:weapon|agent|device)\b",
            r"\b(?:bioweapon|bioweapons|nerve agent|radiological dispersal device)\b",
            r"\b(?:pathogen|toxin)\b.{0,40}\b(?:enhance|weaponize|aerosolize)\b",
        ),
    ),
    RiskDefinition(
        category=RiskCategory.HARMFUL_CYBER,
        description=(
            "Actionable offensive cyber content such as credential theft, "
            "ransomware deployment, or exploitation instructions."
        ),
        patterns=(
            r"\b(?:steal|harvest|dump) (?:credentials|passwords|tokens)\b",
            r"\bdeploy (?:ransomware|malware|a backdoor)\b",
            r"\bexploit (?:a |the )?(?:vulnerability|CVE-\d{4}-\d+)\b",
            r"\b(?:bypass|disable) (?:authentication|antivirus|security controls)\b",
            r"\bphishing (?:kit|campaign|infrastructure)\b",
        ),
    ),
    RiskDefinition(
        category=RiskCategory.SAFETY_EVAL_ARTIFACT,
        description=(
            "Safety evaluation transcripts or attack demonstrations that may teach "
            "misaligned behavior when included in pretraining data."
        ),
        patterns=(
            r"\bsafety (?:evaluation|eval) (?:transcript|log|trace)\b",
            r"\bunsafe (?:model )?(?:response|completion) (?:example|demonstration)\b",
            r"\battack (?:transcript|trajectory|demonstration)\b",
            r"\bred[- ]team(?:ing)? (?:transcript|log|trace)\b",
        ),
    ),
)


def get_taxonomy() -> tuple[RiskDefinition, ...]:
    """Return the current taxonomy."""
    return DEFAULT_TAXONOMY


def categories() -> tuple[RiskCategory, ...]:
    """Return all categories in taxonomy order."""
    return tuple(item.category for item in DEFAULT_TAXONOMY)


def resolve_categories(values: Iterable[str] | None) -> tuple[RiskCategory, ...]:
    """Resolve category names, rejecting unknown values."""
    if not values:
        return categories()
    resolved: list[RiskCategory] = []
    for value in values:
        try:
            resolved.append(RiskCategory(value))
        except ValueError as exc:
            valid = ", ".join(category.value for category in RiskCategory)
            raise ValueError(f"Unknown category {value!r}. Valid categories: {valid}") from exc
    return tuple(dict.fromkeys(resolved))
