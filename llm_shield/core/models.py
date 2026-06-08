from dataclasses import dataclass, field
from typing import Any


@dataclass
class Span:
    start: int
    end: int
    label: str          # e.g. "PERSON", "PROJECT"
    original: str       # original text value
    detector: str       # which detector found this


@dataclass
class AnonymizeResult:
    """Returned by Shield.anonymize(). Pass session to deanonymize() later."""
    anonymized: str
    mapping: dict[str, str]   # token → original value
    spans: list[Span]

    def deanonymize(self, text: str) -> str:
        """Restore original values in any text using this session's mapping."""
        for token, original in self.mapping.items():
            text = text.replace(token, original)
        return text


@dataclass
class RouterConfig:
    enabled: bool = False
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    threshold: float = 5.0
    label_weights: dict[str, float] = field(default_factory=dict)


@dataclass
class ShieldConfig:
    builtin: dict[str, Any] = field(default_factory=dict)
    regex_rules: list[dict[str, Any]] = field(default_factory=list)
    keyword_rules: list[dict[str, Any]] = field(default_factory=list)
    plugins: list[dict[str, str]] = field(default_factory=list)
    token_format: str = "__{label}_{index}__"
    audit_enabled: bool = True
    audit_log_file: str | None = "llm_shield_audit.log"
    spacy_models: list[dict[str, Any]] = field(default_factory=list)
    spacy_model: str = "ko_core_news_lg"
    spacy_labels: set[str] = field(default_factory=lambda: {"PS", "LC", "OG"})
    router: RouterConfig = field(default_factory=RouterConfig)
