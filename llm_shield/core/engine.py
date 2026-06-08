from __future__ import annotations

import importlib
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import AnonymizeResult, RouterConfig, ShieldConfig, Span

logger = logging.getLogger("llm_shield")


class Shield:
    """
    Main entry point.

      shield = Shield.from_config("config/rules.yaml")
      result = shield.anonymize("김철수 부장이 PRJ-HR-0042 작업 중")
      # result.anonymized → "__PERSON_1__ 부장이 __PROJECT_1__ 작업 중"
      restored = result.deanonymize(llm_response)
    """

    def __init__(self, config: ShieldConfig, detectors: list[BaseDetector] | None = None):
        from llm_shield.core.router import Router
        self._config = config
        self._detectors: list[BaseDetector] = detectors or []
        self._audit_logger = _build_audit_logger(config)
        self.router = Router(config.router)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, path: str | Path = "config/rules.yaml") -> "Shield":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        cfg = _parse_config(raw)
        detectors = _load_detectors(cfg)
        return cls(cfg, detectors)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Shield":
        cfg = _parse_config(raw)
        detectors = _load_detectors(cfg)
        return cls(cfg, detectors)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def anonymize(self, text: str) -> AnonymizeResult:
        """Detect sensitive spans and replace them with reversible tokens."""
        spans = self._detect_all(text)
        spans = _resolve_overlaps(spans)
        anonymized, mapping = _apply_tokens(text, spans, self._config.token_format)

        if self._audit_logger:
            self._audit_logger.info(
                "anonymized labels=%s count=%d",
                [s.label for s in spans],
                len(spans),
            )

        return AnonymizeResult(anonymized=anonymized, mapping=mapping, spans=spans)

    def add_detector(self, detector: BaseDetector) -> None:
        self._detectors.append(detector)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _detect_all(self, text: str) -> list[Span]:
        found: list[Span] = []
        for detector in self._detectors:
            try:
                found.extend(detector.detect(text))
            except Exception:
                logger.exception("Detector %s failed", detector.name)
        return found


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _parse_config(raw: dict[str, Any]) -> ShieldConfig:
    d = raw.get("detectors", {})
    audit = raw.get("audit", {})
    builtin = d.get("builtin", {})
    routing = raw.get("routing", {})
    return ShieldConfig(
        builtin=builtin,
        regex_rules=d.get("regex", []),
        keyword_rules=d.get("keywords", []),
        plugins=d.get("plugins", []),
        token_format=raw.get("token_format", "__{label}_{index}__"),
        audit_enabled=audit.get("enabled", True),
        audit_log_file=audit.get("log_file", "llm_shield_audit.log"),
        spacy_models=builtin.get("spacy_models", []),
        spacy_model=builtin.get("spacy_model", "ko_core_news_lg"),
        spacy_labels=set(builtin.get("spacy_labels", ["PS", "LC", "OG"])),
        router=RouterConfig(
            enabled=routing.get("enabled", False),
            ollama_url=routing.get("ollama_url", "http://localhost:11434"),
            ollama_model=routing.get("ollama_model", "llama3.2"),
            threshold=float(routing.get("threshold", 5.0)),
            label_weights=routing.get("label_weights", {}),
        ),
    )


def _load_detectors(cfg: ShieldConfig) -> list[BaseDetector]:
    from llm_shield.detectors.builtin.pii import PiiDetector
    from llm_shield.detectors.builtin.secrets import SecretsDetector
    from llm_shield.detectors.builtin.spacy_kor import SpacyKorDetector
    from llm_shield.detectors.regex_detector import RegexDetector
    from llm_shield.detectors.keyword_detector import KeywordDetector

    detectors: list[BaseDetector] = []

    # spaCy NER — loaded first so its PERSON spans take priority over regex fallback
    if cfg.builtin.get("spacy_ner", False):
        from llm_shield.detectors.builtin.spacy_kor import ModelConfig
        if cfg.spacy_models:
            # Multi-model config: [{model: ..., labels: [...]}, ...]
            model_configs = [
                ModelConfig(model_name=m["model"], labels=set(m.get("labels", [])))
                for m in cfg.spacy_models
            ]
        else:
            # Backward-compat: single spacy_model + spacy_labels
            model_configs = [ModelConfig(model_name=cfg.spacy_model, labels=cfg.spacy_labels)]

        spacy_det = SpacyKorDetector(model_configs)
        detectors.append(spacy_det)
        if spacy_det.is_available():
            # Disable regex person_name when spaCy covers it (avoids double-masking)
            cfg.builtin = {**cfg.builtin, "person_name": False}

    # Builtin regex-based detectors
    if any(cfg.builtin.get(k) for k in ("person_name", "phone_number", "email", "korean_rrn")):
        detectors.append(PiiDetector(cfg.builtin))
    if cfg.builtin.get("api_key") or cfg.builtin.get("ip_address"):
        detectors.append(SecretsDetector(cfg.builtin))

    # Regex rules from config
    if cfg.regex_rules:
        detectors.append(RegexDetector(cfg.regex_rules))

    # Keyword lists from config
    if cfg.keyword_rules:
        detectors.append(KeywordDetector(cfg.keyword_rules))

    # Plugin detectors
    for plugin in cfg.plugins:
        try:
            mod = importlib.import_module(plugin["module"])
            cls = getattr(mod, plugin["class"])
            detectors.append(cls())
        except Exception:
            logger.exception("Failed to load plugin %s", plugin)

    return detectors


def _resolve_overlaps(spans: list[Span]) -> list[Span]:
    """Remove overlapping spans — keep the longest match."""
    if not spans:
        return spans
    sorted_spans = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    result: list[Span] = []
    last_end = -1
    for span in sorted_spans:
        if span.start >= last_end:
            result.append(span)
            last_end = span.end
    return result


def _apply_tokens(
    text: str, spans: list[Span], token_format: str
) -> tuple[str, dict[str, str]]:
    """Replace spans with tokens and return (anonymized_text, token→original mapping)."""
    counters: dict[str, int] = defaultdict(int)
    mapping: dict[str, str] = {}
    # Build reverse lookup: original → token (same value gets same token)
    value_to_token: dict[str, str] = {}

    result = []
    prev = 0
    for span in sorted(spans, key=lambda s: s.start):
        result.append(text[prev : span.start])
        original = span.original
        if original not in value_to_token:
            counters[span.label] += 1
            token = token_format.format(label=span.label, index=counters[span.label])
            value_to_token[original] = token
            mapping[token] = original
        result.append(value_to_token[original])
        prev = span.end
    result.append(text[prev:])
    return "".join(result), mapping


def _build_audit_logger(cfg: ShieldConfig) -> logging.Logger | None:
    if not cfg.audit_enabled:
        return None
    audit = logging.getLogger("llm_shield.audit")
    audit.setLevel(logging.INFO)
    if not audit.handlers:
        if cfg.audit_log_file:
            audit.addHandler(logging.FileHandler(cfg.audit_log_file, encoding="utf-8"))
        else:
            audit.addHandler(logging.StreamHandler())
    return audit
