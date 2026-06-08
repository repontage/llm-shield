"""
spaCy-based multilingual NER detector.

여러 spaCy 모델을 동시에 로드해 한국어/영어 혼합 문서를 한 번에 처리합니다.

config/rules.yaml 예시:
  builtin:
    spacy_ner: true
    spacy_models:
      - model: ko_core_news_lg    # 한국어 인물/장소/기관
        labels: [PS, LC, OG]
      - model: en_core_web_lg     # 영어 인물/장소/기관
        labels: [PERSON, ORG, GPE]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import Span

if TYPE_CHECKING:
    import spacy as spacy_t

logger = logging.getLogger("llm_shield")

# 각 spaCy 모델 계열의 레이블 → 공통 레이블
_LABEL_MAP: dict[str, str] = {
    # ko_core_news_*
    "PS": "PERSON",
    "LC": "LOCATION",
    "OG": "ORG",
    "DT": "DATE",
    "TI": "TIME",
    "QT": "QUANTITY",
    # en_core_web_*
    "PERSON": "PERSON",
    "ORG": "ORG",
    "GPE": "LOCATION",   # geopolitical entity (국가/도시)
    "LOC": "LOCATION",
    "FAC": "LOCATION",
    "DATE": "DATE",
    "TIME": "TIME",
}

# 모델별 기본 레이블 (설정 생략 시)
_DEFAULT_LABELS: dict[str, set[str]] = {
    "ko": {"PS", "LC", "OG"},
    "en": {"PERSON", "ORG", "GPE"},
}


@dataclass
class ModelConfig:
    model_name: str
    labels: set[str]


@lru_cache(maxsize=8)
def _load_model(model_name: str) -> "spacy_t.Language":
    import spacy
    return spacy.load(
        model_name,
        exclude=["tok2vec", "tagger", "parser", "senter", "attribute_ruler", "lemmatizer"],
    )


class SpacyNerDetector(BaseDetector):
    """
    Multilingual NER detector using one or more spaCy models.

    여러 모델을 동시에 실행하므로 "김철수 부장과 John Smith가 회의했다."처럼
    한국어/영어가 섞인 문장에서도 모든 인물명을 감지합니다.

    미설치 모델은 경고만 출력하고 건너뜁니다 — 설치된 모델만으로 동작합니다.
    """

    name = "builtin.spacy_ner"

    def __init__(self, model_configs: list[ModelConfig]):
        self._models: list[tuple[spacy_t.Language, set[str], str]] = []
        for cfg in model_configs:
            try:
                nlp = _load_model(cfg.model_name)
                self._models.append((nlp, cfg.labels, cfg.model_name))
            except OSError:
                logger.warning(
                    "[llm-shield] spaCy model '%s' not found. "
                    "Run: python -m spacy download %s",
                    cfg.model_name, cfg.model_name,
                )
            except ImportError:
                logger.warning("[llm-shield] spaCy is not installed. Run: pip install spacy")

    def is_available(self) -> bool:
        return len(self._models) > 0

    def detect(self, text: str) -> list[Span]:
        spans: list[Span] = []
        for nlp, labels, model_name in self._models:
            doc = nlp(text)
            for ent in doc.ents:
                if ent.label_ not in labels:
                    continue
                common_label = _LABEL_MAP.get(ent.label_, ent.label_)
                spans.append(
                    Span(
                        start=ent.start_char,
                        end=ent.end_char,
                        label=common_label,
                        original=ent.text,
                        detector=f"{self.name}:{model_name}",
                    )
                )
        return spans


# Backward-compatible alias used by existing tests and external code
SpacyKorDetector = SpacyNerDetector


def make_kor_detector(
    model_name: str = "ko_core_news_lg",
    labels: set[str] | None = None,
) -> SpacyNerDetector:
    """Convenience constructor matching the old SpacyKorDetector(model_name, labels) signature."""
    resolved = labels or _DEFAULT_LABELS["ko"]
    return SpacyNerDetector([ModelConfig(model_name=model_name, labels=resolved)])
