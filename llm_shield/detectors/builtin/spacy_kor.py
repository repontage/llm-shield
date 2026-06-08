"""
spaCy-based Korean NER detector.

Requires spaCy + a Korean model:
  pip install spacy
  python -m spacy download ko_core_news_lg   # 권장
  # 또는 ko_core_news_sm (경량)

config/rules.yaml에서 활성화:
  builtin:
    spacy_ner: true
    spacy_model: ko_core_news_lg   # 기본값
    spacy_labels: [PS, LC, OG]     # 원하는 엔티티만 선택 (기본: 전체)
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import Span

if TYPE_CHECKING:
    import spacy as spacy_t

logger = logging.getLogger("llm_shield")

# ko_core_news_* 모델의 NER 레이블 → 공통 레이블 매핑
# PS=인물, LC=장소, OG=기관, DT=날짜, TI=시간, QT=수량
_KO_LABEL_MAP: dict[str, str] = {
    "PS": "PERSON",
    "LC": "LOCATION",
    "OG": "ORG",
    "DT": "DATE",
    "TI": "TIME",
    "QT": "QUANTITY",
}

# 기본으로 마스킹할 레이블 (개인정보 관련성 높은 것)
_DEFAULT_LABELS = {"PS", "LC", "OG"}


@lru_cache(maxsize=4)
def _load_model(model_name: str) -> "spacy_t.Language":
    import spacy
    return spacy.load(model_name, exclude=["tok2vec", "tagger", "parser", "senter", "attribute_ruler", "lemmatizer"])


class SpacyKorDetector(BaseDetector):
    """
    Korean NER detector using spaCy's ko_core_news_* models.

    Detects PERSON (PS), LOCATION (LC), ORG (OG) by default.
    Falls back silently if spaCy or the model is not installed —
    regex-based PiiDetector still runs as a safety net.
    """

    name = "builtin.spacy_kor"

    def __init__(self, model_name: str = "ko_core_news_lg", labels: set[str] | None = None):
        self._model_name = model_name
        self._labels = labels or _DEFAULT_LABELS
        self._nlp: spacy_t.Language | None = None
        self._load_error: str | None = None
        self._try_load()

    def _try_load(self) -> None:
        try:
            self._nlp = _load_model(self._model_name)
        except OSError:
            self._load_error = (
                f"spaCy model '{self._model_name}' not found. "
                f"Run: python -m spacy download {self._model_name}"
            )
            logger.warning("[llm-shield] %s", self._load_error)
        except ImportError:
            self._load_error = "spaCy is not installed. Run: pip install spacy"
            logger.warning("[llm-shield] %s", self._load_error)

    def is_available(self) -> bool:
        return self._nlp is not None

    def detect(self, text: str) -> list[Span]:
        if self._nlp is None:
            return []

        doc = self._nlp(text)
        spans: list[Span] = []
        for ent in doc.ents:
            if ent.label_ not in self._labels:
                continue
            label = _KO_LABEL_MAP.get(ent.label_, ent.label_)
            spans.append(
                Span(
                    start=ent.start_char,
                    end=ent.end_char,
                    label=label,
                    original=ent.text,
                    detector=f"{self.name}:{self._model_name}",
                )
            )
        return spans
