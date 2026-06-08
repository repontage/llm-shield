import regex

from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import Span

# Korean & international PII patterns
_PATTERNS: dict[str, str] = {
    "phone_number": (
        r"(?<!\d)"
        r"(?:010|011|016|017|018|019|02|0[3-9]\d)"  # Korean mobile/landline
        r"[-.\s]?\d{3,4}[-.\s]?\d{4}"
        r"(?!\d)"
    ),
    "email": r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    "korean_rrn": r"\b\d{6}[-\s]?[1-4]\d{6}\b",   # 주민등록번호
    "person_name": (
        # Korean 2-4 char names (family name + given name)
        r"(?<![가-힣])[가-힣]{2,4}(?=\s*(?:씨|님|부장|과장|대리|팀장|사원|이사|차장|본부장|상무|전무|대표|원장|교수|박사|선생))"
    ),
}

_LABEL_MAP: dict[str, str] = {
    "phone_number": "PHONE",
    "email": "EMAIL",
    "korean_rrn": "RRN",
    "person_name": "PERSON",
}


class PiiDetector(BaseDetector):
    name = "builtin.pii"

    def __init__(self, enabled: dict[str, bool]):
        self._compiled = {
            key: regex.compile(pattern)
            for key, pattern in _PATTERNS.items()
            if enabled.get(key, True)
        }

    def detect(self, text: str) -> list[Span]:
        spans: list[Span] = []
        for key, pat in self._compiled.items():
            for m in pat.finditer(text):
                spans.append(
                    Span(
                        start=m.start(),
                        end=m.end(),
                        label=_LABEL_MAP[key],
                        original=m.group(),
                        detector=self.name,
                    )
                )
        return spans
