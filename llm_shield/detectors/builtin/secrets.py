import regex

from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import Span

_PATTERNS: dict[str, tuple[str, str]] = {
    "api_key": (
        r"(?i)(?:api[_\-]?key|token|secret|password|passwd|pwd)\s*[=:]\s*['\"]?([A-Za-z0-9+/\-_]{16,})['\"]?",
        "API_KEY",
    ),
    "ip_address": (
        # \b fails before Korean chars (Unicode letters are \w), use digit-only lookarounds
        r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)(?!\d)",
        "IP_ADDRESS",
    ),
    "jwt": (
        r"\beyJ[A-Za-z0-9+/\-_]+\.[A-Za-z0-9+/\-_]+\.[A-Za-z0-9+/\-_]+\b",
        "JWT",
    ),
}


class SecretsDetector(BaseDetector):
    name = "builtin.secrets"

    def __init__(self, enabled: dict[str, bool]):
        self._compiled = [
            (regex.compile(pattern), label)
            for key, (pattern, label) in _PATTERNS.items()
            if enabled.get(key, True)
        ]

    def detect(self, text: str) -> list[Span]:
        spans: list[Span] = []
        for pat, label in self._compiled:
            for m in pat.finditer(text):
                # For key=value patterns, mask only the value (group 1 if present)
                value_group = 1 if m.lastindex and m.lastindex >= 1 else 0
                try:
                    start, end = m.span(value_group)
                    original = m.group(value_group)
                except IndexError:
                    start, end = m.span()
                    original = m.group()
                spans.append(
                    Span(start=start, end=end, label=label, original=original, detector=self.name)
                )
        return spans
