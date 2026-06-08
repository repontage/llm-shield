import regex

from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import Span


class RegexDetector(BaseDetector):
    """Handles all regex rules defined in config/rules.yaml."""

    name = "config.regex"

    def __init__(self, rules: list[dict]):
        self._rules = [
            (r["name"], regex.compile(r["pattern"]), r["label"])
            for r in rules
        ]

    def detect(self, text: str) -> list[Span]:
        spans: list[Span] = []
        for rule_name, pat, label in self._rules:
            for m in pat.finditer(text):
                spans.append(
                    Span(
                        start=m.start(),
                        end=m.end(),
                        label=label,
                        original=m.group(),
                        detector=f"regex.{rule_name}",
                    )
                )
        return spans
