from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import Span


class KeywordDetector(BaseDetector):
    """Exact-match keyword detection from config/rules.yaml."""

    name = "config.keywords"

    def __init__(self, rules: list[dict]):
        # Sort longest-first so longer phrases match before substrings
        self._entries: list[tuple[str, str]] = sorted(
            [
                (word, rule["label"])
                for rule in rules
                for word in rule.get("words", [])
            ],
            key=lambda x: -len(x[0]),
        )

    def detect(self, text: str) -> list[Span]:
        spans: list[Span] = []
        for word, label in self._entries:
            start = 0
            while True:
                idx = text.find(word, start)
                if idx == -1:
                    break
                spans.append(
                    Span(
                        start=idx,
                        end=idx + len(word),
                        label=label,
                        original=word,
                        detector=self.name,
                    )
                )
                start = idx + 1
        return spans
