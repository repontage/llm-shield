"""
Example custom plugin detector.

Copy this file, rename the class, and register it in config/rules.yaml:

  plugins:
    - module: llm_shield.detectors.custom.example
      class: ExampleDetector
"""

from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import Span


class ExampleDetector(BaseDetector):
    """
    Detects fictional internal asset codes like ASSET-12345.
    Replace the logic here with anything your company needs —
    database lookups, ML models, rule engines, etc.
    """

    name = "custom.example"

    def detect(self, text: str) -> list[Span]:
        import regex

        spans = []
        for m in regex.finditer(r"\bASSET-\d{5}\b", text):
            spans.append(
                Span(
                    start=m.start(),
                    end=m.end(),
                    label="ASSET",
                    original=m.group(),
                    detector=self.name,
                )
            )
        return spans
