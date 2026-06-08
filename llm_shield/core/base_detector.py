from abc import ABC, abstractmethod
from llm_shield.core.models import Span


class BaseDetector(ABC):
    """All detectors — builtin, regex, keyword, plugin — implement this interface."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def detect(self, text: str) -> list[Span]: ...
