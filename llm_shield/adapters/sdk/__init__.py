# SDK adapter is just the core Shield class — re-export for discoverability.
from llm_shield.core.engine import Shield
from llm_shield.core.models import AnonymizeResult, Span

__all__ = ["Shield", "AnonymizeResult", "Span"]
