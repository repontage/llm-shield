from __future__ import annotations

from dataclasses import dataclass

from llm_shield.core.models import RouterConfig, Span

# Default sensitivity weights per label
_DEFAULT_WEIGHTS: dict[str, float] = {
    "RRN": 10.0,       # 주민등록번호 — 최고 민감
    "API_KEY": 8.0,
    "JWT": 8.0,
    "PERSON": 3.0,
    "PHONE": 3.0,
    "EMAIL": 2.0,
    "ORG": 1.0,
    "LOCATION": 1.0,
    "PROJECT": 1.0,
    "IP_ADDRESS": 1.0,
    "EMPLOYEE_ID": 4.0,
    "ASSET": 2.0,
    "DATE": 0.0,
    "TIME": 0.0,
    "QUANTITY": 0.0,
}


@dataclass
class RoutingDecision:
    target: str      # "upstream" | "ollama"
    score: float
    reason: str


class Router:
    """
    Computes a sensitivity score from detected spans and routes
    high-sensitivity requests to a local Ollama instance instead of
    the external LLM.

    Score = Σ weight(label) for each detected span.
    If score ≥ threshold → Ollama, else → upstream.
    """

    def __init__(self, config: RouterConfig):
        self._config = config
        self._weights: dict[str, float] = {**_DEFAULT_WEIGHTS, **config.label_weights}

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    def decide(self, spans: list[Span]) -> RoutingDecision:
        if not self._config.enabled:
            return RoutingDecision("upstream", 0.0, "routing disabled")

        score = sum(self._weights.get(s.label, 1.0) for s in spans)

        if score >= self._config.threshold:
            return RoutingDecision(
                "ollama",
                score,
                f"score {score:.1f} ≥ threshold {self._config.threshold}",
            )
        return RoutingDecision(
            "upstream",
            score,
            f"score {score:.1f} < threshold {self._config.threshold}",
        )

    def resolve_url(self, decision: RoutingDecision, default_upstream: str) -> str:
        if decision.target == "ollama":
            return self._config.ollama_url.rstrip("/")
        return default_upstream.rstrip("/")

    def maybe_override_model(self, body: dict, decision: RoutingDecision) -> None:
        """If routing to Ollama and a model is configured, override body['model']."""
        if decision.target == "ollama" and self._config.ollama_model:
            body["model"] = self._config.ollama_model
