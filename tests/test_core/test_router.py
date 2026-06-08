import pytest
from llm_shield.core.models import RouterConfig, Span
from llm_shield.core.router import Router


def make_span(label: str) -> Span:
    return Span(0, 1, label, "x", "test")


@pytest.fixture
def router():
    cfg = RouterConfig(
        enabled=True,
        ollama_url="http://localhost:11434",
        ollama_model="llama3.2",
        threshold=5.0,
    )
    return Router(cfg)


def test_no_spans_routes_upstream(router):
    d = router.decide([])
    assert d.target == "upstream"
    assert d.score == 0.0


def test_low_score_routes_upstream(router):
    spans = [make_span("EMAIL")]          # weight 2.0 < threshold 5.0
    d = router.decide(spans)
    assert d.target == "upstream"
    assert d.score == pytest.approx(2.0)


def test_high_score_routes_ollama(router):
    spans = [make_span("RRN")]            # weight 10.0 ≥ threshold 5.0
    d = router.decide(spans)
    assert d.target == "ollama"
    assert d.score == pytest.approx(10.0)


def test_cumulative_score(router):
    spans = [make_span("PERSON"), make_span("PHONE")]  # 3 + 3 = 6 ≥ 5
    d = router.decide(spans)
    assert d.target == "ollama"
    assert d.score == pytest.approx(6.0)


def test_disabled_router_always_upstream():
    cfg = RouterConfig(enabled=False, threshold=1.0)
    r = Router(cfg)
    d = r.decide([make_span("RRN")])
    assert d.target == "upstream"


def test_resolve_url_upstream(router):
    from llm_shield.core.router import RoutingDecision
    d = RoutingDecision("upstream", 0.0, "")
    assert router.resolve_url(d, "https://api.openai.com") == "https://api.openai.com"


def test_resolve_url_ollama(router):
    from llm_shield.core.router import RoutingDecision
    d = RoutingDecision("ollama", 10.0, "")
    assert router.resolve_url(d, "https://api.openai.com") == "http://localhost:11434"


def test_model_override_for_ollama(router):
    from llm_shield.core.router import RoutingDecision
    body = {"model": "gpt-4o", "messages": []}
    d = RoutingDecision("ollama", 10.0, "")
    router.maybe_override_model(body, d)
    assert body["model"] == "llama3.2"


def test_no_model_override_for_upstream(router):
    from llm_shield.core.router import RoutingDecision
    body = {"model": "gpt-4o", "messages": []}
    d = RoutingDecision("upstream", 0.0, "")
    router.maybe_override_model(body, d)
    assert body["model"] == "gpt-4o"


def test_custom_label_weights():
    cfg = RouterConfig(
        enabled=True,
        threshold=5.0,
        label_weights={"EMAIL": 10.0},  # override default 2.0
    )
    r = Router(cfg)
    spans = [make_span("EMAIL")]
    d = r.decide(spans)
    assert d.target == "ollama"
    assert d.score == pytest.approx(10.0)


def test_stats_integration():
    from llm_shield.core.stats import StatsCollector
    from llm_shield.core.models import Span

    stats = StatsCollector()
    spans = [
        Span(0, 5, "PERSON", "홍길동", "test"),
        Span(6, 20, "EMAIL", "test@corp.com", "test"),
    ]
    stats.record(spans, "ollama", score=5.0)
    stats.record([], "upstream", score=0.0)

    s = stats.summary()
    assert s["total_requests"] == 2
    assert s["total_spans"] == 2
    assert s["ollama_count"] == 1
    assert s["upstream_count"] == 1
    assert s["label_counts"]["PERSON"] == 1
    assert s["label_counts"]["EMAIL"] == 1
    assert len(s["recent"]) == 2
