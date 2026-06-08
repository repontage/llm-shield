import json
import pytest
from fastapi.testclient import TestClient

from llm_shield.core.engine import Shield
from llm_shield.adapters.proxy.server import app, init

CONFIG = {
    "detectors": {
        "builtin": {"email": True, "phone_number": True, "person_name": False,
                    "korean_rrn": False, "ip_address": False, "api_key": False},
        "regex": [{"name": "project_code", "pattern": r"PRJ-[A-Z]{2,5}-\d{3,6}", "label": "PROJECT"}],
        "keywords": [],
        "plugins": [],
    },
    "token_format": "__{label}_{index}__",
    "audit": {"enabled": False},
}


@pytest.fixture(autouse=True)
def setup_proxy(httpx_mock):
    shield = Shield.from_dict(CONFIG)
    init(shield, upstream="https://api.openai.com")


def test_messages_anonymized_before_upstream(httpx_mock):
    httpx_mock.add_response(
        url="https://api.openai.com/v1/chat/completions",
        json={
            "choices": [{"message": {"role": "assistant", "content": "Noted: __EMAIL_1__ will be contacted"}}],
        },
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Email user@corp.com about PRJ-HR-001"}]},
            headers={"Authorization": "Bearer test-key"},
        )

    assert response.status_code == 200
    # Verify original values restored in final response
    content = response.json()["choices"][0]["message"]["content"]
    assert "user@corp.com" in content
    assert "__EMAIL_1__" not in content

    # Verify upstream received anonymized version
    upstream_request = httpx_mock.get_requests()[0]
    upstream_body = json.loads(upstream_request.content)
    assert "__EMAIL_1__" in upstream_body["messages"][0]["content"]
    assert "user@corp.com" not in upstream_body["messages"][0]["content"]
