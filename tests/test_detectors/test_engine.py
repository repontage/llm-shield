import pytest
from llm_shield.core.engine import Shield


CONFIG = {
    "detectors": {
        "builtin": {
            "person_name": True,
            "phone_number": True,
            "email": True,
            "korean_rrn": False,
            "ip_address": True,
            "api_key": True,
        },
        "regex": [
            {"name": "project_code", "pattern": r"PRJ-[A-Z]{2,5}-\d{3,6}", "label": "PROJECT"},
        ],
        "keywords": [
            {"label": "PROJECT", "words": ["프로젝트 알파"]},
        ],
        "plugins": [],
    },
    "token_format": "__{label}_{index}__",
    "audit": {"enabled": False},
}


@pytest.fixture
def shield():
    return Shield.from_dict(CONFIG)


def test_email_detection(shield):
    result = shield.anonymize("문의는 test@example.com으로 보내주세요")
    assert "__EMAIL_1__" in result.anonymized
    assert "test@example.com" not in result.anonymized
    assert result.mapping["__EMAIL_1__"] == "test@example.com"


def test_phone_detection(shield):
    result = shield.anonymize("연락처: 010-1234-5678")
    assert "__PHONE_1__" in result.anonymized
    assert "010-1234-5678" not in result.anonymized


def test_regex_rule(shield):
    result = shield.anonymize("담당 프로젝트는 PRJ-HR-0042입니다")
    assert "__PROJECT_1__" in result.anonymized
    assert "PRJ-HR-0042" not in result.anonymized


def test_keyword_rule(shield):
    result = shield.anonymize("프로젝트 알파 일정을 확인하세요")
    assert "__PROJECT_1__" in result.anonymized
    assert "프로젝트 알파" not in result.anonymized


def test_deanonymize_round_trip(shield):
    original = "010-9876-5432로 연락하면 됩니다"
    result = shield.anonymize(original)
    restored = result.deanonymize(result.anonymized)
    assert restored == original


def test_same_value_same_token(shield):
    result = shield.anonymize("test@corp.com에게 test@corp.com 주소로 회신")
    assert result.anonymized.count("__EMAIL_1__") == 2
    assert len(result.mapping) == 1


def test_ip_detection(shield):
    result = shield.anonymize("서버 192.168.1.100에 접속하세요")
    assert "192.168.1.100" not in result.anonymized
    assert "__IP_ADDRESS_1__" in result.anonymized


def test_no_sensitive_data(shield):
    text = "일반적인 업무 요청입니다"
    result = shield.anonymize(text)
    assert result.anonymized == text
    assert result.mapping == {}


def test_overlapping_spans(shield):
    # Should not crash or duplicate tokens when patterns overlap
    result = shield.anonymize("api_key=sk-abc123def456ghi789jkl")
    assert result.anonymized  # just verify it completes
