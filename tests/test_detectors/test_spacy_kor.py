import pytest
from llm_shield.detectors.builtin.spacy_kor import SpacyKorDetector


@pytest.fixture(scope="module")
def detector():
    det = SpacyKorDetector(model_name="ko_core_news_lg", labels={"PS", "LC", "OG"})
    if not det.is_available():
        pytest.skip("ko_core_news_lg not installed")
    return det


def test_person_name_with_title(detector):
    spans = detector.detect("김철수 부장이 오늘 회의를 주재했다.")
    persons = [s for s in spans if s.label == "PERSON"]
    assert any("김철수" in s.original for s in persons)


def test_person_name_without_title(detector):
    # spaCy가 직함 없이도 인물 감지 — regex 기반 감지기의 핵심 한계를 보완
    spans = detector.detect("이영희가 보고서를 제출했다.")
    persons = [s for s in spans if s.label == "PERSON"]
    assert any("이영희" in s.original for s in persons)


def test_multiple_persons(detector):
    spans = detector.detect("박민준과 최수진이 함께 프로젝트를 진행한다.")
    persons = [s for s in spans if s.label == "PERSON"]
    names = {s.original for s in persons}
    assert len(names) >= 2


def test_org_detection(detector):
    spans = detector.detect("삼성전자 연구소에서 발표가 있었다.")
    orgs = [s for s in spans if s.label == "ORG"]
    assert orgs, "기관명이 감지되어야 함"


def test_location_detection(detector):
    spans = detector.detect("서울 강남구 사무소로 연락해주세요.")
    locs = [s for s in spans if s.label == "LOCATION"]
    assert locs, "지명이 감지되어야 함"


def test_no_entities_in_plain_text(detector):
    spans = detector.detect("오늘 날씨가 맑고 기온이 적당합니다.")
    # 일반 문장에서 인물/기관/장소 없음
    persons = [s for s in spans if s.label == "PERSON"]
    assert not persons


def test_label_filter(detector):
    # PS만 요청하면 OG, LC는 나오지 않아야 함
    det_ps_only = SpacyKorDetector(model_name="ko_core_news_lg", labels={"PS"})
    if not det_ps_only.is_available():
        pytest.skip("ko_core_news_lg not installed")
    spans = det_ps_only.detect("삼성전자의 이재용이 서울에서 발표했다.")
    assert all(s.label == "PERSON" for s in spans)


def test_graceful_fallback_missing_model():
    det = SpacyKorDetector(model_name="ko_core_news_NONEXISTENT")
    assert not det.is_available()
    # 감지 결과 없이 빈 리스트 반환 (예외 아님)
    assert det.detect("김철수 부장이 보고했다.") == []


def test_engine_integration_with_spacy():
    from llm_shield.core.engine import Shield

    cfg = {
        "detectors": {
            "builtin": {
                "spacy_ner": True,
                "spacy_model": "ko_core_news_lg",
                "spacy_labels": ["PS"],
                "phone_number": True,
                "email": True,
                "person_name": True,
                "korean_rrn": False,
                "ip_address": False,
                "api_key": False,
            },
            "regex": [],
            "keywords": [],
            "plugins": [],
        },
        "token_format": "__{label}_{index}__",
        "audit": {"enabled": False},
    }

    shield = Shield.from_dict(cfg)
    result = shield.anonymize("이영희가 010-1234-5678로 연락해달라고 했다.")

    # 전화번호 마스킹 확인
    assert "010-1234-5678" not in result.anonymized
    assert "__PHONE_1__" in result.anonymized

    # spaCy가 있으면 이름도 마스킹
    spacy_active = any(d.name == "builtin.spacy_kor" for d in shield._detectors)
    if spacy_active:
        assert "이영희" not in result.anonymized
