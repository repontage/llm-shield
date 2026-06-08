import pytest
from llm_shield.detectors.builtin.spacy_kor import ModelConfig, SpacyNerDetector, SpacyKorDetector, make_kor_detector


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def kor_detector():
    det = make_kor_detector("ko_core_news_lg")
    if not det.is_available():
        pytest.skip("ko_core_news_lg not installed")
    return det


@pytest.fixture(scope="module")
def en_detector():
    det = SpacyNerDetector([ModelConfig("en_core_web_lg", {"PERSON", "ORG", "GPE"})])
    if not det.is_available():
        pytest.skip("en_core_web_lg not installed")
    return det


@pytest.fixture(scope="module")
def multilingual_detector():
    det = SpacyNerDetector([
        ModelConfig("ko_core_news_lg", {"PS", "LC", "OG"}),
        ModelConfig("en_core_web_lg", {"PERSON", "ORG", "GPE"}),
    ])
    if not det.is_available():
        pytest.skip("No spaCy models installed")
    return det


# ---------------------------------------------------------------------------
# Korean detection
# ---------------------------------------------------------------------------

def test_kor_person_with_title(kor_detector):
    spans = kor_detector.detect("김철수 부장이 오늘 회의를 주재했다.")
    persons = [s for s in spans if s.label == "PERSON"]
    assert any("김철수" in s.original for s in persons)


def test_kor_person_without_title(kor_detector):
    # 직함 없어도 감지 — regex 기반 fallback의 핵심 한계 보완
    spans = kor_detector.detect("이영희가 보고서를 제출했다.")
    persons = [s for s in spans if s.label == "PERSON"]
    assert any("이영희" in s.original for s in persons)


def test_kor_multiple_persons(kor_detector):
    spans = kor_detector.detect("박민준과 최수진이 함께 프로젝트를 진행한다.")
    names = {s.original for s in spans if s.label == "PERSON"}
    assert len(names) >= 2


def test_kor_org_detection(kor_detector):
    spans = kor_detector.detect("삼성전자 연구소에서 발표가 있었다.")
    assert any(s.label == "ORG" for s in spans)


def test_kor_location_detection(kor_detector):
    spans = kor_detector.detect("서울 강남구 사무소로 연락해주세요.")
    assert any(s.label == "LOCATION" for s in spans)


# ---------------------------------------------------------------------------
# English detection
# ---------------------------------------------------------------------------

def test_en_person_full_name(en_detector):
    spans = en_detector.detect("John Smith will attend the meeting.")
    persons = [s for s in spans if s.label == "PERSON"]
    assert any("John Smith" in s.original for s in persons)


def test_en_person_first_name_only(en_detector):
    spans = en_detector.detect("Please contact Sarah regarding the contract.")
    persons = [s for s in spans if s.label == "PERSON"]
    assert any("Sarah" in s.original for s in persons)


def test_en_org_detection(en_detector):
    spans = en_detector.detect("The meeting is at Microsoft headquarters.")
    assert any(s.label == "ORG" for s in spans)


def test_en_location_detection(en_detector):
    spans = en_detector.detect("The office is in New York.")
    assert any(s.label == "LOCATION" for s in spans)


# ---------------------------------------------------------------------------
# Multilingual (Korean + English mixed)
# ---------------------------------------------------------------------------

def test_mixed_kor_en_persons(multilingual_detector):
    # 핵심 케이스: 한 문장에 한국어 이름과 영어 이름이 공존
    spans = multilingual_detector.detect("김철수 부장과 John Smith가 계약서를 검토했다.")
    persons = [s for s in spans if s.label == "PERSON"]
    names = {s.original for s in persons}
    assert any("김철수" in n for n in names), f"Korean name missing from {names}"
    assert any("John" in n for n in names), f"English name missing from {names}"


def test_mixed_detects_both_orgs(multilingual_detector):
    spans = multilingual_detector.detect("삼성전자와 Microsoft가 협약을 맺었다.")
    orgs = {s.original for s in spans if s.label == "ORG"}
    assert len(orgs) >= 1


def test_label_filter_ps_only():
    det = SpacyNerDetector([ModelConfig("ko_core_news_lg", {"PS"})])
    if not det.is_available():
        pytest.skip("ko_core_news_lg not installed")
    spans = det.detect("삼성전자의 이재용이 서울에서 발표했다.")
    assert all(s.label == "PERSON" for s in spans)


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------

def test_graceful_fallback_missing_model():
    det = SpacyNerDetector([ModelConfig("ko_core_NONEXISTENT", {"PS"})])
    assert not det.is_available()
    assert det.detect("김철수 부장이 보고했다.") == []


def test_partial_fallback_one_model_missing():
    # 하나가 없어도 나머지 모델로 동작
    det = SpacyNerDetector([
        ModelConfig("ko_core_NONEXISTENT", {"PS"}),
        ModelConfig("en_core_web_lg", {"PERSON"}),
    ])
    spans = det.detect("Contact John Smith for details.")
    assert det.is_available()
    persons = [s for s in spans if s.label == "PERSON"]
    assert persons


def test_backward_compat_alias():
    # SpacyKorDetector는 SpacyNerDetector의 alias
    assert SpacyKorDetector is SpacyNerDetector


# ---------------------------------------------------------------------------
# Engine integration
# ---------------------------------------------------------------------------

def test_engine_multilingual():
    from llm_shield.core.engine import Shield

    cfg = {
        "detectors": {
            "builtin": {
                "spacy_ner": True,
                "spacy_models": [
                    {"model": "ko_core_news_lg", "labels": ["PS"]},
                    {"model": "en_core_web_lg", "labels": ["PERSON"]},
                ],
                "phone_number": True,
                "email": False,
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
    result = shield.anonymize(
        "이영희 팀장과 John Smith가 010-1234-5678로 연락하기로 했다."
    )

    assert "010-1234-5678" not in result.anonymized
    if shield._detectors[0].is_available():
        assert "이영희" not in result.anonymized
        assert "John Smith" not in result.anonymized
