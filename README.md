# llm-shield

**기업 환경에서 LLM을 안전하게 사용하기 위한 프라이버시 보호 프록시**

외부 LLM API로 요청을 보내기 전, 민감한 데이터를 로컬에서 익명화하고 응답 수신 후 원본으로 복원합니다.
민감도가 높은 요청은 외부로 전송하지 않고 로컬 Ollama로 자동 라우팅합니다.

```
앱/사용자
    │  "김철수 부장 010-1234-5678 PRJ-HR-001"
    ▼
[llm-shield]  ← 데이터는 여기에 머뭄
    │  익명화: "__PERSON_1__ 부장 __PHONE_1__ __PROJECT_1__"
    │  민감도 점수 계산 → 높으면 Ollama, 낮으면 외부 LLM
    ▼
[Ollama / 외부 LLM API]
    │  "__PERSON_1__ 부장님께 __PROJECT_1__ 접근 권한을 부여하세요"
    ▼
[llm-shield]  ← 역복원
    │  "김철수 부장님께 PRJ-HR-001 접근 권한을 부여하세요"
    ▼
앱/사용자
```

---

## 주요 기능

- **4가지 사용 형태** — Proxy 서버, Python SDK, CLI, ASGI 미들웨어
- **다국어 NER** — 한국어(`ko_core_news_lg`) + 영어(`en_core_web_lg`) 혼합 문서 지원
- **2단계 커스터마이징** — YAML 설정(코딩 불필요) 또는 Python 플러그인
- **온프레미스 라우팅** — 민감도 점수가 임계값 초과 시 Ollama로 자동 전환
- **웹 대시보드** — 마스킹 현황 실시간 시각화
- **안전한 폴백** — spaCy 미설치 시 regex 기반 감지로 자동 전환

---

## 설치

```bash
git clone https://github.com/repontage/llm-shield.git
cd llm-shield
python -m venv .venv && source .venv/bin/activate

# 기본 설치
pip install -e ".[proxy,cli]"

# spaCy 한국어/영어 NER 사용 시 (권장)
pip install -e ".[all]"
python -m spacy download ko_core_news_lg
python -m spacy download en_core_web_lg

# 개발 환경
pip install -e ".[all,dev]"
```

---

## 빠른 시작

### Proxy 서버 (가장 간단)

기존 코드를 수정하지 않고 OpenAI API URL만 바꿉니다.

```bash
llm-shield proxy --port 8080 --upstream https://api.openai.com
```

```python
from openai import OpenAI

# base_url만 변경 — 나머지 코드는 그대로
client = OpenAI(base_url="http://localhost:8080/v1")

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "김철수 부장 010-1234-5678에게 연락해줘"}],
)
# llm-shield가 자동으로 익명화 → LLM 호출 → 역복원
print(response.choices[0].message.content)
```

대시보드: **http://localhost:8080/dashboard/**

---

### Python SDK

```python
from llm_shield import Shield

shield = Shield.from_config("config/rules.yaml")

result = shield.anonymize("김철수 부장과 John Smith가 PRJ-HR-001 검토 중")
print(result.anonymized)
# → "__PERSON_1__ 부장과 __PERSON_2__가 __PROJECT_1__ 검토 중"

llm_response = call_llm(result.anonymized)          # 익명화된 텍스트로 LLM 호출
restored = result.deanonymize(llm_response)          # 원본 복원
```

---

### CLI

```bash
# 민감 데이터 감지 확인
echo "홍길동 부장 hong@corp.com 010-9876-5432" | llm-shield check

# 익명화 후 파이프
cat document.txt | llm-shield sanitize > anonymized.txt

# 토큰 매핑도 출력
cat report.txt | llm-shield sanitize --show-mapping
```

---

### ASGI 미들웨어 (FastAPI / Django)

```python
from fastapi import FastAPI
from llm_shield.adapters.middleware.starlette import LLMShieldMiddleware

app = FastAPI()
app.add_middleware(LLMShieldMiddleware, config="config/rules.yaml")
```

---

## 커스터마이징

### 레벨 1 — YAML 설정 (코딩 불필요)

`config/rules.yaml`을 수정합니다.

```yaml
detectors:
  builtin:
    spacy_ner: true
    spacy_models:
      - model: ko_core_news_lg
        labels: [PS, LC, OG]        # 한국어: 인물, 장소, 기관
      - model: en_core_web_lg
        labels: [PERSON, ORG, GPE]  # 영어: 인물, 기관, 지명
    phone_number: true
    email: true
    korean_rrn: true
    api_key: true
    ip_address: true

  # 사내 코드 패턴 (정규식)
  regex:
    - name: project_code
      pattern: "PRJ-[A-Z]{2,5}-\\d{3,6}"
      label: PROJECT
    - name: employee_id
      pattern: "EMP-\\d{6}"
      label: EMPLOYEE_ID

  # 사내 키워드 (완전 일치)
  keywords:
    - label: PROJECT
      words: ["프로젝트 알파", "Project Phoenix"]
```

### 레벨 2 — Python 플러그인

`llm_shield/detectors/custom/my_company.py` 생성:

```python
from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import Span

class MyCompanyDetector(BaseDetector):
    name = "custom.my_company"

    def detect(self, text: str) -> list[Span]:
        # DB 조회, ML 모델, 복잡한 규칙 등 자유롭게 구현
        ...
```

`config/rules.yaml`에 등록:

```yaml
detectors:
  plugins:
    - module: llm_shield.detectors.custom.my_company
      class: MyCompanyDetector
```

---

## 온프레미스 라우팅

민감도 점수가 임계값 이상이면 외부 LLM 대신 로컬 Ollama로 자동 전환합니다.

```yaml
routing:
  enabled: true
  ollama_url: http://localhost:11434
  ollama_model: llama3.2
  threshold: 5.0        # 이 점수 이상이면 Ollama로
  label_weights:
    RRN: 10             # 주민등록번호 하나 → 즉시 Ollama
    API_KEY: 8
    PERSON: 3
    PHONE: 3
    EMAIL: 2
```

| 예시 입력 | 점수 | 라우팅 |
|---------|------|--------|
| 일반 업무 메모 | 0 | 외부 LLM |
| 이름 + 이메일 | 5 | Ollama |
| 주민등록번호 포함 | 10 | Ollama |

Ollama 설치: https://ollama.com → `ollama pull llama3.2`

---

## 대시보드

프록시 실행 중 **http://localhost:8080/dashboard/** 접속

- 총 요청 수 / 마스킹 항목 수 / Ollama 라우팅 비율
- 레이블별 감지 횟수 차트 (PERSON, EMAIL, PHONE 등)
- Upstream vs Ollama 라우팅 비율
- 최근 요청 테이블 (민감도 점수, 라우팅 결과 포함)
- 3초마다 자동 갱신

---

## 프로젝트 구조

```
llm_shield/
  core/
    engine.py          # Shield 클래스 — 감지·익명화·역복원 파이프라인
    router.py          # 민감도 점수 계산 + Ollama 라우팅 결정
    stats.py           # 요청 통계 수집 (인메모리)
    models.py          # 공통 데이터 타입
    base_detector.py   # 플러그인 인터페이스
  detectors/
    builtin/
      pii.py           # 이름·전화·이메일·주민번호 (regex)
      secrets.py       # API키·IP·JWT (regex)
      spacy_kor.py     # 한국어/영어 NER (spaCy 다중 모델)
    regex_detector.py  # YAML regex 규칙
    keyword_detector.py# YAML 키워드 규칙
    custom/            # 회사별 플러그인 위치
  adapters/
    proxy/server.py    # OpenAI 호환 HTTP 프록시
    middleware/        # FastAPI/Starlette ASGI 미들웨어
    cli/main.py        # CLI (sanitize / check / proxy)
    sdk/               # Python 라이브러리 진입점
    dashboard/         # 웹 대시보드 (FastAPI + Chart.js)
config/
  rules.yaml           # 회사가 커스터마이징하는 단일 설정 파일
```

---

## 테스트

```bash
pytest tests/ -v
```

---

## 라이선스

MIT
