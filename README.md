# llm-shield

**A privacy-preserving LLM proxy for enterprise environments**

Anonymizes sensitive data locally before sending requests to external LLM APIs, then restores the original values from the response. High-sensitivity requests are automatically routed to a local Ollama instance instead of leaving your network.

```
App / User
    │  "John Smith called 010-1234-5678 about PRJ-HR-001"
    ▼
[llm-shield]  ← data never leaves this boundary
    │  anonymize: "__PERSON_1__ called __PHONE_1__ about __PROJECT_1__"
    │  score sensitivity → high? route to Ollama : route to external LLM
    ▼
[Ollama / External LLM API]
    │  "Grant __PERSON_1__ access to __PROJECT_1__"
    ▼
[llm-shield]  ← restore original values
    │  "Grant John Smith access to PRJ-HR-001"
    ▼
App / User
```

---

## Features

- **4 integration modes** — Proxy server, Python SDK, CLI, ASGI middleware
- **Multilingual NER** — Korean (`ko_core_news_lg`) + English (`en_core_web_lg`) mixed documents
- **2-level customization** — YAML config (no code) or Python plugins
- **On-premises routing** — automatically switches to Ollama when sensitivity score exceeds threshold
- **Live dashboard** — real-time visualization of masking activity
- **Graceful fallback** — regex-based detection continues if spaCy is not installed

---

## Installation

```bash
git clone https://github.com/repontage/llm-shield.git
cd llm-shield
python -m venv .venv && source .venv/bin/activate

# Minimal install
pip install -e ".[proxy,cli]"

# With spaCy NER (recommended)
pip install -e ".[all]"
python -m spacy download ko_core_news_lg
python -m spacy download en_core_web_lg

# Development
pip install -e ".[all,dev]"
```

---

## Quick Start

### Proxy server (zero code changes)

Just change the `base_url` — everything else stays the same.

```bash
llm-shield proxy --port 8080 --upstream https://api.openai.com
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1")  # only this changes

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Contact John Smith at john@corp.com about PRJ-HR-001"}],
)
# llm-shield anonymizes → calls LLM → restores values transparently
print(response.choices[0].message.content)
```

Dashboard available at **http://localhost:8080/dashboard/**

---

### Python SDK

```python
from llm_shield import Shield

shield = Shield.from_config("config/rules.yaml")

result = shield.anonymize("John Smith and Jane Doe are reviewing PRJ-HR-001")
print(result.anonymized)
# → "__PERSON_1__ and __PERSON_2__ are reviewing __PROJECT_1__"

llm_response = call_llm(result.anonymized)   # call LLM with anonymized text
restored = result.deanonymize(llm_response)  # restore original values
```

---

### CLI

```bash
# Inspect what would be detected
echo "Jane Doe  jane@corp.com  +1-555-1234" | llm-shield check

# Anonymize a file
cat document.txt | llm-shield sanitize > anonymized.txt

# Show the token mapping
cat report.txt | llm-shield sanitize --show-mapping
```

---

### ASGI Middleware (FastAPI / Django)

```python
from fastapi import FastAPI
from llm_shield.adapters.middleware.starlette import LLMShieldMiddleware

app = FastAPI()
app.add_middleware(LLMShieldMiddleware, config="config/rules.yaml")
```

---

## Customization

### Level 1 — YAML config (no coding required)

Edit `config/rules.yaml`:

```yaml
detectors:
  builtin:
    spacy_ner: true
    spacy_models:
      - model: ko_core_news_lg
        labels: [PS, LC, OG]        # Korean: person, location, org
      - model: en_core_web_lg
        labels: [PERSON, ORG, GPE]  # English: person, org, geopolitical
    phone_number: true
    email: true
    api_key: true
    ip_address: true

  # Company-specific patterns (regex)
  regex:
    - name: project_code
      pattern: "PRJ-[A-Z]{2,5}-\\d{3,6}"
      label: PROJECT
    - name: employee_id
      pattern: "EMP-\\d{6}"
      label: EMPLOYEE_ID

  # Exact-match keywords
  keywords:
    - label: PROJECT
      words: ["Project Phoenix", "Operation Nightfall"]
```

### Level 2 — Python plugin

Create `llm_shield/detectors/custom/my_company.py`:

```python
from llm_shield.core.base_detector import BaseDetector
from llm_shield.core.models import Span

class MyCompanyDetector(BaseDetector):
    name = "custom.my_company"

    def detect(self, text: str) -> list[Span]:
        # DB lookups, ML models, complex rules — anything goes
        ...
```

Register it in `config/rules.yaml`:

```yaml
detectors:
  plugins:
    - module: llm_shield.detectors.custom.my_company
      class: MyCompanyDetector
```

---

## On-premises Routing

When the sensitivity score of a request meets or exceeds the configured threshold, llm-shield routes it to a local Ollama instance instead of the external LLM.

```yaml
routing:
  enabled: true
  ollama_url: http://localhost:11434
  ollama_model: llama3.2
  threshold: 5.0
  label_weights:
    SSN: 10         # triggers Ollama on its own
    API_KEY: 8
    PERSON: 3
    PHONE: 3
    EMAIL: 2
```

| Example input | Score | Routed to |
|---|---|---|
| General work memo | 0 | External LLM |
| Name + email address | 5 | Ollama |
| Contains SSN / credentials | 10 | Ollama |

Install Ollama: https://ollama.com → `ollama pull llama3.2`

---

## Dashboard

Open **http://localhost:8080/dashboard/** while the proxy is running.

- Total requests / masked spans / Ollama routing ratio
- Label distribution chart (PERSON, EMAIL, PHONE, …)
- Upstream vs Ollama routing donut chart
- Recent requests table with sensitivity score and routing decision
- Auto-refreshes every 3 seconds

---

## Project Structure

```
llm_shield/
  core/
    engine.py          # Shield class — detect · anonymize · restore pipeline
    router.py          # Sensitivity scoring + Ollama routing decision
    stats.py           # In-memory request statistics
    models.py          # Shared data types
    base_detector.py   # Plugin interface
  detectors/
    builtin/
      pii.py           # Name · phone · email · SSN (regex)
      secrets.py       # API keys · IP · JWT (regex)
      spacy_kor.py     # Korean/English NER (multi-model spaCy)
    regex_detector.py  # YAML regex rules
    keyword_detector.py# YAML keyword rules
    custom/            # Drop your company plugins here
  adapters/
    proxy/server.py    # OpenAI-compatible HTTP proxy
    middleware/        # FastAPI/Starlette ASGI middleware
    cli/main.py        # CLI — sanitize / check / proxy
    sdk/               # Python library entry point
    dashboard/         # Web dashboard (FastAPI + Chart.js)
config/
  rules.yaml           # Single file your company customizes
```

---

## Tests

```bash
pytest tests/ -v
```

---

## License

MIT
