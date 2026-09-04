<div align="center">

# Multi-Agent Log Analyzer

**AI-Powered Incident Response and Log Analysis System**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2-FF6B35?style=flat-square)](https://langchain-ai.github.io/langgraph/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.6-7B2D8B?style=flat-square)](https://www.trychroma.com)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/Tests-Pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](https://pytest.org)

</div>

---

## Overview

Multi-Agent Log Analyzer is a production-ready AI system that ingests raw application and server logs, processes them through a sequential multi-agent pipeline built on LangGraph, retrieves relevant knowledge from a ChromaDB vector store using Retrieval-Augmented Generation (RAG), and outputs structured incident reports containing root cause analysis, step-by-step fix instructions, and executable terminal commands.

The system is accessible via a REST API (FastAPI) and a Telegram bot interface, and supports both OpenAI and any OpenAI-compatible provider (Groq, Together AI, Azure OpenAI) as well as locally hosted models via Ollama.

---

## Architecture

### Multi-Agent Pipeline

```
Input (Log Text / File Upload)
           |
           v
  +------------------+
  |   FastAPI  /     |
  |  Telegram Bot    |
  +------------------+
           |
           v
  +------------------------------------------+
  |          LangGraph StateGraph            |
  |                                          |
  |  +------------------------------------+  |
  |  |    Agent 1: Log Parser Agent       |  |
  |  |  - Extracts error type             |  |
  |  |  - Identifies severity level       |  |
  |  |  - Parses stack traces             |  |
  |  |  - Maps affected services          |  |
  |  +----------------+-------------------+  |
  |                   | ParsedLogContext      |
  |  +----------------v-------------------+  |
  |  |    Agent 2: RAG Search Agent       |  |
  |  |  - Builds semantic query           |  |
  |  |  - Searches ChromaDB               |  |
  |  |  - Ranks results by similarity     |  |
  |  |  - Returns top-K document chunks   |  |
  |  +----------------+-------------------+  |
  |                   | RAGSearchOutput       |
  |  +----------------v-------------------+  |
  |  |  Agent 3: Fix Generator Agent      |  |
  |  |  - Synthesizes LLM + RAG context   |  |
  |  |  - Root cause analysis             |  |
  |  |  - Step-by-step resolution guide   |  |
  |  |  - Executable bash commands        |  |
  |  +----------------+-------------------+  |
  |                   | IncidentAnalysisReport|
  +-------------------+----------------------+
                      |
                      v
          Structured JSON Response
          - Root Cause Summary
          - Fix Steps with Commands
          - Urgency and Confidence
          - Preventive Measures
```

### Repository Structure

```
multi-agent-log-analyzer/
├── data/
│   ├── sample_logs/
│   │   ├── app_error.log
│   │   └── postgres_incident.log
│   └── knowledge_base/
│       └── common_fixes.md
├── src/
│   ├── config.py
│   ├── agents/
│   │   ├── log_parser_agent.py
│   │   ├── rag_search_agent.py
│   │   ├── fix_generator_agent.py
│   │   └── orchestrator.py
│   ├── services/
│   │   ├── llm_factory.py
│   │   └── vector_store.py
│   └── api/
│       ├── main.py
│       └── routes.py
├── bot/
│   └── telegram_bot.py
├── tests/
│   ├── conftest.py
│   ├── test_agents.py
│   └── test_api.py
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Features

- **Multi-Agent Orchestration** — LangGraph `StateGraph` connects three specialized agents sequentially with typed shared state and full error propagation.
- **RAG Knowledge Base** — ChromaDB with `sentence-transformers` embeddings for offline, API-key-free similarity search over operational runbooks.
- **Structured Output** — Pydantic-validated `IncidentAnalysisReport` with severity, confidence, urgency, ordered fix steps, and primary bash command.
- **REST API** — FastAPI with Swagger UI, JSON body endpoint, multipart file upload, knowledge base management, and health check.
- **Telegram Bot** — Accepts raw log text or `.log` / `.txt` file uploads and replies with a formatted incident report.
- **Dual LLM Backend** — Switch between OpenAI, any OpenAI-compatible provider (Groq, Together, Azure), or local Ollama via a single environment variable.
- **Docker Ready** — Multi-stage Dockerfile with non-root user, health checks, and a Docker Compose configuration launching both API and bot services.
- **Test Coverage** — 35 pytest unit and integration tests with full mocking, no live API calls required.

### Supported Log Types

| System | Error Examples |
|--------|---------------|
| PostgreSQL | Connection exhaustion, deadlocks, WAL disk full, replication slot lag |
| Java / JVM | `OutOfMemoryError`, heap exhaustion, GC overhead, OOM kill (exit 137) |
| Nginx / Apache | 502 Bad Gateway, upstream connect refused, proxy timeout |
| Redis | `ConnectionRefusedError`, `maxmemory` reached, eviction policy failures |
| Kafka | Consumer group lag, broker unreachable, offset reset required |
| Generic | Any structured log containing ERROR, CRITICAL, or FATAL entries |

---

## Quickstart

### Prerequisites

- Python 3.11+
- A valid API key for any OpenAI-compatible provider, or a running Ollama instance
- Git

### Local Setup

```bash
# Clone the repository
git clone https://github.com/hossameid7/multi-agent-log-analyzer-.git
cd multi-agent-log-analyzer-

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and fill in your values (see Configuration section)
```

### Start the API Server

```bash
python -m src.api.main
```

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- Health check: `http://localhost:8000/health`

### Start the Telegram Bot

```bash
python -m bot.telegram_bot
```

### Run Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Configuration

All settings are loaded from `.env` (copy from `.env.example`).

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | LLM backend: `openai` or `ollama` |
| `OPENAI_API_KEY` | — | API key for OpenAI or any compatible provider (e.g. Groq `gsk_...`) |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name (e.g. `llama-3.3-70b-versatile` for Groq) |
| `OPENAI_API_BASE` | _(empty)_ | Custom base URL for OpenAI-compatible APIs (e.g. `https://api.groq.com/openai/v1`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2` | Ollama model name |
| `TELEGRAM_BOT_TOKEN` | — | Telegram bot token from BotFather |
| `VECTOR_DB_DIR` | `./data/chroma_db` | ChromaDB persistence directory |
| `KNOWLEDGE_BASE_DIR` | `./data/knowledge_base` | Directory containing Markdown runbooks |
| `RAG_TOP_K` | `5` | Number of RAG results to retrieve per query |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `API_PORT` | `8000` | FastAPI server port |
| `ENVIRONMENT` | `development` | `development`, `staging`, or `production` |

### Using Groq (Free, Fast)

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=gsk_your_groq_api_key
OPENAI_API_BASE=https://api.groq.com/openai/v1
OPENAI_MODEL=llama-3.3-70b-versatile
```

### Using Local Ollama (No API Key Required)

```bash
ollama pull llama3.2
```

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

---

## API Documentation

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health status |
| `POST` | `/api/v1/analyze-log` | Analyze log text (JSON body) |
| `POST` | `/api/v1/analyze-log/upload` | Analyze log file (multipart upload) |
| `GET` | `/api/v1/kb/stats` | Knowledge base statistics |
| `POST` | `/api/v1/kb/reload` | Force re-ingest knowledge base |

### Analyze Log — Request

```bash
curl -X POST http://localhost:8000/api/v1/analyze-log \
  -H "Content-Type: application/json" \
  -d '{
    "log_text": "2024-01-15 14:23:01 FATAL [PostgreSQL]: sorry, too many clients already\nDETAIL: 100/100 connections used"
  }'
```

### Analyze Log — Response

```json
{
  "success": true,
  "analysis_time_seconds": 6.84,
  "report": {
    "incident_id": "INC-20240115-a1b2c3d4",
    "error_type": "PostgreSQLConnectionPoolExhausted",
    "severity": "CRITICAL",
    "urgency": "IMMEDIATE",
    "confidence_level": "HIGH",
    "affected_services": ["postgresql", "app-server"],
    "root_cause_summary": "PostgreSQL has reached its max_connections=100 limit. All connection slots are occupied, preventing new connections. This is commonly caused by connection leaks or the absence of a connection pooler between the application and the database.",
    "fix_steps": [
      {
        "step_number": 1,
        "description": "Check active connections and identify idle ones",
        "command": "psql -U postgres -c \"SELECT count(*), state FROM pg_stat_activity GROUP BY state;\"",
        "expected_outcome": "Breakdown of connection states visible"
      },
      {
        "step_number": 2,
        "description": "Terminate idle connections older than 10 minutes",
        "command": "psql -U postgres -c \"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle' AND query_start < NOW() - INTERVAL '10 minutes';\"",
        "expected_outcome": "Idle connections freed, pool utilization drops"
      },
      {
        "step_number": 3,
        "description": "Deploy PgBouncer as a connection pooler",
        "command": "sudo apt-get install pgbouncer && sudo systemctl enable --now pgbouncer",
        "expected_outcome": "Connection pooling active on port 6432"
      }
    ],
    "primary_command": "psql -U postgres -c \"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle';\"",
    "preventive_measures": [
      "Deploy PgBouncer in transaction pool mode",
      "Set max pool size to max_connections / num_instances - 5",
      "Alert at 80% connection pool utilization",
      "Configure idle_timeout in your ORM connection settings"
    ],
    "estimated_impact": "Complete service outage for all PostgreSQL-dependent microservices",
    "rag_sources_used": ["common_fixes.md"]
  }
}
```

### Upload a Log File

```bash
curl -X POST http://localhost:8000/api/v1/analyze-log/upload \
  -F "file=@data/sample_logs/postgres_incident.log"
```

---

## Telegram Bot

### Setup

1. Create a bot via [@BotFather](https://t.me/botfather) on Telegram.
2. Set `TELEGRAM_BOT_TOKEN` in your `.env` file.
3. Start the bot: `python -m bot.telegram_bot`

### Commands

| Command | Description |
|---------|-------------|
| `/start` | Welcome message and usage instructions |
| `/help` | Detailed usage guide with examples |
| `/status` | System health and knowledge base statistics |

### Usage

**Text mode** — paste raw log content directly into the chat.

**File mode** — upload a `.log`, `.txt`, `.out`, or `.err` file. The bot downloads, decodes, and analyzes it automatically.

The bot responds with a formatted report containing root cause, numbered fix steps with bash commands, and preventive recommendations.

---

## Docker Deployment

```bash
# Configure
cp .env.example .env
# Edit .env with your API keys

# Build and launch all services
docker-compose up --build -d

# View logs
docker-compose logs -f api
docker-compose logs -f bot

# Health check
curl http://localhost:8000/health
```

### Services

| Service | Container | Port | Description |
|---------|-----------|------|-------------|
| `api` | `log-analyzer-api` | `8000` | FastAPI REST server |
| `bot` | `log-analyzer-bot` | — | Telegram bot (long polling) |

ChromaDB data is persisted in a named Docker volume (`log-analyzer-chroma-data`) across container restarts.

---

## Extending the Knowledge Base

Add Markdown runbooks to `data/knowledge_base/`. Each document should follow the structure:

```markdown
## Error Name

### Symptoms
- Error message patterns

### Root Cause
Explanation of why this happens.

### Immediate Resolution
Steps and commands.

### Prevention
Long-term recommendations.
```

Then reload the vector store without restarting the server:

```bash
curl -X POST http://localhost:8000/api/v1/kb/reload
```

---

## Testing

```bash
# Run all tests with coverage
pytest tests/ -v --cov=src --cov-report=term-missing

# Run agent tests only
pytest tests/test_agents.py -v

# Run API tests only
pytest tests/test_api.py -v

# Run a specific test case
pytest tests/test_agents.py::TestLogParserAgent::test_parse_returns_parsed_log_context -v
```

All tests use mocking and do not require live API keys or a running ChromaDB instance.

---

## Roadmap

- Slack integration
- Prometheus metrics endpoint
- Grafana dashboard template
- Qdrant as an alternative vector DB backend
- Async parallel agent execution
- S3 / GCS log file ingestion
- Automated ticket creation (Jira / PagerDuty)

---

## Author

Hossam Eid | [github.com/hossameid7](https://github.com/hossameid7) | Telegram: [@hossameid7](https://t.me/hossameid7)

---

## License

MIT License — see [LICENSE](LICENSE) for details.
