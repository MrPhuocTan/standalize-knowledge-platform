# Standalize Knowledge Platform

![Python](https://img.shields.io/badge/python-3.10%2B-7252D8?style=flat)
![Framework](https://img.shields.io/badge/ui-flask-F2EEF9?style=flat&labelColor=7252D8)
![Pipeline](https://img.shields.io/badge/pipeline-clean%20%E2%86%92%20ocr%20%E2%86%92%20summarize%20%E2%86%92%20rewrite-EDE8FB?style=flat&labelColor=5F3FC8)
![Output](https://img.shields.io/badge/output-jsonl%20%7C%20json%20%7C%20parquet-D8D0EE?style=flat&labelColor=7252D8)
![Deployment](https://img.shields.io/badge/deployment-public--ready-5F3FC8?style=flat)

Professional document standardization and dataset generation for self-hosted LLM workflows. The platform ingests mixed document formats, runs a four-stage AI pipeline, and exports structured assets for retrieval, fine-tuning, and knowledge operations.

## Why This Repository Exists

Standalize Knowledge Platform is designed for teams that need a clean, reproducible way to transform unstructured files into AI-ready datasets without exposing internal organization names, local deployment secrets, or environment-specific identifiers in the repository.

## Features

- Multi-format intake for PDF, DOCX, TXT, CSV, XLSX, and common image formats
- Four-stage processing flow: clean, OCR, summarize, and rewrite
- Browser-based operations console for uploads, progress tracking, previews, and downloads
- Budget-aware token tracking with persistent usage history
- Export support for JSONL, JSON, and Parquet
- Public deployment hygiene via `.gitignore`, `.env.example`, and neutral sample configuration
- Repository-safe branding and English-first documentation across code, setup, and UI

## Architecture

```mermaid
flowchart LR
    A[Input Files<br/>PDF DOCX TXT CSV XLSX Images] --> B[Config Parser]
    B --> C[Pipeline Orchestrator]
    C --> D[Cleaner]
    D --> E[OCR Processor]
    E --> F[Summarizer]
    F --> G[Rewriter]
    G --> H[Dataset Exporter]
    C --> I[Token Manager]
    D --> J[Gemini API]
    E --> J
    F --> J
    G --> J
    H --> K[JSONL / JSON / Parquet]
    I --> L[Usage Logs]
```

## Repository Structure

```text
.
├── config/
│   ├── prompts/
│   └── settings.yaml
├── input/
│   └── config.inp
├── src/
│   ├── core/
│   ├── output/
│   ├── pipeline/
│   ├── processors/
│   ├── main.py
│   └── web_app.py
├── templates/
│   └── index.html
├── .env.example
├── .gitignore
├── install.sh
└── requirements.txt
```

## Installation

### Option 1: Local development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Update `.env` with a valid `GEMINI_API_KEY` before running the pipeline.

### Option 2: Linux server deployment

```bash
chmod +x install.sh
sudo ./install.sh
```

The installer prepares a service user, systemd unit, log rotation, firewall rule for port `8266`, and a deployable project layout under `/opt/standalize-knowledge`.

## Configuration

The default runtime configuration lives in [config/settings.yaml](config/settings.yaml). A deployment-specific override can be supplied with [input/config.inp](input/config.inp) or an uploaded `.inp` file from the web UI.

Key settings:

- `project.name`, `project.domain`, `project.language`
- `gemini.model`, `gemini.temperature`, `gemini.max_output_tokens`
- `budget.daily_token_limit`, `budget.daily_cost_limit_usd`
- `processing.enable_clean`, `processing.enable_ocr`, `processing.enable_summarize`, `processing.enable_rewrite`
- `output.format`, `output.include_metadata`, `output.include_original`

## Usage

### CLI

```bash
python src/main.py --input ./input --output ./output
```

Optional flags:

- `--config ./input/config.inp`
- `--log-level DEBUG`
- `--log-file ./logs/standalize-knowledge.log`

### Web UI

```bash
python src/web_app.py
```

Then open `http://localhost:8266`.

Primary workflow:

1. Upload files or use the existing `input/` directory.
2. Review or save a quick configuration profile.
3. Start the pipeline and monitor logs, token usage, and progress.
4. Preview exported artifacts, then download the generated dataset.

## Output Format

Each processed file becomes a structured record with:

- Source metadata
- Cleaned text
- Summary text and extracted entities
- Rewritten text
- RAG-ready chunks
- Fine-tuning question and answer pairs
- Processing and token usage metadata

## Public Deployment Notes

- Environment secrets are excluded from version control through [.gitignore](.gitignore).
- Deployment secrets should be stored only in `.env`, never in committed source.
- Sample configuration values are neutralized for public use.
- Runtime folders such as `logs/`, `uploads/`, `output/`, and `data/` are intentionally ignored.
- Public releases should be attributed only to `MrPhuocTan`.

## Support

### Author

- MrPhuocTan
- phtan.working@gmail.com
- 097.201.2901

### Infrastructure and Architecture Inquiries

For infrastructure planning, deployment architecture, scaling, or environment design questions, contact the engineering team through the primary project contact above so implementation decisions remain coordinated.

## Roadmap

- Add batch job history and resumable runs in the web console
- Introduce richer dataset validation and schema checks before export
- Support configurable prompt packs by domain
- Add automated smoke tests for CLI, web UI, and exporter flows
- Package deployment for container-based hosting environments

## Legal

Copyright: Standalize Knowledge - © 2026 MrPhuocTan. All rights reserved.

