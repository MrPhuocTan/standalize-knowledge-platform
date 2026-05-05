<div align="center">
  <h1>Standalize Knowledge Platform</h1>
  <p><b>A professional, structured, and AI-ready document standardization platform for self-hosted LLM workflows.</b></p>

  [![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](#)
  [![Flask](https://img.shields.io/badge/Flask-Web%20UI-000000.svg?logo=flask&logoColor=white)](#)
  [![Gemini](https://img.shields.io/badge/Gemini-API-8E44EC.svg)](#)
  [![Dataset](https://img.shields.io/badge/Dataset-JSONL%20%7C%20JSON%20%7C%20Parquet-336791.svg)](#)
  [![License](https://img.shields.io/badge/License-Proprietary-red.svg)](#)
</div>

---

## Overview

The **Standalize Knowledge Platform** is an advanced document ingestion and transformation system designed to standardize mixed-source files into AI-ready datasets for retrieval, summarization, and fine-tuning workflows.

### Core Objectives
- Flexible processing of mixed-source documents through one standardized pipeline.
- Automated execution of cleaning, OCR, summarization, and rewriting stages with configurable runtime control.
- **AI-Ready Dataset Generation:** Produce structured outputs for RAG pipelines, knowledge indexing, and fine-tuning workflows.
- **Operational Visibility:** Provide a browser-based interface for upload, monitoring, preview, and export management.
- **Public Deployment Hygiene:** Keep repository content neutralized, secret-safe, and ready for GitHub publication.

---

## Key Features

| Feature | Description |
| :--- | :--- |
| **Multi-Format Intake** | Supports PDF, DOCX, DOC, TXT, CSV, XLSX, and common image formats for ingestion. |
| **4-Stage Processing Pipeline** | Executes `Clean -> OCR -> Summarize -> Rewrite` in a configurable sequence. |
| **AI-Ready Dataset Export** | Produces JSONL, JSON, or Parquet outputs containing cleaned text, summaries, chunks, and Q&A pairs. |
| **Budget & Token Tracking** | Monitors token usage, daily cost limits, and persistent usage history across runs. |
| **Browser-Based Operations UI** | Offers file upload, quick configuration, run progress, logs, previews, and downloads. |
| **Public Deployment Hygiene** | Includes `.env.example`, `.gitignore`, sanitized sample config, and deployment-safe defaults. |
| **Extensible Prompt System** | Uses prompt templates per stage under `config/prompts/` for future domain customization. |

---

## Core Outputs

| Output | Purpose | Format | Description |
| :---: | :--- | :---: | :--- |
| **Cleaned Text** | Standardized document text | `text` | Normalized content with noise reduction and placeholder-based PII redaction. |
| **OCR Text** | Text extraction for scans/images | `text` | Structured text captured from image-based or scanned inputs. |
| **Summary Payload** | Structured document understanding | `json` | Summary, document type, entities, key points, and topic extraction. |
| **Chunks** | Retrieval-ready segmentation | `json[]` | Semantically grouped text chunks for embedding and RAG indexing. |
| **Q&A Pairs** | Fine-tuning-ready supervision | `json[]` | Generated question-answer examples based on the source material. |
| **Metadata** | Operational traceability | `json` | Domain, language, token usage, file type, stage coverage, and duration. |

---

## System Architecture

```mermaid
graph TD
    User([User Browser / CLI]) -->|Upload files or run commands| Entry[Platform Entry Points]

    subgraph Standalize Knowledge Platform
        direction TB
        Entry --> UI[Flask Web UI & CLI]
        UI --> Orch[Pipeline Orchestrator]
        Orch --> Scan[File Handler & Config Parser]
        Orch --> Clean[Cleaner]
        Orch --> OCR[OCR Processor]
        Orch --> Sum[Summarizer]
        Orch --> Rewrite[Rewriter]
        Orch --> Tokens[Token Manager]
        Rewrite --> Export[Dataset Exporter]
        Sum --> Export
        Clean --> Export
    end

    Clean -->|Prompted generation| Gemini[Gemini API]
    OCR -->|Vision inference| Gemini
    Sum -->|Structured summarization| Gemini
    Rewrite -->|Dataset transformation| Gemini

    Export --> Outputs[(JSONL / JSON / Parquet)]
    Tokens --> Usage[(Usage History & Cost Tracking)]
```

---

## Dataset Design

```mermaid
erDiagram
    DATASET_RECORD {
        string id
        string source_file
        string cleaned_text
        string summary
        string rewritten
    }

    CHUNK {
        string chunk_id
        string content
        int token_estimate
        string topic
    }

    QA_PAIR {
        string question
        string answer
        string difficulty
        string type
    }

    METADATA {
        string domain
        string language
        int tokens_used
        float duration_seconds
    }

    DATASET_RECORD ||--o{ CHUNK : "contains"
    DATASET_RECORD ||--o{ QA_PAIR : "generates"
    DATASET_RECORD ||--|| METADATA : "annotated_with"
```

---

## Pipeline Execution Flow

```mermaid
sequenceDiagram
    participant User
    participant UI as Web UI / CLI
    participant Orch as Orchestrator
    participant Gemini as Gemini API
    participant Export as Exporter

    User->>UI: Submit files and configuration
    UI->>Orch: Start pipeline run
    Orch->>Orch: Scan directory and validate config

    Note over Orch,Gemini: Stage 1 - Clean
    Orch->>Gemini: Send raw text for cleanup
    Gemini-->>Orch: Return cleaned text

    Note over Orch,Gemini: Stage 2 - OCR (if needed)
    Orch->>Gemini: Send image/scanned content
    Gemini-->>Orch: Return extracted text

    Note over Orch,Gemini: Stage 3 - Summarize
    Orch->>Gemini: Request structured summary
    Gemini-->>Orch: Return summary JSON

    Note over Orch,Gemini: Stage 4 - Rewrite
    Orch->>Gemini: Request chunks and QA pairs
    Gemini-->>Orch: Return transformed dataset payload

    Orch->>Export: Save output artifacts
    Export-->>UI: Dataset files ready for preview/download
```

---

## Getting Started

### 1. Prerequisites
- **Python 3.10+**
- **A valid Gemini API key**
- **Linux or macOS shell environment**

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/MrPhuocTan/standalize-knowledge-platform.git
cd standalize-knowledge-platform

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Prepare environment configuration
cp .env.example .env
```

Add your `GEMINI_API_KEY` to `.env` before running the platform.

### 3. Optional Server Deployment
```bash
chmod +x install.sh
sudo ./install.sh
```

*The Web UI will be accessible at `http://localhost:8266` in local mode or `http://<server-ip>:8266` in server deployments.*

---

## Usage

### CLI Execution
```bash
python src/main.py --input ./input --output ./output
```

### Web UI Execution
```bash
python src/web_app.py
```

### Quick Workflow
1. Place files in `input/` or upload them via the Web UI.
2. Adjust configuration in `input/config.inp` or through the quick settings panel.
3. Start the pipeline and monitor live logs and progress.
4. Preview exported outputs and download the generated dataset artifacts.

---

## Configuration

| File | Purpose |
| :--- | :--- |
| `config/settings.yaml` | Default platform settings and processing behavior |
| `input/config.inp` | Runtime overrides for project, model, budget, and output options |
| `config/prompts/*.txt` | Prompt templates for each AI processing stage |
| `.env` | Secrets and runtime environment variables |

Important configuration areas:
- `project.name`, `project.domain`, `project.language`
- `gemini.model`, `gemini.temperature`, `gemini.max_output_tokens`
- `budget.daily_token_limit`, `budget.daily_cost_limit_usd`
- `processing.enable_clean`, `processing.enable_ocr`, `processing.enable_summarize`, `processing.enable_rewrite`
- `output.format`, `output.include_metadata`, `output.include_original`

---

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

---

## Roadmap

- Add run history and resumable processing sessions in the Web UI
- Introduce richer output validation and dataset schema checks
- Support domain-specific prompt packs and reusable pipeline presets
- Add automated smoke tests for CLI, Web UI, and exporter flows
- Prepare container-based deployment options for production hosting

---

## Support & Contact

For platform inquiries, infrastructure support, or architectural discussions, contact the engineering team.

**Author & Credits:**  
MrPhuocTan - phtan.working@gmail.com - 097.201.2901

*Standalize Knowledge - © 2026 MrPhuocTan. All rights reserved.*
