
# 🛡️ DataGuard AI

### Autonomous Multi-Agent Data Quality Management Platform

**Detect smarter. Correct safely. Trust your data.**

An AI-powered multi-modal data quality platform that detects issues,
recommends evidence-based corrections, and evaluates data quality
improvements while preserving original datasets.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Frontend-61DAFB?style=for-the-badge&logo=react&logoColor=black)
![LangGraph](https://img.shields.io/badge/LangGraph-Agent%20Orchestration-1C3C3C?style=for-the-badge)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)
:::

------------------------------------------------------------------------

## ✨ Overview

Real-world datasets often contain missing values, duplicate records,
invalid entries, inconsistent formats, noisy text, incorrect labels, and
low-quality media. These problems can affect analytics, reporting, and
machine-learning outcomes.

**DataGuard AI** brings detection, review, correction, and evaluation
into one unified workspace. Its multi-agent architecture analyzes
datasets according to their content and routes them through suitable
quality-analysis pipelines.

## 🚀 Key Features

### 📂 Multi-Modal Dataset Support

-   **Tabular:** CSV, XLSX, and XLS datasets.
-   **Text:** TXT, CSV, JSON, and JSONL text data.
-   **Images:** Image files and image metadata.
-   **Audio / Speech:** WAV, MP3, FLAC, and OGG files.
-   **Conversational:** Conversation and dialogue data.
-   **Multimodal:** Supported combinations of structured data and media.

### 🤖 Multi-Agent Quality Analysis

  -----------------------------------------------------------------------
  Agent / Pipeline                    Responsibility
  ----------------------------------- -----------------------------------
  Missing Value Agent                 Detects missing, empty, and null
                                      values.

  Duplicate Detection Agent           Identifies exact and supported
                                      similarity-based duplicates.

  Anomaly Detection Agent             Finds unusual patterns and
                                      potential outliers.

  Invalid Value Agent                 Detects values that violate
                                      supported rules and constraints.

  Text Quality Agents                 Analyze text noise, spelling,
                                      grammar, duplicates, and labels.

  Image Quality Agent                 Checks image dimensions, blur,
                                      noise, brightness, and contrast.

  Audio Signal Quality Agent          Checks loudness, background noise,
                                      silence, clipping, and signal
                                      clarity.

  Supervisor Agents                   Coordinate analysis and correction
                                      workflows.
  -----------------------------------------------------------------------

### 🧹 Evidence-Based Data Correction

-   Presents recommendations with reasoning and evidence.
-   Supports approve, reject, skip, edit, and manual-review workflows.
-   Applies supported corrections to actual data and media files.
-   Supports image resizing, sharpening, upscaling, and denoising.
-   Supports audio noise reduction, loudness normalization, clarity
    enhancement, and silence trimming.
-   Preserves original uploaded data and stores cleaned outputs
    separately.
-   Supports correction history and undo workflows where available.

> **Safety principle:** Uncertain changes should remain subject to
> review. The system should not invent missing information or claim that
> irrecoverable image or audio details can always be restored.

### 📊 Data Quality Evaluation

The evaluation workflow supports benchmark-based assessment using
corrupted inputs, clean references, and optional AI-cleaned outputs.

Evaluation areas include:

-   Detection Precision, Recall, and F1-score.
-   Correction accuracy.
-   Data preservation.
-   Processing efficiency.
-   Before-and-after Data Quality Score (DQS).
-   Ground-truth comparison for supported evaluation workflows.

The current DQS model is:

\[ DQS = 0.30C + 0.25U + 0.25V + 0.20S \]

Where **C** = Completeness, **U** = Uniqueness, **V** = Validity, and
**S** = Consistency. Each component is measured on a 0--100 scale.

### 📈 Interactive Workspace

-   Dataset overview and management.
-   Dataset classification and preview.
-   Agent execution status.
-   Issue categories and correction status.
-   Before-and-after quality reports.
-   Evaluation dashboard and downloadable reports.

------------------------------------------------------------------------

## 🧰 Technology Stack

  Layer                 Technologies
  --------------------- ---------------------------
  Frontend              React, Vite, Tailwind CSS
  Backend               Python, FastAPI
  Agent orchestration   LangGraph
  Data processing       Pandas, NumPy
  Machine learning      Scikit-learn
  Database              PostgreSQL, SQLAlchemy
  Authentication        Firebase Authentication
  Testing               Pytest, Vitest

------------------------------------------------------------------------

## 🏗️ High-Level Architecture

``` text
                     ┌──────────────────────┐
                     │      User / UI       │
                     │    React + Vite      │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │    FastAPI Backend   │
                     │ Upload / Auth / API  │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │ Dataset Classification│
                     │   & Pipeline Routing  │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │  LangGraph Supervisor│
                     └──────────┬───────────┘
                                │
            ┌───────────────────┼───────────────────┐
            ▼                   ▼                   ▼
      ┌───────────┐       ┌───────────┐       ┌───────────┐
      │ Tabular   │       │   Text    │       │   Media   │
      │  Agents   │       │  Agents   │       │  Agents   │
      └─────┬─────┘       └─────┬─────┘       └─────┬─────┘
            └───────────────────┼───────────────────┘
                                ▼
                     ┌──────────────────────┐
                     │ Correction Review    │
                     │ Approve / Reject     │
                     └──────────┬───────────┘
                                ▼
                     ┌──────────────────────┐
                     │ Correction Processor │
                     │ Cleaned Output       │
                     └──────────┬───────────┘
                                ▼
                     ┌──────────────────────┐
                     │ Evaluation & Reports │
                     └──────────────────────┘
```

------------------------------------------------------------------------

## ⚙️ Getting Started

### Prerequisites

-   Python 3.12
-   Node.js and npm
-   PostgreSQL
-   Git
-   Firebase project credentials for authentication

### 1. Clone the repository

``` bash
git clone <YOUR_REPOSITORY_URL>
cd DATAGUARD-AI
```

### 2. Backend setup

``` bash
cd Backend
python -m venv .venv
```

Activate the environment on Windows CMD:

``` cmd
.venv\Scripts\activate
```

Install dependencies:

``` bash
python -m pip install -r requirements.txt
```

Configure the backend environment variables using the project's
environment template and your local credentials. Set the database
connection and Firebase Admin credentials as required by the
application.

Start the backend:

``` bash
python -m uvicorn app.main:app --reload --port 8000
```

Backend API: `http://localhost:8000`\
API documentation: `http://localhost:8000/docs`

### 3. Frontend setup

Open a second terminal:

``` bash
cd Frontend
npm install
npm run dev
```

Open the local URL printed by Vite.

------------------------------------------------------------------------

## 🔄 Typical Workflow

1.  **Upload:** Select supported dataset or media files.
2.  **Classify:** Review the detected dataset type and processing
    pipeline.
3.  **Preview:** Inspect the dataset structure, records, or media.
4.  **Analyze:** Run the relevant quality-analysis agents.
5.  **Review:** Inspect detected issues, evidence, and recommendations.
6.  **Approve:** Approve suitable corrections or keep uncertain cases
    for manual review.
7.  **Apply:** Run approved corrections.
8.  **Verify:** Compare original and cleaned data, including media
    playback or previews where supported.
9.  **Evaluate:** Use benchmark references and ground truth to measure
    results.
10. **Export:** Download cleaned outputs and reports.

------------------------------------------------------------------------

## 🧪 Testing

### Backend

From the `Backend` directory, activate the virtual environment and run:

``` bash
pytest tests -q
```

### Frontend

From the `Frontend` directory, run:

``` bash
npm test -- --run
```

Use the project's configured test environment and database settings when
running the full test suite.

------------------------------------------------------------------------

## 🔐 Data Handling & Safety

-   Original uploaded files are preserved.
-   Cleaned outputs are stored separately from source data.
-   Corrections should be applied only through the supported review and
    processing workflow.
-   Uncertain or potentially destructive changes should require manual
    review.
-   Keep database credentials, Firebase service-account files, API keys,
    and `.env` files out of version control.

------------------------------------------------------------------------

## 🗺️ Project Roadmap

Potential areas for continued improvement:

-   Expand benchmark coverage across dataset types and real-world
    conditions.
-   Improve cross-modal dataset classification and metadata alignment.
-   Strengthen correction quality evaluation and preservation checks.
-   Improve scalability for larger datasets and media collections.
-   Add clearer explanations and confidence calibration for uncertain
    findings.

------------------------------------------------------------------------

## 👩‍💻 About

**DataGuard AI** is an ongoing AI and software engineering project
focused on autonomous data quality management.

The project explores how specialized agents, data-processing techniques,
and human-in-the-loop correction workflows can work together to make
datasets more reliable and useful.

::: {align="center"}
### 🛡️ DataGuard AI

**Make every dataset more reliable.**

*Built with Python, React, FastAPI, LangGraph, and a passion for AI.*
:::
