# DataGuard AI

**Autonomous Multi-Agent Data Quality Management Platform — Phase 1 & Phase 2**

DataGuard AI combines deterministic dataset ingestion and validation (Phase 1) with an autonomous LangGraph multi-agent data quality analysis, scoring, and human-in-the-loop correction workflow (Phase 2).

---

## Implemented Capabilities

### Phase 1 — Core Platform & Ingestion
- Public SaaS landing website, Firebase Authentication (Email/Password, reset password, route protection)
- Protected dashboard, dataset upload (`.csv`, `.xlsx`) with magic-byte, size, header, and duplicate-column validation
- Immutable storage of raw uploaded datasets in `Backend/storage/uploads/`
- Horizontally scrollable dataset preview (up to 20 rows) and dataset management (search, filter, sort, delete)

### Phase 2 — Autonomous Multi-Agent Data Quality Analysis
- **Missing Value Detection Agent**: Detects `null`, `NaN`, and empty/whitespace strings per column, calculates missing counts & percentages, ranks worst columns, and recommends imputation strategies.
- **Duplicate Detection Agent**: Detects exact duplicate rows and key-column potential duplicates with 1-based row numbers, counts, and percentages.
- **Anomaly Detection Agent**: Uses **Scikit-learn Isolation Forest** (with median imputation + standard scaling) to flag unusual numerical values, affected columns, row numbers, and anomaly severity scores for review.
- **Data Correction Agent**: Proposes missing-value imputation, duplicate removal, text casing/whitespace standardization, ambiguity-safe ISO 8601 date normalization, and invalid-value review. Generates a structured Pydantic `CorrectionEvidence` payload (detection method, rule applied, reference values, statistical calculation, confidence, manual-review flag, and explanation source) for every suggestion. Supports optional **Google Gemini API** (`GEMINI_API_KEY`) validated via Pydantic with automatic deterministic Python fallback.
- **Supervisor Agent (LangGraph)**: Orchestrates all specialized agents via `StateGraph`, tracks real per-agent status, validates findings, computes the 0–100 Data Quality Score, and generates a unified report.
- **Human-in-the-Loop Control**: Original uploaded files remain strictly immutable; users explicitly approve or reject individual/bulk suggestions and apply approved fixes to a **separate cleaned dataset export** (`Backend/storage/cleaned/`).

---

## Data Quality Score Formula (0–100)

```text
Overall Score = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency
```

- **Completeness (30%)**: `100 * (1 - missing_cells / total_cells)`
- **Uniqueness (25%)**: `100 * (1 - exact_duplicate_rows / total_rows)` minus up to `10` pts for partial key duplicates
- **Validity (25%)**: `100 * (1 - min(1, (anomaly_rows + invalid_cells) / total_rows))`
- **Consistency (20%)**: `100 * (1 - min(1, inconsistent_format_cells / total_cells))`

### Phase 3 — Unified Multi-Modal Platform (Text, Image & Multimodal Pipelines)
- **Unified Dataset Classification**: Automatically inspects uploaded content, structure, columns, ZIP archives, and image references to route datasets into **Tabular**, **Text**, **Image**, or **Multimodal** pipelines (with manual override when ambiguous).
- **Text Quality Pipeline**: Missing Text, Duplicate Text (Exact, Normalized, Semantic), Text Noise, Spelling & Grammar, Structure & Label Validation, Text Correction Agent, and Before/After DQS comparison.
- **Image & Multimodal Pipeline**:
  - **Safe Ingestion & Preprocessing** (`JPG/JPEG`, `PNG`, `WebP`, `BMP`, `TIFF`, `GIF`, multi-file uploads, and nested ZIP archives with path-traversal, symlink, and zip-bomb protections).
  - **Shared Image Agents (`Backend/app/agents/image/`)**:
    - `MissingImageAgent`: missing files, null/broken paths, corrupted/unreadable images, and missing multimodal/annotation references (`Replace Image`, `Remove Row`, `Reject`).
    - `DuplicateImageAgent`: SHA-256 exact duplicate detection and configurable-threshold 2D DCT pHash near-duplicate detection (with group evidence & mandatory manual review), plus separate `image_label_conflict` detection.
    - `ImageQualityAgent`: Laplacian-variance blur, low-resolution, tiny images, over/underexposure, extreme aspect ratios, and pixel noise estimation.
    - `ImageFormatAgent`: unsupported formats, extension mismatches, unusual color modes, and dimension inconsistencies with safe export-only normalization.
    - `ImageLabelAgent`: validates missing, empty, invalid, and inconsistent labels when annotations exist (skips cleanly on unlabeled datasets).
    - `ImageCorrectionAgent` & `ImageSupervisor` / `MultimodalSupervisor` (LangGraph `StateGraph`): coordinates shared Image Agents, `DuplicateTextAgent`, and Tabular Agents on multimodal records without double-analyzing any field.
  - **Before & After DQS Evaluation**: Evaluates `DQS = 0.30 × Completeness + 0.25 × Uniqueness + 0.25 × Validity + 0.20 × Consistency` before correction and only computes the After score after applying corrections to a separate cleaned ZIP export (with `N/A` reporting when dimensions cannot be evaluated).

---

## Project Structure

```text
DATAGUARD-AI/
├── Backend/
│   ├── app/
│   │   ├── agents/             # LangGraph Supervisor + Missing, Duplicate, Anomaly, Correction, Scorer
│   │   ├── api/routes/         # users, upload, datasets, analysis
│   │   ├── core/               # config, firebase admin, security dependency
│   │   ├── database/           # SQLAlchemy base & PostgreSQL connection
│   │   ├── models/             # User, Dataset, AnalysisRun, AgentFinding, DataQualityScore, CorrectionSuggestion, CorrectionDecision, CleanedDatasetExport
│   │   ├── schemas/            # Pydantic request/response schemas
│   │   ├── services/           # file_service, profiling_service, analysis_service
│   │   ├── utils/              # validators (CSV/XLSX headers, magic bytes, size)
│   │   └── main.py             # FastAPI application entrypoint
│   ├── storage/uploads/        # Immutable raw uploaded files
│   ├── storage/cleaned/        # Separate cleaned dataset exports
│   ├── tests/                  # Pytest Phase 1 & Phase 2 tests
│   ├── .env.example
│   └── requirements.txt
└── Frontend/
    ├── src/
    │   ├── components/         # Layout, Analysis progress/charts/corrections, Preview table, Modals
    │   ├── context/            # AuthContext (Firebase), ToastContext
    │   ├── pages/              # Landing, Auth, Dashboard, Datasets, Upload, Detail, AnalysisDashboard, AnalysisHub
    │   ├── services/           # Axios API client, datasetService, analysisService
    │   └── App.jsx             # Router & route protection
    ├── .env.example
    └── package.json
```

---

## Setup & Execution

### 1. Firebase & Optional Gemini Configuration
1. Enable **Authentication → Email/Password** in Firebase Console and save your Service Account JSON outside `Frontend/` (e.g., `Backend/firebase-service-account.json`).
2. *(Optional)* Obtain a Google Gemini API key and set `GEMINI_API_KEY` (and `GEMINI_MODEL=gemini-2.5-flash`) in `Backend/.env`:
   - **When configured:** Minimized, anonymized metadata and Python-calculated statistics are sent to Gemini, and structured JSON explanations are validated via Pydantic (`Explanation Source: Gemini AI`). Gemini never invents statistics.
   - **When missing or unavailable:** The correction engine automatically falls back to deterministic Python rules (`Explanation Source: Python Rules`) without interrupting analysis.

### Explainable Correction Engine Architecture
1. **Issue Detection** (Missing, Duplicate, Isolation Forest Anomaly, Domain Sign, Text & Date Consistency)
2. **Statistical Analysis** (Python/Pandas median, mode, IQR, frequencies)
3. **Rule Evaluation** (Business rules & ambiguity checks)
4. **Correction Recommendation** (Original vs. proposed values)
5. **Evidence Generation** (`CorrectionEvidence` Pydantic schema persisted in PostgreSQL)
6. **Optional Gemini Explanation** (Structured JSON validated via `GeminiEnrichmentResponse`)
7. **Pydantic Validation**
8. **Human Approval** (Interactive UI with expandable **View Reasoning & Evidence**, Approve/Reject, and separate cleaned export)

### 2. Backend (`Backend/`)
```powershell
cd Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Update DATABASE_URL, FIREBASE_CREDENTIALS_PATH, and optional GEMINI_API_KEY in .env
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Run backend tests:
```powershell
pytest -v
```

### 3. Frontend (`Frontend/`)
```powershell
cd Frontend
npm install
copy .env.example .env
# Populate VITE_API_BASE_URL and VITE_FIREBASE_* keys in .env
npm run dev
```

Build frontend for production:
```powershell
npm run build
```

---

## API Endpoints

| Method | Endpoint | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/api/health` | Public | System health check |
| `GET` | `/api/users/me` | Firebase Bearer | Fetch/provision authenticated user |
| `POST` | `/api/datasets/upload` | Firebase Bearer | Upload, validate, and profile CSV/XLSX |
| `GET` | `/api/datasets` | Firebase Bearer | List owned datasets + dashboard stats |
| `GET` | `/api/datasets/{dataset_id}` | Firebase Bearer | Dataset metadata & column schema |
| `GET` | `/api/datasets/{dataset_id}/preview` | Firebase Bearer | Limited preview (up to 20 rows) |
| `DELETE` | `/api/datasets/{dataset_id}` | Firebase Bearer | Delete dataset & stored files |
| `POST` | `/api/datasets/{dataset_id}/analyze` | Firebase Bearer | Start LangGraph multi-agent analysis |
| `GET` | `/api/datasets/{dataset_id}/analyses` | Firebase Bearer | List analysis runs for a dataset |
| `GET` | `/api/analysis` | Firebase Bearer | List user's analysis runs & scores |
| `GET` | `/api/analysis/{run_id}/status` | Firebase Bearer | Real-time agent progress & status |
| `GET` | `/api/analysis/{run_id}/results` | Firebase Bearer | Unified quality score, findings & suggestions |
| `GET` | `/api/analysis/{run_id}/findings` | Firebase Bearer | Agent-specific findings |
| `GET` | `/api/analysis/{run_id}/suggestions` | Firebase Bearer | Correction suggestions |
| `POST` | `/api/suggestions/{suggestion_id}/decision` | Firebase Bearer | Approve or reject a suggestion |
| `POST` | `/api/analysis/{run_id}/suggestions/bulk-decision` | Firebase Bearer | Bulk approve/reject suggestions |
| `POST` | `/api/analysis/{run_id}/apply-corrections` | Firebase Bearer | Generate separate cleaned dataset export |
| `GET` | `/api/analysis/{run_id}/cleaned/download` | Firebase Bearer | Download separate cleaned dataset |
| `POST` | `/api/datasets/unified/upload` | Firebase Bearer | Upload file(s) or ZIP and classify dataset type |
| `POST` | `/api/datasets/unified/{pending_id}/confirm` | Firebase Bearer | Confirm/override Tabular, Text, Image, or Multimodal |
| `GET` | `/api/image-datasets/{dataset_id}/preview` | Firebase Bearer | Paginated image gallery / multimodal preview |
| `POST` | `/api/image-datasets/{dataset_id}/analyze` | Firebase Bearer | Start Image/Multimodal LangGraph pipeline |
| `GET` | `/api/image-analysis/{run_id}/results` | Firebase Bearer | Image/Multimodal findings, suggestions & Before/After DQS |
| `POST` | `/api/image-suggestions/{suggestion_id}/decision` | Firebase Bearer | Approve, reject, edit, or select inline action |
| `POST` | `/api/image-suggestions/{suggestion_id}/replace-image` | Firebase Bearer | Upload replacement image for missing/corrupted/low-quality item |
| `POST` | `/api/image-analysis/{run_id}/apply-corrections` | Firebase Bearer | Build separate cleaned ZIP & evaluate After DQS |
| `POST` | `/api/image-analysis/{run_id}/undo` | Firebase Bearer | Undo applied image/multimodal corrections |
| `GET` | `/api/image-analysis/{run_id}/cleaned/download` | Firebase Bearer | Download separate cleaned ZIP export |
