# CivicLens — AI-Powered Civic Issue Reporting and Monitoring Platform

> **"See the Problem. Report It. Track the Change."**
>
> *Independent 5th-Semester CSE (AI/ML) academic prototype. CivicLens is not affiliated with, endorsed by, or connected to any government department or municipal corporation.*

---

## 1. Overview

CivicLens enables citizens to report neighborhood civic infrastructure issues—such as potholes, garbage accumulation, water leakage, and broken streetlights—with photographs, descriptions, and geographic coordinates. It combines full-stack Flask web development with practical AI/ML modules to assist classification, detect potential duplicates, recommend transparent issue priorities, and provide live analytics.

### Key Capabilities
- **Role-Based Authentication**: Citizen registration/login and protected Administrator console using Werkzeug password hashing, Flask-Login sessions, and CSRF protection.
- **Civic Issue Reporting**: Image validation (JPG/JPEG/PNG up to 5 MB), interactive Leaflet.js map pin selection, browser geolocation (with explicit user permission), manual coordinate/landmark entry, and unique `CL-YYYYMMDD-XXXXXX` complaint IDs.
- **AI Image Classification (`services/image_classifier.py`)**: Transfer learning pipeline built on `torchvision.models.mobilenet_v2`. When trained weights exist, predicts category + confidence and flags uncertain predictions gracefully. When no trained weights are present, activates an explicit **manual fallback mode** without fabricating predictions or accuracy.
- **Duplicate Issue Detection (`services/duplicate_detector.py`)**: Combines category comparison, Haversine geographic distance, and TF-IDF cosine similarity to alert citizens of nearby matching reports and flag potential duplicates for admins without auto-rejecting submissions.
- **Transparent Priority Recommendation (`services/priority_engine.py`)**: Configurable multi-factor heuristic (category baseline, community support count, unresolved age, and admin severity) with human-readable explanations and admin override support.
- **Community Support System**: One support vote per user per report (enforced at both route and SQLite unique-constraint level) with instant UI updates.
- **Interactive Maps & Real-DB Analytics**: Status color-coded Leaflet.js maps (`Red`=Pending, `Orange`=Under Review, `Blue`=In Progress, `Green`=Resolved, `Grey`=Rejected) and Chart.js dashboards computed directly from SQLite records.

---

## 2. Technology Stack

- **Backend**: Python 3.10+, Flask, Flask-SQLAlchemy, Flask-Login, Flask-WTF (CSRF), Werkzeug, python-dotenv
- **Database**: SQLite (`instance/civiclens.db`)
- **AI / ML**: PyTorch & Torchvision (MobileNetV2 transfer learning), Scikit-learn (TF-IDF, cosine similarity, evaluation metrics), Pandas, NumPy, Pillow
- **Frontend**: HTML5, CSS3, Bootstrap 5, Vanilla JavaScript, Leaflet.js (OpenStreetMap), Chart.js, Lucide Icons

---

## 3. Project Architecture

```mermaid
flowchart LR
    U[Citizen / Admin Browser] --> R[Flask Blueprints: auth, citizen, admin, api]
    R --> S1[services/image_classifier.py]
    R --> S2[services/duplicate_detector.py]
    R --> S3[services/priority_engine.py]
    R --> S4[services/analytics.py]
    R --> DB[(SQLite via SQLAlchemy ORM)]
    R --> UP[uploads/ Controlled File Store]
    ML[ml/train_model.py & evaluate_model.py] --> M[(ml/saved_models/)]
    M --> S1
```

### Folder Layout
```text
CivicLens/
├── app.py                  # Flask app factory, CLI commands, entrypoint
├── config.py               # Environment config, thresholds, priority weights
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── models/                 # SQLAlchemy models (User, Report, Support, ReportHistory, DuplicateFlag)
├── routes/                 # Modular Flask blueprints (auth, citizen, admin, api, utils)
├── services/               # Separate AI/ML, duplicate, priority, and analytics services
├── ml/                     # Training & evaluation scripts, dataset/ and saved_models/
├── templates/              # Responsive Jinja2 templates (public, citizen, admin, errors)
├── static/                 # Custom CSS and Leaflet map utilities
├── uploads/                # Controlled storage for validated report photographs
└── tests/                  # Automated pytest suite covering core workflows
```

---

## 4. Database Schema

1. **`users`**: `id`, `name`, `email` (unique, indexed), `password_hash`, `role` (`citizen` | `admin`), `created_at`.
2. **`reports`**: `id`, `complaint_id` (unique, indexed), `user_id` (FK -> `users.id`), `title`, `description`, `category`, `image_filename`, `location_text`, `latitude`, `longitude`, `status`, `priority`, `priority_reason`, `priority_overridden`, `admin_severity`, `ai_predicted_category`, `ai_confidence`, `ai_status`, `is_demo`, `resolved_at`, `created_at`, `updated_at`.
3. **`supports`**: `id`, `report_id` (FK), `user_id` (FK), `created_at`, with unique constraint `uq_support_report_user` (`report_id`, `user_id`).
4. **`report_history`**: `id`, `report_id` (FK), `admin_id` (FK -> `users.id`), `old_status`, `new_status`, `notes`, `changed_at`.
5. **`duplicate_flags`**: `id`, `new_report_id` (FK), `existing_report_id` (FK), `similarity_score`, `distance_meters`, `combined_score`, `status`, `created_at`.

---

## 5. Setup & Running Locally (Windows / VS Code)

### 1. Create and Activate Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and set a strong, persistent `SECRET_KEY` (required so login sessions survive server restarts):
```powershell
Copy-Item .env.example .env
```
Open `.env` and replace `SECRET_KEY` with a random 32+ character string, for example generated via:
```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

### 4. Initialize Database & Create an Admin Account Safely
SQLite tables are created automatically on startup (`instance/civiclens.db`). To create an administrator without hardcoding passwords in source code:
```powershell
$env:ADMIN_NAME="CivicLens Admin"
$env:ADMIN_EMAIL="admin@civiclens.local"
$env:ADMIN_PASSWORD="YourStrongPasswordHere"
python app.py --init-admin
```
*(Or run `flask --app app init-admin` interactively and enter credentials at the prompt.)*

### 5. Optional: Seed Clearly Labelled Demo Reports
For classroom demonstrations, you can insert 4 clearly labelled demo reports (`is_demo=True`):
```powershell
python app.py --seed-demo
```

### 6. Start the Application
```powershell
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

---

## 6. Feature Readiness & Honest Scope

| Feature / Module | Current Status | Notes / Configuration Required |
|---|---|---|
| Citizen auth, RBAC (`citizen` / `admin`), CSRF, session management | **Fully Working** | Set a persistent `SECRET_KEY` in `.env` before running |
| Civic issue reporting, Pillow image validation, UUID upload store | **Fully Working** | Stores JPG/JPEG/PNG up to 5 MB in `uploads/` |
| Interactive Leaflet maps (OpenStreetMap, color-coded markers, pin picker) | **Fully Working** | Uses browser geolocation (requires HTTPS or `localhost` permission) or manual map click/coordinates |
| Duplicate detection (Haversine + word/char TF-IDF cosine similarity) | **Fully Working** | Thresholds configurable via env vars in `config.py` |
| Community support voting & single-vote enforcement | **Fully Working** | Enforced in route logic and SQLite unique constraint |
| Admin dashboard, status workflow, audit trail, Chart.js analytics | **Fully Working** | Computed live from SQLite `reports` and `report_history` |
| Priority recommendation engine | **Fully Working (Heuristic)** | Transparent configurable weights (`config.py`); explicitly **not** a trained ML model |
| MobileNetV2 image classification inference & training pipeline | **Trained & Active (Starter Dataset)** | Trained on 80 open-license images (16/class) in `ml/dataset/`; held-out val accuracy `56.25%` (`87.50%` full-set eval). Add more real images and re-run `ml/train_model.py` for higher accuracy. |

---

## 7. Dataset Preparation & AI Model Training

Prepare labelled training images inside `ml/dataset/` under the five target folders:
```text
ml/dataset/
├── Pothole/
├── Garbage/
├── Water leakage/
├── Broken streetlight/
└── Other/
```

### Train MobileNetV2
```powershell
python ml/train_model.py --dataset ml/dataset --epochs 10 --batch-size 16
```
This saves `ml/saved_models/civiclens_mobilenetv2.pt`, `class_indices.json`, and `training_summary.json`.

### Evaluate & Generate Confusion Matrix
```powershell
python ml/evaluate_model.py --dataset ml/dataset
```
Outputs overall accuracy, per-class precision/recall/F1, and the confusion matrix (`ml/saved_models/evaluation_report.json`).

> **Model Status & Honest Metrics**: `ml/saved_models/civiclens_mobilenetv2.pt` is trained using MobileNetV2 transfer learning on 80 open-license Wikimedia Commons images (16 per class: 64 train / 16 validation, 12 epochs), achieving `56.25%` held-out validation accuracy and `87.50%` across the full 80-image evaluation set (`ml/saved_models/evaluation_report.json`). For stronger generalization, expand `ml/dataset/` with 100+ diverse images per class and re-run `ml/train_model.py`. If `ml/saved_models/` weights are removed, CivicLens automatically falls back to **Manual Fallback Mode**.

---

## 8. Automated Testing

Run the full `pytest` suite (`tests/test_civiclens.py`, `tests/test_ai_services.py`, and `tests/test_ml_pipeline.py`) covering authentication, image validation, location checks, AI classifier fallback/confident/uncertain modes, duplicate detection, community support, RBAC admin protection, status updates, analytics, responsiveness, SQLite restart persistence, CSRF, and ML training/evaluation:

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

---

## 9. Future Enhancements

- Email or push notifications when an administrator updates a citizen's complaint status.
- Multi-label image classification and bounding-box detection (e.g., YOLO) for multiple issues in one photo.
- Ward/zone boundary GeoJSON overlays on Leaflet maps for municipal routing.
- Automated PDF/CSV monthly audit report exports for administrators.
