# Project implementation plan

## Phase 1 — Repository inspection and setup
- [x] Inspect the workspace and establish modular `src/`, `backend/`, `frontend/`, `notebooks/`, `reports/`, `docs/`, and `tests/` structure.
- [x] Create Windows setup instructions, dependency files, and `.gitignore` rules.
- [x] Document planned implementation phases and acceptance criteria.

## Phase 2 — Dataset preparation
- [x] Implement dataset discovery and CSV loading with clear missing-file errors.
- [x] Inspect and report actual columns, types, shape, missing values, duplicates, and sample records.
- [x] Clean column names, coerce numeric fields, filter placeholder `(0, 0)` and `> 50 km` coordinate outliers, clamp invalid ratings/ages, and normalize categorical text.
- [x] Engineer Haversine straight-line distance and order hour/day/weekend/peak/festival features (including Excel fractional-day timestamps).
- [x] Run pipeline against real Zomato CSV (`45,584 → 41,513` clean rows) and save `data/processed/deliveries_cleaned.csv`.

## Phase 3 — Exploratory analysis and machine learning
- [x] Build and execute `notebooks/food_delivery_time_prediction.ipynb` covering all 33 CA4 sections and visualizations.
- [x] Add leakage-safe preprocessing, train/test split, baseline + 7 regressors, `RandomizedSearchCV` tuning, Voting & Stacking ensembles, model diversity, permutation/tree importance, learning curve, and error analysis.
- [x] Persist complete fitted pipeline (`models/model_pipeline.joblib` and `backend/models/best_model.joblib`) with reload verification.

## Phase 4 — FastAPI backend
- [x] Add validated `/health`, `/predict`, `/api/health`, `/api/predict`, `/api/predict/batch`, `/api/model-info`, cached `/api/analytics/*`, and SQLite `/api/history` endpoints.
- [x] Load the saved trained pipeline once at startup; return HTTP 503 if absent.
- [x] Implement hybrid urban speed calibration (`src/models/hybrid.py`) with transparent ML baseline reporting.

## Phase 5 — React frontend
- [x] Build Overview, Predict delivery, Analytics, Model performance (8-model comparison), History, and Settings views connected to live API responses.

## Phase 6 — Integration and verification
- [x] Verify end-to-end integration with `pytest` (`tests/test_app.py`) and Vite production build (`npm run build`).
- [x] Generate all 11 report figures (`reports/figures/`) and `architecture.png`.

## Phase 7 — Academic documentation and delivery
- [x] Complete `docs/project_report.md`, `docs/project_report.docx`, `docs/viva_questions.md`, and `README.md` with measured experimental results and references.
- [x] Initialize local Git repository for versioned reproducibility.
