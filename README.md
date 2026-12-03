# Food Delivery Time Prediction System

An end-to-end machine learning application (CSE305 CA4) for estimating food delivery duration from historical Zomato operations data, combining a leakage-safe ensemble pipeline with FastAPI and a React dashboard.

![System Architecture](architecture.png)

## Key Highlights & Verified Results

- **Dataset:** Zomato Delivery Operations Analytics CSV (`data/raw/Zomato Dataset.csv`), cleaned from `45,584` raw records to `41,513` validated rows (`data/processed/deliveries_cleaned.csv`) by removing `4,071` placeholder `(0, 0)` and sign-flipped (`> 50 km`) coordinate anomalies.
- **Models & Tuning:** Compares 8 regression pipelines (`Linear Regression`, `Decision Tree`, `Random Forest`, `RandomizedSearchCV`-tuned `Random Forest`, `Gradient Boosting`, `AdaBoost`, `Voting Regressor`, and `Stacking Regressor`) using 3-fold CV on the 80% training split (`33,210` rows) and an untouched 20% test split (`8,303` rows).
- **Selected Model (`Stacking Regressor`):** `CV RMSE = 3.921 min`, `Test MAE = 3.085 min`, `Test RMSE = 3.866 min`, `Test R² = 0.8286`.
- **Explainability, Diversity & Error Analysis:** Generates residual correlation matrices, permutation & Gini feature importances, learning curves, residual diagnostics, and 11 figures in `reports/figures/`.
- **Hybrid Speed Calibration (`src/models/hybrid.py`):** Anchors the ML pipeline at `5.0 km` and scales road travel time by urban two-wheeler speeds (`Low`, `Medium`, `High`, `Jam`, vehicle, weather, city) while transparently returning the raw ML baseline.

## Windows Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run Data Preparation, Training, and Figures

```powershell
# Inspect or clean dataset
python -m src.data.prepare --inspect-only
python -m src.data.prepare

# Train 8 models, run RandomizedSearchCV, diversity/importance/error analysis, and export pipeline
python scripts/train.py

# Generate all 11 report figures and architecture.png
python scripts/generate_figures.py
```

Outputs are written to `models/model_pipeline.joblib`, `backend/models/best_model.joblib`, `reports/*.csv`, `reports/*.json`, and `reports/figures/*.png`.

## Run the Web Application

**Terminal 1 — FastAPI Backend:**
```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
- Health check: `GET http://127.0.0.1:8000/health` (and `/api/health`)
- Prediction: `POST http://127.0.0.1:8000/predict` (and `/api/predict`)
- Swagger docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — React Frontend:**
```powershell
cd frontend
npm install
npm run dev
```
- Open `http://localhost:5173` (set `$env:VITE_API_URL` if running the API on another host/port).

## Deployment Notes

For cloud deployment:
- **Backend:** Build with `pip install -r requirements.txt` and start `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT` (ensuring `models/model_pipeline.joblib` or `backend/models/best_model.joblib` is mounted/deployed).
- **Frontend:** Run `npm run build` inside `frontend/` with `VITE_API_URL=<deployed-backend-url>` and serve `frontend/dist/`.

## Verification & Notebook

- **Automated tests:** `python -m pytest -v`
- **Executed notebook:** [notebooks/food_delivery_time_prediction.ipynb](notebooks/food_delivery_time_prediction.ipynb)
- **Technical report & Viva prep:** [docs/project_report.md](docs/project_report.md), [docs/project_report.docx](docs/project_report.docx), [docs/viva_questions.md](docs/viva_questions.md)
