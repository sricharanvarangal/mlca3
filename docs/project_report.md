# Food Delivery Time Prediction System Using Machine Learning

## 1. Project Title
**Food Delivery Time Prediction System Using Machine Learning** (CSE305 — Machine Learning Fundamentals, CA4 Final Project)

## 2. Abstract
Accurate delivery time estimation is central to customer satisfaction and courier dispatch planning in on-demand food logistics. This project builds an end-to-end, leakage-safe machine learning system trained on the real Zomato Delivery Operations Analytics dataset (`45,584` raw records; `41,513` cleaned records after filtering placeholder `(0, 0)` and sign-flipped coordinate outliers). Eight regression configurations—spanning Linear Regression, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, `RandomizedSearchCV`-tuned Random Forest, Voting Regressor, and Stacking Regressor—were compared using 3-fold cross-validation (`random_state=42`) and an untouched 20% test split (`8,303` rows). The selected `Stacking Regressor` achieved **3-fold CV RMSE of 3.921 minutes**, **test MAE of 3.085 minutes**, **test RMSE of 3.866 minutes**, and **R² of 0.8286**. To correct a flat distance plateau in the underlying Kaggle CSV above 10 km, the production FastAPI service pairs the persisted ML pipeline (`models/model_pipeline.joblib` / `backend/models/best_model.joblib`) with an urban two-wheeler speed calibration layer and serves predictions to an interactive React dashboard.

## 3. Problem Statement
Static delivery-time averages fail to reflect interacting operational conditions such as road traffic congestion, severe weather, multi-order batching, courier performance, and peak meal hours. The objective is to predict continuous delivery duration (`Time_taken (min)`) at order placement time and deliver an explainable, validated, and usable web application.

## 4. Objectives
- Audit, clean, and validate real food delivery records without introducing target leakage.
- Engineer geographic (`distance_km`) and temporal (`order_hour`, `order_day`, `is_weekend`, `is_peak_hour`, `is_festival`) features.
- Compare individual, boosting, bagging, tuned, and stacking regression models on consistent splits.
- Quantify model diversity, feature/permutation importance, learning curves, and residual error patterns.
- Persist the complete preprocessing + model pipeline (`model_pipeline.joblib`) and expose it through a FastAPI backend (`/health`, `/predict`, `/api/*`) and React frontend.

## 5. Domain and Real-World Context
In urban last-mile food delivery (e.g., Zomato, Swiggy, Rapido-style two-wheeler fleets), customers expect realistic arrival estimates before placing an order, while dispatch teams balance batching (`multiple_deliveries`) against SLA delays. Historical records capture courier ratings, traffic tiers, weather, and city categories, whereas real-world road speeds govern how additional route kilometers translate into travel minutes.

## 6. Dataset Source and Description
- **Source:** Zomato Delivery Operations Analytics Dataset (Kaggle, `saurabhbadole/zomato-delivery-operations-analytics-dataset`), stored at `data/raw/Zomato Dataset.csv`.
- **Raw Volume:** `45,584` rows × `20` columns; zero exact duplicate rows.
- **Target Variable:** `Time_taken (min)` (continuous integer/float ranging from `10` to `54` minutes; mean `26.29` min, median `26.0` min).
- **Cleaned Volume:** `41,513` rows (`33,210` train / `8,303` test) after removing `4,071` invalid coordinate rows.

## 7. Feature Description
The final feature contract (`src/data/features.py`) contains **15 predictors** (10 numeric, 5 categorical):

| Feature | Type | Origin | Description |
|---|---|---|---|
| `Delivery_person_Age` | Numeric | Raw (bounds `[18, 80]`) | Courier age in years |
| `Delivery_person_Ratings` | Numeric | Raw (bounds `[1.0, 5.0]`) | Courier historical rating |
| `distance_km` | Numeric | Engineered (Haversine) | Great-circle distance (`1.47–20.97` km) |
| `Vehicle_condition` | Numeric | Raw (`0–3`) | Vehicle condition rating |
| `multiple_deliveries` | Numeric | Raw (`0–3`) | Concurrent deliveries assigned |
| `is_festival` | Numeric (binary) | Engineered | Festival indicator (`1` Yes, `0` No) |
| `order_hour` | Numeric | Engineered | Order hour (`0–23`) |
| `order_day` | Numeric | Engineered | Day of week (`0=Mon` .. `6=Sun`) |
| `is_weekend` | Numeric (binary) | Engineered | Weekend flag (`1` Sat/Sun, `0` weekday) |
| `is_peak_hour` | Numeric (binary) | Engineered | Lunch (`11–14`) or dinner (`18–21`) rush |
| `Weatherconditions` | Categorical | Raw (6 classes) | Sunny, Cloudy, Windy, Fog, Sandstorms, Stormy |
| `Road_traffic_density` | Categorical | Raw (4 classes) | Low, Medium, High, Jam |
| `Type_of_order` | Categorical | Raw (4 classes) | Meal, Snack, Drinks, Buffet |
| `Type_of_vehicle` | Categorical | Raw (4 classes) | motorcycle, scooter, electric_scooter, bicycle |
| `City` | Categorical | Raw (3 classes) | Urban, Metropolitian, Semi-Urban |

## 8. Data Quality Analysis
Inspection of `Zomato Dataset.csv` (`src/data/prepare.py`) uncovered four concrete quality anomalies:
1. **Placeholder `(0.0, 0.0)` restaurant coordinates:** `3,640` rows had `Restaurant_latitude = 0.0, Restaurant_longitude = 0.0`.
2. **Sign-flipped latitude/longitude outliers:** `431` rows had negative `Restaurant_latitude` paired with positive delivery coordinates, yielding bogus distances up to `19,692.7 km`.
3. **Out-of-range courier attributes:** `53` rows had `Delivery_person_Ratings = 6.0` (above the 5.0 scale) and `38` rows had `Delivery_person_Age < 18`.
4. **Mixed timestamp encodings:** `4,068` rows stored `Time_Orderd` as Excel fractional days (`0.375`–`1.0`) rather than `HH:MM`, initially inflating missing `order_hour` counts to `5,039`.

Supporting fractional-day parsing reduced missing `order_hour` values from `5,039` to `1,325`. Filtering placeholder `(0, 0)` and `> 50 km` coordinate rows removed `4,071` corrupted records, leaving `41,513` validated rows (`reports/figures/05_outlier_analysis.png`).

## 9. Exploratory Data Analysis (EDA)
Generated plots in `reports/figures/` (`01_target_distribution.png` to `05_outlier_analysis.png`) show:
- **Target distribution:** `Time_taken (min)` spans `10–54` minutes with a slight right tail during congested hours.
- **Traffic & weather effects:** Mean duration rises sharply from `Low` (`21.3 min`) to `Medium` (`26.7 min`), `High` (`27.2 min`), and `Jam` (`31.2 min`). Adverse conditions (`Fog`, `Cloudy`) exhibit higher durations than `Sunny`.
- **Temporal & batching patterns:** Peak dinner hours (`19:00–21:00`) average `~31.2 min` compared to `~19.5 min` in the morning (`08:00–10:00`), and concurrent `multiple_deliveries` monotonically increase duration.
- **Dataset plateau limitation:** Across valid coordinates, empirical mean duration increases from `21.4 min` (`0–4 km`) to `24.2 min` (`4–10 km`) and jumps at `10 km` to `~29.8 min`, remaining flat between `10 km` and `21 km` (`~23.8 min` around both `5 km` and `9 km`).

## 10. Preprocessing
To prevent data leakage, all preprocessing is encapsulated inside a scikit-learn `ColumnTransformer` fitted exclusively on `X_train` (`33,210` rows, 80/20 split, `random_state=42`):
- **Numeric pipeline:** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
- **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.

## 11. Feature Engineering
`src/data/prepare.py` computes:
- `distance_km` via the great-circle Haversine formula (documented as straight-line, not road distance).
- `order_hour`, `order_day`, `is_weekend`, and `is_peak_hour` (`11 <= hour < 15` or `18 <= hour < 22`) from `Order_Date` and `Time_Orderd` (supporting 24h, 12h, and Excel fractional-day formats).
- `is_festival` normalized to nullable binary `1.0`/`0.0`.

## 12. Feature Selection
- **Retained (15 features):** All operational, courier, temporal, and distance features available at order placement.
- **Excluded:** Identifiers (`ID`, `Delivery_person_ID`), raw lat/lon coordinates (replaced by `distance_km`), raw date/time strings (`Order_Date`, `Time_Orderd`), and `Time_Order_picked` (excluded to prevent target/post-order leakage).

## 13. Machine Learning Models
Eight regression pipelines were trained and evaluated (`scripts/train.py`):
1. **Linear Regression (Baseline):** Fast interpretable linear benchmark; underfits non-linear interactions (`R² = 0.5889`).
2. **Decision Tree (`min_samples_leaf=5`):** Captures non-linear thresholds cleanly (`R² = 0.7530`), higher variance than ensembles.
3. **Random Forest (`n_estimators=100, min_samples_leaf=2`):** Bagged ensemble reducing variance (`R² = 0.8207`).
4. **Tuned Random Forest (`RandomizedSearchCV`):** Depth-regularized ensemble (`R² = 0.8286`).
5. **Gradient Boosting (`n_estimators=80`):** Sequential residual boosting (`R² = 0.7624`).
6. **AdaBoost (`n_estimators=50`):** Weighted stagewise boosting (`R² = 0.5961`).
7. **Voting Regressor:** Equal-weight average of Decision Tree, Tuned Random Forest, Gradient Boosting, and AdaBoost (`R² = 0.7986`).
8. **Stacking Regressor (Selected):** Meta-learned `LinearRegression` over 3-fold out-of-fold predictions from the four diverse base estimators (`R² = 0.8286`).

## 14. Model Comparison
Full results from `reports/model_comparison.csv` (`reports/figures/06_model_comparison.png`):

| Model | 3-Fold CV RMSE (min) | Test MAE (min) | Test MSE (min²) | Test RMSE (min) | Test R² |
|---|---:|---:|---:|---:|---:|
| **Stacking Regressor** | **3.9212** | **3.0847** | **14.9493** | **3.8664** | **0.8286** |
| Tuned Random Forest | 3.9264 | 3.0820 | 14.9574 | 3.8675 | 0.8286 |
| Random Forest (Untuned) | 4.0365 | 3.1390 | 15.6440 | 3.9552 | 0.8207 |
| Voting Regressor | 4.2528 | 3.3426 | 17.5715 | 4.1918 | 0.7986 |
| Gradient Boosting | 4.5828 | 3.6260 | 20.7273 | 4.5527 | 0.7624 |
| Decision Tree | 4.6936 | 3.5726 | 21.5447 | 4.6416 | 0.7530 |
| AdaBoost | 5.9278 | 4.8297 | 35.2364 | 5.9360 | 0.5961 |
| Linear Regression | 6.0692 | 4.7446 | 35.8694 | 5.9891 | 0.5889 |

## 15. Cross-Validation
All models were evaluated with 3-fold `KFold(n_splits=3, shuffle=True, random_state=42)` strictly on `X_train` (`33,210` rows). Cross-validation RMSE aligns closely with untouched test RMSE (`3.921` CV vs `3.866` test for Stacking; `3.926` CV vs `3.867` test for Tuned RF), confirming stability without overfitting. The learning curve (`reports/figures/07_learning_curve.png`) confirms steady validation improvement from `4.288 min` at `3,321` samples to `3.926 min` at `22,140` samples (`±0.014` std).

## 16. Hyperparameter Tuning
`RandomizedSearchCV` (`n_iter=6`, 3-fold CV, `scoring="neg_root_mean_squared_error"`, `random_state=42`) searched over `n_estimators` (`[80, 120, 150]`), `max_depth` (`[14, 18, 22, None]`), `min_samples_leaf` (`[2, 4, 6]`), and `max_features` (`[0.7, 1.0, "sqrt"]`) on `X_train` only (`reports/tuning_results.json`):
- **Best parameters:** `n_estimators=120`, `max_depth=14`, `min_samples_leaf=4`, `max_features=0.7`.
- **Improvement:** CV RMSE improved by **0.1101 min** (`4.0365` → `3.9264`) and held-out test RMSE improved by **0.0878 min** (`3.9552` → `3.8675`) because bounding `max_depth=14` and `min_samples_leaf=4` curtailed overfitting on noisy leaf splits.

## 17. Ensemble Learning
The project satisfies all ensemble criteria: **Random Forest** (bagging), **Gradient Boosting** and **AdaBoost** (two boosting methods), plus **Voting** and **Stacking**. While equal-weight `Voting Regressor` (`RMSE 4.192`) is pulled down by weaker `AdaBoost` and `Decision Tree` predictions, `Stacking Regressor` learns optimal linear meta-weights via out-of-fold CV predictions and achieves the best overall CV and test RMSE (`3.8664 min`).

## 18. Model Diversity
Residual correlation analysis across base learners (`reports/diversity_residual_correlation.csv`, `reports/figures/08_model_diversity.png`) demonstrates genuine error diversity:
- `Linear Regression` vs `Decision Tree`: `r = 0.4954`
- `Decision Tree` vs `AdaBoost`: `r = 0.5172`
- `Linear Regression` vs `Tuned Random Forest`: `r = 0.6089`
- `Tuned Random Forest` vs `AdaBoost`: `r = 0.6380`
- `Tuned Random Forest` vs `Gradient Boosting`: `r = 0.8224`

Because distinct model families (linear, single-tree, bagged trees, gradient-boosted, adaptive-boosted) make partially uncorrelated errors, stacking them lowers variance and bias simultaneously.

## 19. Explainability and Feature Importance
Both permutation importance (5 repeats on `X_test` with the winning Stacking pipeline) and model-based Gini importance (`Tuned Random Forest` & `Gradient Boosting`) were computed (`reports/feature_importance.csv`, `reports/figures/09_feature_importance.png`):
- **Top features by permutation RMSE increase:** `Weatherconditions` (`+2.98 min`), `Road_traffic_density` (`+2.89 min`), `distance_km` (`+2.54 min`), `Delivery_person_Ratings` (`+2.21 min`), `Delivery_person_Age` (`+2.00 min`), `Vehicle_condition` (`+1.64 min`), and `multiple_deliveries` (`+1.01 min`).
- **Plain-language summary:** Weather disruptions, road congestion, route distance, courier rating/experience, vehicle condition, and multi-order batching carry the strongest predictive signal. These relationships indicate predictive association in historical records—not causal proof.

## 20. Error Analysis
Residual inspection on all `8,303` held-out test records (`reports/error_analysis.json`, `reports/figures/10_residual_analysis.png`, `11_error_case_analysis.png`) shows:
- **Zero-centered residuals:** Mean residual `+0.071 min`, std `3.866 min`, 90th-percentile absolute error `6.15 min`, 95th-percentile `7.33 min`, max `20.40 min`, with `281` cases exceeding `8.0 min`.
- **Segment breakdown:** `Low` traffic achieves `MAE 2.589 min` vs `Jam` (`MAE 3.445 min`); `Semi-Urban` records have the highest segment error (`MAE 4.513 min`) due to scarce training representation (`~164` rows total). High-error cases reflect unobserved kitchen preparation delays and dataset noise.

## 21. Final Model Selection
**Selected Model:** `Stacking Regressor` (`models/model_pipeline.joblib` / `backend/models/best_model.joblib`). It achieved the lowest 3-fold CV RMSE (`3.9212 min`), highest held-out `R²` (`0.8286`), and lowest test `RMSE` (`3.8664 min`), while remaining fast enough for sub-50 ms single-order API inference.

## 22. ML Pipeline and Model Persistence
The complete fitted `Pipeline(steps=[("preprocessing", ColumnTransformer), ("model", StackingRegressor)])` is exported with `joblib.dump` to both `models/model_pipeline.joblib` and `backend/models/best_model.joblib` (with metadata in `backend/models/model_metadata.json`). Reload verification in `scripts/train.py` and the notebook confirms bit-consistent predictions against `X_test`.

## 23. Backend API Architecture
`backend/app/main.py` implements a FastAPI service loading the `.joblib` pipeline once at startup (never retraining per request):
- `GET /health` & `GET /api/health`: liveness and `model_loaded` flag.
- `POST /predict` & `POST /api/predict`: Pydantic-validated prediction returning structured JSON (`predicted_time_minutes`, `estimated_time_display`, `model_name`, `estimation_mode`, `ml_baseline_minutes`, `travel_minutes`, `prep_and_handover_minutes`, `estimated_speed_kmh`, `warning`).
- `POST /api/predict/batch`, `GET /api/model-info`, `GET /api/history` (SQLite persistence), `GET /api/analytics/summary`, and `GET /api/analytics/distributions` (cached in-memory).
- **Hybrid Speed Calibration (`src/models/hybrid.py`):** Anchors the ML pipeline at `5.0 km` to extract non-travel prep/dispatch time and scales travel duration by urban two-wheeler speeds (`Low: 32 km/h`, `Medium: 26 km/h`, `High: 21 km/h`, `Jam: 17 km/h`) so longer routes increase monotonically while preserving transparent raw ML reporting.

## 24. Frontend UI
Built with React 18, Vite, Recharts, and Lucide icons (`frontend/src/App.jsx`, `frontend/src/style.css`):
- **Pages:** `Overview` (KPI cards, distribution area chart, quick estimate, recent predictions), `Predict delivery` (14 validated inputs with inline error formatting and breakdown display), `Analytics` (duration, traffic, weather, vehicle charts), `Model performance` (winner cards + 8-model comparison table), `History`, and `Settings`.

## 25. Frontend–Backend–ML Integration
End-to-end flow: User input in React → `POST /api/predict` → Pydantic `DeliveryInput` validation → `predict_hybrid_batch()` calling the loaded `StackingRegressor` pipeline → SQLite history insert → structured JSON response → rendered ETA card and updated History tab. Verified with `pytest` (`TestClient` integration tests) and live `uvicorn` + `vite` checks.

## 26. Deployment
The application runs locally via `uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` and `npm run dev` (or `npm run build` static bundle) in `frontend/`, with `VITE_API_URL` configurable for cloud deployments (e.g., Render/Railway for FastAPI and Vercel/Netlify for Vite). Full setup and run steps are documented in `README.md`.

## 27. Results and Interpretation
Cleaning corrupted coordinates and tuning Random Forest lifted Stacking test `R²` from `0.8175` (`RMSE 4.012 min`) to **`0.8286` (`RMSE 3.866 min`, `MAE 3.085 min`)**. In real-world terms, average pure-ML error is just over 3 minutes on held-out Zomato orders, and the hybrid calibration ensures realistic, monotonic ETA scaling across distances (`5 km` → `25.8 min`, `9 km` → `40.6 min`, `20 km` → `81.5 min` in evening `Jam` traffic).

## 28. Limitations
- Straight-line Haversine distance approximates rather than matches true road-network route length.
- No live traffic, weather, or kitchen queue feeds are connected.
- The Kaggle Zomato dataset contains plateaued durations above `10 km` and no valid records beyond `21.0 km` (addressed via hybrid speed calibration and explicit `> 21 km` warnings).
- Sparse `Semi-Urban` sample count (`164` rows) limits precision in semi-urban zones.

## 29. Future Improvements
- Integrate OpenStreetMap OSRM or commercial routing APIs for turn-by-turn road distance.
- Incorporate live restaurant kitchen prep-time telemetry and dynamic traffic feeds.
- Add quantile regression / conformal prediction intervals for ETA confidence ranges.
- Implement automated data-drift monitoring and scheduled retraining pipelines.

## 30. Conclusion
The Food Delivery Time Prediction System demonstrates the full ML engineering lifecycle: thorough data quality auditing, leakage-safe preprocessing, multi-family model comparison, `RandomizedSearchCV` tuning, ensemble stacking, model diversity analysis, permutation/tree explainability, error analysis, pipeline persistence, FastAPI deployment, React integration, and automated testing.

## 31. References
1. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
2. Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*. Annals of Statistics, 29(5), 1189–1232.
3. Wolpert, D. H. (1992). *Stacked Generalization*. Neural Networks, 5(2), 241–259.
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
5. Badole, S. *Zomato Delivery Operations Analytics Dataset*. Kaggle. https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset
6. FastAPI & Pydantic Documentation. https://fastapi.tiangolo.com/
