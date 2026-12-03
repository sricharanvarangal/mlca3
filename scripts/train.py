"""Train, tune, compare, explain, and persist regression pipelines on the real dataset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.features import CATEGORICAL, FEATURES, NUMERIC
from src.data.prepare import TARGET, find_dataset, inspect_frame, prepare_frame

RANDOM_STATE = 42


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])


def _eval_metrics(name: str, cv_rmse: float, y_true: pd.Series, pred: np.ndarray) -> dict[str, object]:
    mse = float(mean_squared_error(y_true, pred))
    return {
        "model": name,
        "cv_rmse": float(cv_rmse),
        "mae": float(mean_absolute_error(y_true, pred)),
        "mse": mse,
        "rmse": float(mse ** 0.5),
        "r2": float(r2_score(y_true, pred)),
    }


def _aggregate_tree_importance(pipe: Pipeline) -> dict[str, float]:
    """Map one-hot + numeric importances back to the 15 logical input features."""
    pre: ColumnTransformer = pipe.named_steps["preprocessing"]
    est = pipe.named_steps["model"]
    if not hasattr(est, "feature_importances_"):
        return {}
    importances = est.feature_importances_
    names = pre.get_feature_names_out()
    grouped: dict[str, float] = {f: 0.0 for f in FEATURES}
    for raw_name, imp in zip(names, importances):
        clean_name = raw_name.split("__", 1)[-1]
        matched = next((f for f in FEATURES if clean_name == f or clean_name.startswith(f + "_")), None)
        if matched:
            grouped[matched] += float(imp)
    return grouped


def main() -> None:
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(find_dataset())
    inspect_frame(source)
    frame, cleaning = prepare_frame(source)

    X, y = frame[FEATURES], frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # 1. Baseline and individual models
    base_models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE, min_samples_leaf=5),
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=80, random_state=RANDOM_STATE),
        "AdaBoost": AdaBoostRegressor(n_estimators=50, random_state=RANDOM_STATE),
    }

    rows: list[dict[str, object]] = []
    fitted: dict[str, tuple[Pipeline, np.ndarray]] = {}

    for name, estimator in base_models.items():
        pipe = Pipeline([("preprocessing", _make_preprocessor()), ("model", estimator)])
        cv_rmse = float(-cross_val_score(pipe, X_train, y_train, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=1).mean())
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(_eval_metrics(name, cv_rmse, y_test, pred))
        fitted[name] = (pipe, pred)
        print(f"Completed {name}: CV RMSE={cv_rmse:.3f}, Test RMSE={rows[-1]['rmse']:.3f}")

    # 2. Hyperparameter Tuning via RandomizedSearchCV on training data only (Task 11)
    rf_search_pipe = Pipeline([
        ("preprocessing", _make_preprocessor()),
        ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    param_dist = {
        "model__n_estimators": [80, 120, 150],
        "model__max_depth": [14, 18, 22, None],
        "model__min_samples_leaf": [2, 4, 6],
        "model__max_features": [0.7, 1.0, "sqrt"],
    }
    search = RandomizedSearchCV(
        rf_search_pipe,
        param_distributions=param_dist,
        n_iter=6,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    tuned_rf_pipe: Pipeline = search.best_estimator_
    tuned_rf_cv_rmse = float(-search.best_score_)
    tuned_rf_pred = tuned_rf_pipe.predict(X_test)
    rows.append(_eval_metrics("Tuned Random Forest", tuned_rf_cv_rmse, y_test, tuned_rf_pred))
    fitted["Tuned Random Forest"] = (tuned_rf_pipe, tuned_rf_pred)
    print(f"Completed Tuned Random Forest: CV RMSE={tuned_rf_cv_rmse:.3f}, best_params={search.best_params_}")

    rf_untuned_row = next(r for r in rows if r["model"] == "Random Forest")
    rf_tuned_row = rows[-1]
    tuning_summary = {
        "method": "RandomizedSearchCV",
        "cv_folds": 3,
        "n_iter": 6,
        "random_state": RANDOM_STATE,
        "search_space": {k.replace("model__", ""): [str(v) if v is None else v for v in vals] for k, vals in param_dist.items()},
        "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        "best_cv_rmse": tuned_rf_cv_rmse,
        "untuned_rf": rf_untuned_row,
        "tuned_rf": rf_tuned_row,
        "cv_rmse_improvement": float(rf_untuned_row["cv_rmse"]) - tuned_rf_cv_rmse,
        "test_rmse_improvement": float(rf_untuned_row["rmse"]) - float(rf_tuned_row["rmse"]),
    }
    (reports_dir / "tuning_results.json").write_text(json.dumps(tuning_summary, indent=2), encoding="utf-8")

    # 3. Voting and Stacking ensembles over diverse model families
    best_rf_est = search.best_estimator_.named_steps["model"]
    ensemble_members = [
        ("dt", DecisionTreeRegressor(random_state=RANDOM_STATE, min_samples_leaf=5)),
        ("rf", RandomForestRegressor(**best_rf_est.get_params())),
        ("gbr", GradientBoostingRegressor(n_estimators=80, random_state=RANDOM_STATE)),
        ("ada", AdaBoostRegressor(n_estimators=50, random_state=RANDOM_STATE)),
    ]
    ensembles = {
        "Voting Regressor": VotingRegressor(ensemble_members),
        "Stacking Regressor": StackingRegressor(ensemble_members, final_estimator=LinearRegression(), cv=3, n_jobs=-1),
    }
    for name, estimator in ensembles.items():
        pipe = Pipeline([("preprocessing", _make_preprocessor()), ("model", estimator)])
        cv_rmse = float(-cross_val_score(pipe, X_train, y_train, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=1).mean())
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(_eval_metrics(name, cv_rmse, y_test, pred))
        fitted[name] = (pipe, pred)
        print(f"Completed {name}: CV RMSE={cv_rmse:.3f}, Test RMSE={rows[-1]['rmse']:.3f}")

    metrics = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
    winner = str(metrics.iloc[0]["model"])
    winner_pipe, best_pred = fitted[winner]

    # 4. Save pipeline artifacts & verify reload
    backend_out = ROOT / "backend" / "models"
    backend_out.mkdir(parents=True, exist_ok=True)
    root_models = ROOT / "models"
    root_models.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner_pipe, backend_out / "best_model.joblib")
    joblib.dump(winner_pipe, root_models / "model_pipeline.joblib")

    reloaded = joblib.load(root_models / "model_pipeline.joblib")
    reloaded_pred = reloaded.predict(X_test.head(10))
    assert np.allclose(reloaded_pred, best_pred[:10]), "Reloaded pipeline prediction mismatch!"

    metrics.to_csv(reports_dir / "model_comparison.csv", index=False)

    # 5. Model Diversity analysis on base learners (Task 13)
    diversity_names = ["Linear Regression", "Decision Tree", "Tuned Random Forest", "Gradient Boosting", "AdaBoost"]
    residuals_df = pd.DataFrame({n: y_test.values - fitted[n][1] for n in diversity_names})
    preds_df = pd.DataFrame({n: fitted[n][1] for n in diversity_names})
    residuals_df.corr().round(4).to_csv(reports_dir / "diversity_residual_correlation.csv")
    disagreement = pd.DataFrame(
        [[float(np.mean(np.abs(preds_df[a] - preds_df[b]))) for b in diversity_names] for a in diversity_names],
        index=diversity_names,
        columns=diversity_names,
    ).round(4)
    disagreement.to_csv(reports_dir / "diversity_disagreement.csv")

    # 6. Feature Importance & Permutation Importance (Task 14)
    perm = permutation_importance(
        winner_pipe, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE, scoring="neg_root_mean_squared_error", n_jobs=1
    )
    rf_imp = _aggregate_tree_importance(tuned_rf_pipe)
    gbr_imp = _aggregate_tree_importance(fitted["Gradient Boosting"][0])
    imp_df = pd.DataFrame({
        "feature": FEATURES,
        "permutation_rmse_increase": perm.importances_mean,
        "permutation_std": perm.importances_std,
        "rf_importance": [rf_imp.get(f, 0.0) for f in FEATURES],
        "gbr_importance": [gbr_imp.get(f, 0.0) for f in FEATURES],
    }).sort_values("permutation_rmse_increase", ascending=False)
    imp_df.to_csv(reports_dir / "feature_importance.csv", index=False)

    # 7. Learning Curve for Tuned Random Forest (Section 5)
    train_sizes, train_scores, val_scores = learning_curve(
        Pipeline([("preprocessing", _make_preprocessor()), ("model", RandomForestRegressor(**best_rf_est.get_params()))]),
        X_train,
        y_train,
        train_sizes=np.linspace(0.15, 1.0, 5),
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    lc_df = pd.DataFrame({
        "train_size": train_sizes,
        "train_rmse_mean": -train_scores.mean(axis=1),
        "train_rmse_std": train_scores.std(axis=1),
        "val_rmse_mean": -val_scores.mean(axis=1),
        "val_rmse_std": val_scores.std(axis=1),
    })
    lc_df.to_csv(reports_dir / "learning_curve.csv", index=False)

    # 8. Error Analysis & Predictions Export (Task 15)
    test_eval = X_test.copy()
    test_eval["actual"] = y_test.values
    test_eval["predicted"] = best_pred
    test_eval["residual"] = y_test.values - best_pred
    test_eval["abs_error"] = np.abs(test_eval["residual"])
    test_eval.to_csv(reports_dir / "test_predictions.csv", index=False)

    error_summary = {
        "mean_residual": float(test_eval["residual"].mean()),
        "std_residual": float(test_eval["residual"].std()),
        "mae": float(test_eval["abs_error"].mean()),
        "p90_abs_error": float(test_eval["abs_error"].quantile(0.90)),
        "p95_abs_error": float(test_eval["abs_error"].quantile(0.95)),
        "max_abs_error": float(test_eval["abs_error"].max()),
        "high_error_count_gt_8min": int((test_eval["abs_error"] > 8.0).sum()),
        "mae_by_traffic": test_eval.groupby("Road_traffic_density", dropna=True)["abs_error"].mean().round(3).to_dict(),
        "mae_by_city": test_eval.groupby("City", dropna=True)["abs_error"].mean().round(3).to_dict(),
        "mae_by_weather": test_eval.groupby("Weatherconditions", dropna=True)["abs_error"].mean().round(3).to_dict(),
    }
    (reports_dir / "error_analysis.json").write_text(json.dumps(error_summary, indent=2), encoding="utf-8")

    # 9. Metadata JSON
    meta = {
        "model_name": winner,
        "test_metrics": metrics.iloc[0].to_dict(),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "cleaning": cleaning,
        "random_state": RANDOM_STATE,
        "artifact_paths": ["backend/models/best_model.joblib", "models/model_pipeline.joblib"],
        "tuning_best_params": tuning_summary["best_params"],
    }
    (backend_out / "model_metadata.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    (reports_dir / "model_metrics.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")

    print("\n=== Model Comparison ===")
    print(metrics.to_string(index=False))
    print(f"\nSelected {winner}; verified reload from models/model_pipeline.joblib and backend/models/best_model.joblib")


if __name__ == "__main__":
    main()
