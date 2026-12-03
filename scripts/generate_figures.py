"""Generate all EDA, evaluation, explainability, and architecture figures."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.prepare import TARGET, find_dataset, haversine_km

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")


def main() -> None:
    raw = pd.read_csv(find_dataset())
    cleaned = pd.read_csv(ROOT / "data" / "processed" / "deliveries_cleaned.csv")
    metrics = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    div_corr = pd.read_csv(ROOT / "reports" / "diversity_residual_correlation.csv", index_col=0)
    imp = pd.read_csv(ROOT / "reports" / "feature_importance.csv")
    lc = pd.read_csv(ROOT / "reports" / "learning_curve.csv")
    preds = pd.read_csv(ROOT / "reports" / "test_predictions.csv")

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.histplot(cleaned[TARGET], bins=30, kde=True, color="#4d8250", ax=ax)
    ax.axvline(cleaned[TARGET].mean(), color="#c0392b", linestyle="--", label=f"Mean ({cleaned[TARGET].mean():.1f} min)")
    ax.axvline(cleaned[TARGET].median(), color="#2c3e50", linestyle=":", label=f"Median ({cleaned[TARGET].median():.1f} min)")
    ax.set(title="Delivery Time Distribution (Cleaned Dataset, n=41,513)", xlabel="Time Taken (minutes)", ylabel="Order Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Important feature distributions
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    sns.histplot(cleaned["distance_km"], bins=25, color="#5b805c", ax=axes[0, 0])
    axes[0, 0].set(title="Haversine Distance Distribution", xlabel="Distance (km)", ylabel="Count")
    sns.histplot(cleaned["Delivery_person_Ratings"].dropna(), bins=20, color="#3b7a8c", ax=axes[0, 1])
    axes[0, 1].set(title="Courier Rating Distribution", xlabel="Rating (1–5)", ylabel="Count")
    sns.countplot(data=cleaned, x="Road_traffic_density", order=["Low", "Medium", "High", "Jam"], ax=axes[1, 0])
    axes[1, 0].set(title="Road Traffic Density Counts", xlabel="Traffic Density", ylabel="Orders")
    sns.countplot(data=cleaned, x="Weatherconditions", order=cleaned["Weatherconditions"].value_counts().index, ax=axes[1, 1])
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].set(title="Weather Condition Counts", xlabel="Weather", ylabel="Orders")
    fig.suptitle("Key Feature Distributions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_feature_distributions.png", dpi=150)
    plt.close(fig)

    # 3. Feature-target relationships
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
    sns.boxplot(data=cleaned, x="Road_traffic_density", y=TARGET, order=["Low", "Medium", "High", "Jam"], ax=axes[0, 0])
    axes[0, 0].set(title="Delivery Time by Traffic Density", xlabel="Traffic", ylabel="Minutes")
    sns.boxplot(data=cleaned, x="Weatherconditions", y=TARGET, order=cleaned.groupby("Weatherconditions")[TARGET].mean().sort_values().index, ax=axes[0, 1])
    axes[0, 1].tick_params(axis="x", rotation=20)
    axes[0, 1].set(title="Delivery Time by Weather", xlabel="Weather", ylabel="Minutes")
    sns.boxplot(data=cleaned, x="multiple_deliveries", y=TARGET, ax=axes[1, 0])
    axes[1, 0].set(title="Delivery Time by Concurrent Deliveries", xlabel="Multiple Deliveries", ylabel="Minutes")
    hourly = cleaned.groupby("order_hour", as_index=False)[TARGET].mean()
    sns.lineplot(data=hourly, x="order_hour", y=TARGET, marker="o", color="#4d8250", ax=axes[1, 1])
    axes[1, 1].set(title="Average Delivery Time by Order Hour", xlabel="Order Hour (24h)", ylabel="Mean Time (min)")
    fig.suptitle("Feature-Target Relationships", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_feature_target_relationships.png", dpi=150)
    plt.close(fig)

    # 4. Correlation heatmap
    num_df = cleaned.select_dtypes(include=np.number)
    fig, ax = plt.subplots(figsize=(9.5, 7))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, cbar_kws={"label": "Pearson r"})
    ax.set_title("Numeric Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 5. Outlier analysis (raw corrupted distances vs cleaned)
    raw_dist = haversine_km(raw["Restaurant_latitude"], raw["Restaurant_longitude"], raw["Delivery_location_latitude"], raw["Delivery_location_longitude"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.boxplot(x=raw_dist, ax=axes[0], color="#c0392b")
    axes[0].set(title="Raw Coordinate Distances (Includes 431 Outliers > 50 km)", xlabel="Distance (km)")
    sns.boxplot(x=cleaned["distance_km"], ax=axes[1], color="#4d8250")
    axes[1].set(title="Cleaned Distances (n=41,513, 1.5–21.0 km)", xlabel="Distance (km)")
    fig.suptitle("Outlier Inspection: Distance Before vs After Coordinate Filtering", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_outlier_analysis.png", dpi=150)
    plt.close(fig)

    # 6. Model comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = metrics.sort_values("rmse")
    sns.barplot(data=order, y="model", x="rmse", color="#5b805c", ax=axes[0], label="Test RMSE")
    axes[0].set(title="Model Comparison: Test RMSE (Lower is Better)", xlabel="RMSE (minutes)", ylabel="Model")
    axes[0].legend()
    sns.barplot(data=order, y="model", x="r2", color="#3b7a8c", ax=axes[1], label="Test R²")
    axes[1].set(title="Model Comparison: Test R² (Higher is Better)", xlabel="R² Score", ylabel="")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_model_comparison.png", dpi=150)
    plt.close(fig)

    # 7. Learning curve
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(lc["train_size"], lc["train_rmse_mean"], "o-", color="#2c3e50", label="Training RMSE")
    ax.fill_between(lc["train_size"], lc["train_rmse_mean"] - lc["train_rmse_std"], lc["train_rmse_mean"] + lc["train_rmse_std"], alpha=0.15, color="#2c3e50")
    ax.plot(lc["train_size"], lc["val_rmse_mean"], "s-", color="#4d8250", label="3-Fold CV RMSE")
    ax.fill_between(lc["train_size"], lc["val_rmse_mean"] - lc["val_rmse_std"], lc["val_rmse_mean"] + lc["val_rmse_std"], alpha=0.15, color="#4d8250")
    ax.set(title="Learning Curve (Tuned Random Forest)", xlabel="Training Sample Size", ylabel="RMSE (minutes)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_learning_curve.png", dpi=150)
    plt.close(fig)

    # 8. Model diversity heatmap
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(div_corr, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "Residual Correlation"})
    ax.set_title("Model Diversity: Residual Correlation Across Base Learners")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_model_diversity.png", dpi=150)
    plt.close(fig)

    # 9. Feature importance & permutation importance
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    top_perm = imp.sort_values("permutation_rmse_increase", ascending=True)
    axes[0].barh(top_perm["feature"], top_perm["permutation_rmse_increase"], xerr=top_perm["permutation_std"], color="#4d8250")
    axes[0].set(title="Permutation Importance (Winning Stacking Pipeline)", xlabel="RMSE Increase When Shuffled (min)", ylabel="Feature")
    top_rf = imp.sort_values("rf_importance", ascending=True)
    axes[1].barh(top_rf["feature"], top_rf["rf_importance"], color="#3b7a8c")
    axes[1].set(title="Model-Based Importance (Tuned Random Forest)", xlabel="Gini Importance Share", ylabel="")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_feature_importance.png", dpi=150)
    plt.close(fig)

    # 10. Residual analysis
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    sample = preds.sample(min(2500, len(preds)), random_state=42)
    axes[0].scatter(sample["actual"], sample["predicted"], alpha=0.25, s=14, color="#4d8250", label="Test Samples")
    lims = [min(sample["actual"].min(), sample["predicted"].min()), max(sample["actual"].max(), sample["predicted"].max())]
    axes[0].plot(lims, lims, "--", color="#c0392b", label="Ideal y = x")
    axes[0].set(title="Actual vs Predicted Delivery Time", xlabel="Actual (min)", ylabel="Predicted (min)")
    axes[0].legend()
    axes[1].scatter(sample["predicted"], sample["residual"], alpha=0.25, s=14, color="#3b7a8c", label="Residuals")
    axes[1].axhline(0, linestyle="--", color="#c0392b", label="Zero Error")
    axes[1].set(title="Residuals vs Predicted Delivery Time", xlabel="Predicted (min)", ylabel="Residual (Actual - Predicted)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_residual_analysis.png", dpi=150)
    plt.close(fig)

    # 11. Error-case analysis
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    traffic_err = preds.groupby("Road_traffic_density", as_index=False)["abs_error"].mean().sort_values("abs_error")
    sns.barplot(data=traffic_err, x="Road_traffic_density", y="abs_error", color="#5b805c", ax=axes[0])
    axes[0].set(title="Mean Absolute Error by Traffic Density", xlabel="Traffic Density", ylabel="MAE (minutes)")
    sns.histplot(preds["abs_error"], bins=30, color="#d9822b", ax=axes[1])
    axes[1].axvline(preds["abs_error"].quantile(0.95), color="#c0392b", linestyle="--", label=f"95th pct ({preds['abs_error'].quantile(0.95):.1f} min)")
    axes[1].set(title="Absolute Error Distribution (Test Split)", xlabel="|Residual| (minutes)", ylabel="Test Records")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_error_case_analysis.png", dpi=150)
    plt.close(fig)

    # 12. System Architecture diagram at project root
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    boxes = [
        (0.4, 2.8, 2.0, 1.3, "1. Zomato Dataset\n(data/raw/)\n45,584 -> 41,513 rows", "#eef3eb", "#5b805c"),
        (2.8, 2.8, 2.1, 1.3, "2. Prep & Notebook\nsrc/data/prepare.py\nClean + Feature Eng.", "#eef3eb", "#5b805c"),
        (5.3, 2.8, 2.2, 1.3, "3. ML Training & Tuning\n7 Models + Stacking\nmodel_pipeline.joblib", "#e7f1f5", "#3b7a8c"),
        (7.9, 2.8, 1.9, 1.3, "4. FastAPI Backend\n/health, /predict\nHybrid Speed Calib.", "#fff4df", "#b58124"),
        (10.1, 2.8, 1.6, 1.3, "5. React UI\nVite Dashboard\nPrediction + Charts", "#f0f5ed", "#4d8250"),
        (7.9, 0.7, 3.8, 1.2, "SQLite History (predictions.sqlite3)\n& Analytics Cache (deliveries_cleaned.csv)", "#f7f8f5", "#7a8278"),
    ]
    for x, y, w, h, text, fc, ec in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#222822")

    for x1, y1, x2, y2 in [(2.48, 3.45, 2.75, 3.45), (4.98, 3.45, 5.25, 3.45), (7.58, 3.45, 7.85, 3.45), (9.88, 3.45, 10.05, 3.45)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=2, color="#4d574d"))
    ax.annotate("", xy=(8.85, 1.98), xytext=(8.85, 2.75), arrowprops=dict(arrowstyle="<->", lw=1.8, color="#7a8278"))
    ax.text(6.0, 4.7, "Food Delivery Time Prediction System — End-to-End Architecture", ha="center", va="center", fontsize=13, fontweight="bold", color="#222822")
    fig.tight_layout()
    fig.savefig(ROOT / "architecture.png", dpi=150)
    plt.close(fig)
    print(f"Generated 11 report figures in {FIG_DIR} and architecture.png")


if __name__ == "__main__":
    main()
