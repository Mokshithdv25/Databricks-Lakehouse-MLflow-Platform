"""
07_monitor_drift.py — Data Drift & Prediction Monitoring
==========================================================
Monitors the recommendation model in production by detecting:

  1. Data Drift     — Feature distribution shifts (KS test)
  2. Prediction Drift — Score distribution changes
  3. Performance Proxy — Estimated metric degradation

Uses the Kolmogorov-Smirnov test to compare current feature distributions
against the training baseline.

In production, this would run on a schedule (e.g., hourly/daily) and
trigger alerts when drift exceeds thresholds.
"""

import os
import json
import yaml
import numpy as np
import pandas as pd
from datetime import datetime
from scipy import stats
from sklearn.preprocessing import LabelEncoder


def load_config() -> dict:
    """Load pipeline configuration from YAML."""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config",
        "pipeline_config.yaml",
    )
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_gold_features(gold_path: str) -> pd.DataFrame:
    """Load the Gold feature table from Delta into Pandas."""
    from pyspark.sql import SparkSession
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder
        .appName("MonitoringLoader")
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.driver.memory", "4g")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    gold_df = spark.read.format("delta").load(gold_path)
    pandas_df = gold_df.toPandas()
    spark.stop()
    return pandas_df


def simulate_production_data(baseline_df: pd.DataFrame,
                              num_samples: int,
                              rng: np.random.Generator) -> pd.DataFrame:
    """
    Simulate production data with realistic drift.

    Introduces distribution shifts to test monitoring:
      - Temperature/price features: mean shift
      - Interaction counts: variance increase
      - New categorical values
    """
    # Sample from baseline
    production_df = baseline_df.sample(
        n=min(num_samples, len(baseline_df)),
        random_state=42,
        replace=True
    ).copy()

    # --- Inject drift ---

    # Price drift: 15% increase (simulating inflation)
    if "price" in production_df.columns:
        production_df["price"] = production_df["price"] * 1.15

    # Interaction patterns shift: more views, fewer purchases
    if "total_views" in production_df.columns:
        production_df["total_views"] = (
            production_df["total_views"] * rng.uniform(1.1, 1.5, len(production_df))
        ).astype(int)

    if "total_purchases" in production_df.columns:
        production_df["total_purchases"] = (
            production_df["total_purchases"] * rng.uniform(0.5, 0.9, len(production_df))
        ).astype(int)

    # Purchase rate drops (purchase fatigue)
    if "purchase_rate" in production_df.columns:
        production_df["purchase_rate"] = production_df["purchase_rate"] * 0.7

    # Product conversion rate shifts
    if "product_conversion_rate" in production_df.columns:
        production_df["product_conversion_rate"] = (
            production_df["product_conversion_rate"] * rng.uniform(0.6, 1.0, len(production_df))
        )

    # Category popularity redistributes
    if "category_popularity" in production_df.columns:
        production_df["category_popularity"] = (
            production_df["category_popularity"] + rng.normal(0, 50, len(production_df))
        ).clip(lower=0).astype(int)

    return production_df


def compute_drift_report(baseline_df: pd.DataFrame,
                          production_df: pd.DataFrame,
                          numeric_features: list,
                          threshold: float) -> pd.DataFrame:
    """
    Compute feature-level drift using the Kolmogorov-Smirnov test.

    For each numeric feature:
      - KS statistic: Measures the maximum distance between CDFs
      - p-value: Probability that the distributions are the same
      - Drift detected if p-value < threshold

    Returns a DataFrame with drift scores per feature.
    """
    results = []

    for feature in numeric_features:
        if feature not in baseline_df.columns or feature not in production_df.columns:
            continue

        baseline_vals = baseline_df[feature].dropna().values
        production_vals = production_df[feature].dropna().values

        if len(baseline_vals) < 10 or len(production_vals) < 10:
            continue

        # KS Test
        ks_stat, p_value = stats.ks_2samp(baseline_vals, production_vals)

        # Population Statistics Summary
        baseline_mean = np.mean(baseline_vals)
        production_mean = np.mean(production_vals)
        mean_shift_pct = (
            abs(production_mean - baseline_mean) / (abs(baseline_mean) + 1e-8) * 100
        )

        results.append({
            "feature": feature,
            "ks_statistic": round(ks_stat, 4),
            "p_value": round(p_value, 6),
            "drift_detected": p_value < threshold,
            "baseline_mean": round(baseline_mean, 4),
            "production_mean": round(production_mean, 4),
            "mean_shift_pct": round(mean_shift_pct, 2),
            "baseline_std": round(np.std(baseline_vals), 4),
            "production_std": round(np.std(production_vals), 4),
        })

    return pd.DataFrame(results).sort_values("ks_statistic", ascending=False)


def compute_prediction_drift(baseline_df: pd.DataFrame,
                              production_df: pd.DataFrame,
                              feature_cols: list) -> dict:
    """
    Compute prediction distribution drift.

    Simulates model scoring on both baseline and production data,
    then compares the score distributions.
    """
    # Use purchase_rate as a proxy for model score distribution
    if "purchase_rate" in baseline_df.columns and "purchase_rate" in production_df.columns:
        baseline_scores = baseline_df["purchase_rate"].dropna().values
        production_scores = production_df["purchase_rate"].dropna().values

        ks_stat, p_value = stats.ks_2samp(baseline_scores, production_scores)

        return {
            "prediction_ks_statistic": round(ks_stat, 4),
            "prediction_p_value": round(p_value, 6),
            "prediction_drift_detected": bool(p_value < 0.05),
            "baseline_mean_score": round(np.mean(baseline_scores), 4),
            "production_mean_score": round(np.mean(production_scores), 4),
            "score_shift_pct": round(
                abs(np.mean(production_scores) - np.mean(baseline_scores))
                / (abs(np.mean(baseline_scores)) + 1e-8) * 100, 2
            ),
        }

    return {"prediction_drift_detected": False, "note": "No score column available"}


def main():
    """Run the full monitoring pipeline."""
    config = load_config()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gold_path = os.path.join(project_root, config["paths"]["gold"])
    monitor_config = config["monitoring"]
    report_dir = os.path.join(project_root, monitor_config["report_output"])

    rng = np.random.default_rng(99)

    print("=" * 65)
    print("  📊 Data Drift & Prediction Monitoring")
    print("=" * 65)

    # --- Load baseline (training) data ---
    print("\n  📥 Loading Gold feature table as baseline...")
    full_df = load_gold_features(gold_path)

    # Use a sample as baseline reference
    baseline_sample_size = monitor_config.get("baseline_sample_size", 5000)
    baseline_df = full_df.sample(
        n=min(baseline_sample_size, len(full_df)),
        random_state=42,
    )
    print(f"     Baseline sample: {len(baseline_df):,} records")

    # --- Simulate production data with drift ---
    print("\n  🔄 Simulating production data with drift...")
    production_df = simulate_production_data(
        baseline_df,
        num_samples=monitor_config["num_inference_samples"],
        rng=rng,
    )
    print(f"     Production sample: {len(production_df):,} records")

    # --- Identify numeric features ---
    exclude_cols = {"user_id", "product_id", "purchased", "favorite_category",
                    "category", "brand", "age_group", "region", "signup_date"}
    numeric_features = [
        col for col in baseline_df.columns
        if col not in exclude_cols
        and baseline_df[col].dtype in ["float64", "int64", "float32", "int32"]
    ]
    print(f"     Monitoring {len(numeric_features)} numeric features")

    # ============================================================
    # Feature-Level Drift Detection
    # ============================================================
    print("\n  🔍 Computing feature-level drift (KS Test)...")
    drift_report = compute_drift_report(
        baseline_df, production_df,
        numeric_features,
        threshold=monitor_config["drift_threshold"],
    )

    num_drifted = drift_report["drift_detected"].sum()
    total_features = len(drift_report)

    print(f"\n  📊 Drift Report: {num_drifted}/{total_features} features drifted")
    print("-" * 85)
    print(f"  {'Feature':<35s} {'KS Stat':>8s} {'p-value':>10s} {'Drift':>6s} {'Mean Shift%':>12s}")
    print("-" * 85)

    for _, row in drift_report.iterrows():
        drift_flag = "⚠️ YES" if row["drift_detected"] else "   no"
        print(
            f"  {row['feature']:<35s} "
            f"{row['ks_statistic']:>8.4f} "
            f"{row['p_value']:>10.6f} "
            f"{drift_flag:>6s} "
            f"{row['mean_shift_pct']:>11.2f}%"
        )

    # ============================================================
    # Prediction Drift
    # ============================================================
    print("\n  🎯 Computing prediction drift...")
    pred_drift = compute_prediction_drift(
        baseline_df, production_df, numeric_features
    )

    if pred_drift.get("prediction_drift_detected"):
        print(f"     ⚠️  PREDICTION DRIFT DETECTED!")
    else:
        print(f"     ✅ No significant prediction drift")

    for k, v in pred_drift.items():
        print(f"     {k}: {v}")

    # ============================================================
    # Save Monitoring Report
    # ============================================================
    os.makedirs(report_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save drift report CSV
    report_path = os.path.join(report_dir, f"drift_report_{timestamp}.csv")
    drift_report.to_csv(report_path, index=False)
    print(f"\n  💾 Drift report saved: {report_path}")

    # Save summary JSON
    summary = {
        "timestamp": timestamp,
        "baseline_size": len(baseline_df),
        "production_size": len(production_df),
        "features_monitored": total_features,
        "features_drifted": int(num_drifted),
        "drift_rate": round(num_drifted / total_features, 4) if total_features > 0 else 0,
        "drift_threshold": monitor_config["drift_threshold"],
        "prediction_drift": pred_drift,
        "top_drifted_features": drift_report[drift_report["drift_detected"]][
            ["feature", "ks_statistic", "mean_shift_pct"]
        ].to_dict(orient="records"),
        "recommendation": (
            "RETRAIN RECOMMENDED" if num_drifted / total_features > 0.3
            else "MONITOR — drift is within acceptable limits"
        ),
    }

    summary_path = os.path.join(report_dir, f"monitoring_summary_{timestamp}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  💾 Summary saved  : {summary_path}")

    # ============================================================
    # Final Assessment
    # ============================================================
    print("\n" + "=" * 65)
    drift_pct = num_drifted / total_features * 100 if total_features > 0 else 0
    if drift_pct > 30:
        print("  🔴 HIGH DRIFT — Model retraining recommended!")
    elif drift_pct > 15:
        print("  🟡 MODERATE DRIFT — Monitor closely, consider retraining.")
    else:
        print("  🟢 LOW DRIFT — Model performance likely stable.")

    print(f"     Drift rate: {drift_pct:.1f}% of features shifted")
    print("=" * 65)
    print("\n  ✅ Monitoring pipeline complete!")


if __name__ == "__main__":
    main()
