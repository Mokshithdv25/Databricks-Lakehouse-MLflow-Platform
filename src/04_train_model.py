"""
04_train_model.py — Two-Stage Recommendation Model Training
=============================================================
Implements the classic two-stage recommendation architecture:

  Stage 1: Candidate Generation (heuristic-based)
    - Popular items globally
    - Items from user's preferred categories

  Stage 2: Ranking Model (XGBoost)
    - Predicts probability_of_purchase for each candidate
    - Hyperparameter search with MLflow tracking
    - Logs metrics: AUC-ROC, Precision@K, Recall@K, NDCG@K

All experiments are tracked in MLflow with full reproducibility.
"""

import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import yaml
import warnings
import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, average_precision_score,
    classification_report, f1_score, log_loss
)
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)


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
    """
    Load the Gold feature table from Delta into Pandas.
    Uses PySpark to read Delta, then converts to Pandas for sklearn/xgboost.
    """
    from pyspark.sql import SparkSession
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder
        .appName("LoadGoldFeatures")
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


def candidate_generation(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Stage 1: Candidate Generation.

    Filters the full user-product interaction space to a manageable set
    of candidates using heuristic rules:
      1. Top-K globally popular products (by interaction count)
      2. Top-K products from user's preferred categories

    In production, this would use ANN (approximate nearest neighbor) or
    collaborative filtering. We use heuristics here for interpretability.
    """
    cg_config = config["training"]["candidate_generation"]
    top_k_popular = cg_config["top_k_popular"]

    print(f"\n  🎯 Candidate Generation")
    print(f"     Input pairs     : {len(df):,}")

    # All products are already in our Gold table as interaction pairs,
    # so this is effectively a post-hoc filter showing how candidate
    # generation would reduce the ranking space.

    # Identify top popular products
    product_popularity = (
        df.groupby("product_id")["interaction_count"]
        .sum()
        .nlargest(top_k_popular)
        .index.tolist()
    )

    # Keep pairs where product is popular OR user has category affinity
    is_popular = df["product_id"].isin(product_popularity)
    has_category_affinity = df["user_views_in_category"] > 0

    candidates = df[is_popular | has_category_affinity].copy()
    print(f"     Candidates after: {len(candidates):,}")
    print(f"     Reduction       : {1 - len(candidates)/len(df):.1%}")

    return candidates


def compute_ndcg_at_k(y_true: np.ndarray, y_scores: np.ndarray,
                      user_ids: np.ndarray, k: int) -> float:
    """
    Compute NDCG@K averaged across users.

    NDCG (Normalized Discounted Cumulative Gain) measures ranking quality
    by weighting relevant items higher when they appear earlier in the list.
    """
    unique_users = np.unique(user_ids)
    ndcg_scores = []

    for user in unique_users:
        mask = user_ids == user
        if mask.sum() < 2:
            continue

        user_true = y_true[mask]
        user_scores = y_scores[mask]

        # Sort by predicted score (descending)
        sorted_indices = np.argsort(-user_scores)
        sorted_true = user_true[sorted_indices][:k]

        # DCG
        discounts = np.log2(np.arange(len(sorted_true)) + 2)
        dcg = np.sum(sorted_true / discounts)

        # Ideal DCG
        ideal_sorted = np.sort(user_true)[::-1][:k]
        ideal_dcg = np.sum(ideal_sorted / np.log2(np.arange(len(ideal_sorted)) + 2))

        if ideal_dcg > 0:
            ndcg_scores.append(dcg / ideal_dcg)

    return np.mean(ndcg_scores) if ndcg_scores else 0.0


def compute_precision_recall_at_k(y_true: np.ndarray, y_scores: np.ndarray,
                                   user_ids: np.ndarray, k: int) -> tuple:
    """
    Compute Precision@K and Recall@K averaged across users.

    Precision@K: Of the top K recommended items, how many are relevant?
    Recall@K: Of all relevant items, how many are in the top K?
    """
    unique_users = np.unique(user_ids)
    precisions = []
    recalls = []

    for user in unique_users:
        mask = user_ids == user
        if mask.sum() < 2:
            continue

        user_true = y_true[mask]
        user_scores = y_scores[mask]

        # Top K by predicted score
        top_k_indices = np.argsort(-user_scores)[:k]
        top_k_true = user_true[top_k_indices]

        relevant = user_true.sum()
        if relevant == 0:
            continue

        precision = top_k_true.sum() / k
        recall = top_k_true.sum() / relevant

        precisions.append(precision)
        recalls.append(recall)

    return (
        np.mean(precisions) if precisions else 0.0,
        np.mean(recalls) if recalls else 0.0,
    )


def prepare_features(df: pd.DataFrame) -> tuple:
    """
    Prepare features for XGBoost training.

    Handles:
      - Dropping ID columns
      - Label encoding categorical features
      - Separating features and target
    """
    # Columns to exclude from features
    drop_cols = ["user_id", "product_id", "purchased", "signup_date"]
    categorical_cols = ["favorite_category", "category", "brand",
                        "age_group", "region"]

    # Encode categoricals
    label_encoders = {}
    df_encoded = df.copy()
    for col_name in categorical_cols:
        if col_name in df_encoded.columns:
            le = LabelEncoder()
            df_encoded[col_name] = df_encoded[col_name].fillna("unknown")
            df_encoded[col_name] = le.fit_transform(df_encoded[col_name].astype(str))
            label_encoders[col_name] = le

    feature_cols = [c for c in df_encoded.columns if c not in drop_cols]
    X = df_encoded[feature_cols].values
    y = df_encoded["purchased"].values

    return X, y, feature_cols, label_encoders


def train_ranking_model(X_train, y_train, X_test, y_test,
                        test_user_ids, feature_names, config):
    """
    Stage 2: Train the XGBoost ranking model with hyperparameter search.

    Each configuration is tracked as a separate MLflow run.
    """
    train_config = config["training"]["ranking_model"]["xgboost"]
    k_values = config["training"]["evaluation"]["k_values"]

    # Compute class imbalance weight
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

    print(f"\n  ⚖️  Class imbalance: {neg_count:,} neg / {pos_count:,} pos")
    print(f"     scale_pos_weight: {scale_pos_weight:.2f}")

    # Build hyperparameter grid (subset for reasonable runtime)
    param_grid = []
    for n_est in train_config["n_estimators"]:
        for depth in train_config["max_depth"]:
            for lr in train_config["learning_rate"]:
                param_grid.append({
                    "n_estimators": n_est,
                    "max_depth": depth,
                    "learning_rate": lr,
                    "scale_pos_weight": scale_pos_weight,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "eval_metric": "logloss",
                    "random_state": config["training"]["random_seed"],
                    "use_label_encoder": False,
                })

    print(f"\n  🔍 Hyperparameter search: {len(param_grid)} configurations")

    best_auc = 0
    best_run_id = None
    best_model = None

    for i, params in enumerate(param_grid):
        with mlflow.start_run(nested=True, run_name=f"xgb_{i:02d}"):
            # Log params
            mlflow.log_params(params)

            # Train
            model = XGBClassifier(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                verbose=False,
            )

            # Predict
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = model.predict(X_test)

            # --- Compute Metrics ---
            auc_roc = roc_auc_score(y_test, y_pred_proba)
            avg_precision = average_precision_score(y_test, y_pred_proba)
            f1 = f1_score(y_test, y_pred)
            logloss = log_loss(y_test, y_pred_proba)

            # Log standard metrics
            mlflow.log_metric("auc_roc", auc_roc)
            mlflow.log_metric("avg_precision", avg_precision)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("log_loss", logloss)

            # Recommendation-specific metrics
            for k in k_values:
                prec_k, rec_k = compute_precision_recall_at_k(
                    y_test, y_pred_proba, test_user_ids, k
                )
                ndcg_k = compute_ndcg_at_k(
                    y_test, y_pred_proba, test_user_ids, k
                )
                mlflow.log_metric(f"precision_at_{k}", prec_k)
                mlflow.log_metric(f"recall_at_{k}", rec_k)
                mlflow.log_metric(f"ndcg_at_{k}", ndcg_k)

            # Log feature importance
            importance = model.feature_importances_
            for fname, imp in zip(feature_names, importance):
                mlflow.log_metric(f"importance_{fname}", imp)

            # Log the model
            mlflow.xgboost.log_model(model, "model")

            run_id = mlflow.active_run().info.run_id

            status = ""
            if auc_roc > best_auc:
                best_auc = auc_roc
                best_run_id = run_id
                best_model = model
                status = " ⭐ NEW BEST"

            print(
                f"     Run {i+1:2d}/{len(param_grid)}: "
                f"AUC={auc_roc:.4f}  F1={f1:.4f}  "
                f"LogLoss={logloss:.4f}{status}"
            )

    return best_model, best_run_id, best_auc


def main():
    """Run the full training pipeline."""
    config = load_config()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gold_path = os.path.join(project_root, config["paths"]["gold"])

    print("=" * 65)
    print("  🤖 Model Training — Recommendation Ranking")
    print("=" * 65)

    # --- Load Gold features ---
    print("\n  📥 Loading Gold feature table...")
    df = load_gold_features(gold_path)
    print(f"     Records : {len(df):,}")
    print(f"     Columns : {len(df.columns)}")
    print(f"     Purchase rate: {df['purchased'].mean():.2%}")

    # --- Stage 1: Candidate Generation ---
    candidates = candidate_generation(df, config)

    # --- Prepare features ---
    print("\n  🔧 Preparing features...")
    X, y, feature_names, label_encoders = prepare_features(candidates)
    print(f"     Feature matrix: {X.shape}")
    print(f"     Features: {feature_names}")

    # --- Train/test split (stratified) ---
    user_ids = candidates["user_id"].values
    X_train, X_test, y_train, y_test, _, test_user_ids = train_test_split(
        X, y, user_ids,
        test_size=config["training"]["test_size"],
        random_state=config["training"]["random_seed"],
        stratify=y,
    )
    print(f"     Train: {len(X_train):,} | Test: {len(X_test):,}")

    # --- Setup MLflow ---
    mlflow_config = config["mlflow"]
    tracking_uri = os.path.join(project_root, mlflow_config["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlflow_config["experiment_name"])

    print(f"\n  📊 MLflow tracking: {tracking_uri}")
    print(f"     Experiment: {mlflow_config['experiment_name']}")

    # --- Stage 2: Train Ranking Model ---
    with mlflow.start_run(run_name="recommendation_pipeline"):
        mlflow.log_param("pipeline_stage", "two_stage_recommendation")
        mlflow.log_param("candidate_generation", "popularity_category_affinity")
        mlflow.log_param("ranking_model", "xgboost")
        mlflow.log_param("num_features", len(feature_names))
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("purchase_rate", float(y.mean()))

        best_model, best_run_id, best_auc = train_ranking_model(
            X_train, y_train, X_test, y_test,
            test_user_ids, feature_names, config,
        )

        mlflow.log_metric("best_auc_roc", best_auc)
        mlflow.log_param("best_child_run_id", best_run_id)

    # --- Print final results ---
    print("\n" + "=" * 65)
    print("  🏆 Training Complete!")
    print("=" * 65)
    print(f"  Best AUC-ROC : {best_auc:.4f}")
    print(f"  Best Run ID  : {best_run_id}")
    print(f"\n  👀 View experiments:")
    print(f"     mlflow ui --backend-store-uri {tracking_uri}")
    print(f"     Open http://localhost:5000")

    # --- Print top features ---
    if best_model is not None:
        importance = best_model.feature_importances_
        feat_imp = sorted(
            zip(feature_names, importance),
            key=lambda x: x[1],
            reverse=True,
        )
        print(f"\n  📊 Top 10 Feature Importances:")
        for fname, imp in feat_imp[:10]:
            bar = "█" * int(imp * 50)
            print(f"     {fname:35s} {imp:.4f} {bar}")

    print("\n  ✅ Training pipeline complete!")


if __name__ == "__main__":
    main()
