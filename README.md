# 🛒 Databricks Lakehouse & MLflow Platform — Recommendation System

**End-to-End E-Commerce Recommendation Pipeline predicting Probability of Purchase**

> A production-grade data engineering and ML platform built on the Databricks Lakehouse architecture using PySpark, Delta Lake, and MLflow. Covers **Data Engineering + ML Engineering + Recommender Systems** in one project.

---

## 🏗️ Architecture

```
Raw User-Product Events (clicks, views, purchases)
     │
     ▼
┌─────────────────────────────────────────────────────┐
│              MEDALLION ARCHITECTURE                  │
│                                                      │
│  ┌──────────┐   ┌──────────┐   ┌────────────────┐  │
│  │  BRONZE  │ → │  SILVER  │ → │      GOLD      │  │
│  │ Raw JSON │   │ Cleaned  │   │ Feature Store  │  │
│  └──────────┘   └──────────┘   └────────────────┘  │
│      Delta          Delta            Delta           │
└─────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────┐
│     ML PIPELINE (Candidate Gen → Ranking)            │
│                                                      │
│  ┌────────────┐  ┌──────────┐  ┌────────────────┐  │
│  │ Candidate  │→ │  Ranker  │→ │    MLflow      │  │
│  │ Generation │  │ (XGBoost)│  │   Registry     │  │
│  └────────────┘  └──────────┘  └────────────────┘  │
└─────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────┐
│   SERVING & MONITORING                               │
│   REST API  ·  Data Drift  ·  Cold Start Handling    │
└─────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
.
├── README.md
├── requirements.txt
├── config/
│   └── pipeline_config.yaml           # Centralized configuration
├── src/
│   ├── 00_data_generator.py           # Synthetic e-commerce data
│   ├── 01_ingest_bronze.py            # Raw → Bronze (Delta Lake)
│   ├── 02_transform_silver.py         # Bronze → Silver (Cleaned + Enriched)
│   ├── 03_feature_engineering_gold.py  # Silver → Gold (Feature Store)
│   ├── 04_train_model.py              # Candidate Gen + Ranking + MLflow
│   ├── 05_register_model.py           # Model Registry lifecycle
│   ├── 06_serve_model.sh              # MLflow model serving endpoint
│   └── 07_monitor_drift.py            # Data & prediction drift monitoring
├── data/
│   ├── raw/                           # Generated CSVs (events, products, users)
│   ├── bronze/                        # Delta tables (raw ingestion)
│   ├── silver/                        # Delta tables (cleaned + enriched)
│   └── gold/                          # Delta tables (feature store)
└── mlruns/                            # MLflow tracking artifacts
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```bash
# Step 0: Generate synthetic e-commerce data
python src/00_data_generator.py

# Step 1: Ingest into Bronze layer
python src/01_ingest_bronze.py

# Step 2: Transform to Silver layer
python src/02_transform_silver.py

# Step 3: Feature engineering to Gold layer
python src/03_feature_engineering_gold.py

# Step 4: Train recommendation model with MLflow tracking
python src/04_train_model.py

# Step 5: Register best model to Model Registry
python src/05_register_model.py

# Step 6: Serve the model (launches REST endpoint)
bash src/06_serve_model.sh

# Step 7: Monitor for data drift
python src/07_monitor_drift.py
```

### 3. Launch MLflow UI

```bash
mlflow ui --port 5000
# Open http://localhost:5000
```

---

## 🔑 Key Technologies

| Technology       | Purpose                                         |
|------------------|--------------------------------------------------|
| **PySpark**      | Distributed data processing engine               |
| **Delta Lake**   | ACID-compliant lakehouse storage format           |
| **MLflow**       | Experiment tracking, model registry, serving      |
| **XGBoost**      | Gradient-boosted ranking model                    |
| **scikit-learn** | Feature preprocessing & evaluation metrics        |

---

## 🎯 What This Project Demonstrates

| Interview Topic           | Where It Shows Up                                |
|---------------------------|--------------------------------------------------|
| **Candidate Generation**  | `04_train_model.py` — heuristic filtering stage  |
| **Ranking**               | `04_train_model.py` — XGBoost probability scoring|
| **Feature Engineering**   | `03_feature_engineering_gold.py` — 20+ features  |
| **Offline Metrics**       | `04_train_model.py` — AUC, Precision@K, NDCG    |
| **Online Metrics**        | `07_monitor_drift.py` — simulated metric tracking|
| **Cold Start**            | `03_feature_engineering_gold.py` — new user/item |
| **Data Drift**            | `07_monitor_drift.py` — KS test on distributions |
| **Medallion Architecture**| `01` → `02` → `03` pipeline                     |
| **Delta Lake**            | ACID, schema enforcement, time travel            |
| **MLflow Lifecycle**      | Training → Registry → Serving                    |

---

## 📊 Use Case: E-Commerce Recommendations

We simulate an e-commerce platform with:

- **5,000 users** browsing and purchasing from a catalog
- **1,000 products** across 20 categories
- **500,000 interaction events** (views, clicks, purchases)
- **Goal**: Predict `probability_of_purchase` for user-product pairs

This is a classic **two-stage recommendation** problem:
1. **Candidate Generation**: Filter the product catalog to a manageable set
2. **Ranking**: Score each candidate by purchase probability using learned features

---

## 📝 License

MIT License
