#!/bin/bash
# ============================================================
# 06_serve_model.sh — MLflow Model Serving
# ============================================================
#
# Serves the Production model via MLflow's built-in REST API.
#
# Endpoint: http://127.0.0.1:5001/invocations
#
# Usage:
#   bash src/06_serve_model.sh
#
# Test with curl:
#   curl -X POST http://127.0.0.1:5001/invocations \
#     -H "Content-Type: application/json" \
#     -d '{"dataframe_split": {"columns": [...], "data": [[...]]}}'
# ============================================================

set -euo pipefail

# --- Configuration ---
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TRACKING_URI="${PROJECT_ROOT}/mlruns"
MODEL_NAME="purchase-probability-ranker"
HOST="127.0.0.1"
PORT=5001

echo "============================================================"
echo "  🚀 MLflow Model Serving"
echo "============================================================"
echo "  Tracking URI : ${TRACKING_URI}"
echo "  Model        : ${MODEL_NAME}"
echo "  Endpoint     : http://${HOST}:${PORT}/invocations"
echo "============================================================"

# --- Check if model is registered ---
echo ""
echo "  📋 Checking Model Registry..."

# Set tracking URI and opt-out of file store exception for MLflow CLI
export MLFLOW_TRACKING_URI="${TRACKING_URI}"
export MLFLOW_ALLOW_FILE_STORE=true

# --- Serve the Production model ---
echo ""
echo "  🌐 Starting model server..."
echo "  Press Ctrl+C to stop."
echo ""

mlflow models serve \
    --model-uri "models:/${MODEL_NAME}@production" \
    --host "${HOST}" \
    --port "${PORT}" \
    --no-conda \
    --workers 2

echo ""
echo "  🛑 Server stopped."
