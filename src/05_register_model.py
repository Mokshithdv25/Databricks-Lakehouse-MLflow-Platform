"""
05_register_model.py — MLflow Model Registry Lifecycle
========================================================
Finds the best model from the experiment runs, registers it to the
MLflow Model Registry, and transitions it through lifecycle stages.

Model Registry Workflow:
  1. Query all runs in the experiment
  2. Find the run with the best AUC-ROC
  3. Register the model as a new version
  4. Transition: None → Staging → Production
  5. Add model description and tags

This demonstrates the full MLOps model lifecycle management.
"""

import os
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
import yaml
import time
import mlflow
from mlflow.tracking import MlflowClient


def load_config() -> dict:
    """Load pipeline configuration from YAML."""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config",
        "pipeline_config.yaml",
    )
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def find_best_run(client: MlflowClient, experiment_name: str) -> dict:
    """
    Find the run with the highest AUC-ROC in the experiment.

    Searches through all nested runs (child runs from hyperparameter search)
    to find the absolute best model.
    """
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found. Run training first.")

    # Search all runs, ordered by AUC-ROC descending
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.auc_roc > 0",
        order_by=["metrics.auc_roc DESC"],
        max_results=1,
    )

    if not runs:
        raise ValueError("No runs found with auc_roc metric. Run training first.")

    best_run = runs[0]
    return {
        "run_id": best_run.info.run_id,
        "auc_roc": best_run.data.metrics.get("auc_roc", 0),
        "f1_score": best_run.data.metrics.get("f1_score", 0),
        "log_loss": best_run.data.metrics.get("log_loss", 0),
        "avg_precision": best_run.data.metrics.get("avg_precision", 0),
        "params": best_run.data.params,
    }


def register_and_promote(client: MlflowClient, model_name: str,
                          best_run: dict) -> None:
    """
    Register the best model and transition it through lifecycle stages.

    Lifecycle: None → Staging → Production
    """
    run_id = best_run["run_id"]
    model_uri = f"runs:/{run_id}/model"

    # --- Register model ---
    print(f"\n  📝 Registering model '{model_name}'...")
    result = mlflow.register_model(model_uri, model_name)
    version = result.version
    print(f"     ✓ Registered as version {version}")

    # Wait for registration to complete
    time.sleep(2)

    # --- Add description and tags ---
    client.update_model_version(
        name=model_name,
        version=version,
        description=(
            f"Purchase probability ranker (XGBoost). "
            f"AUC-ROC: {best_run['auc_roc']:.4f}, "
            f"F1: {best_run['f1_score']:.4f}. "
            f"Two-stage recommendation: candidate generation + ranking."
        ),
    )

    client.set_model_version_tag(model_name, version, "model_type", "xgboost_ranker")
    client.set_model_version_tag(model_name, version, "pipeline", "two_stage_recommendation")
    client.set_model_version_tag(
        model_name, version,
        "auc_roc", f"{best_run['auc_roc']:.4f}"
    )

    # --- Set Staging Alias ---
    print(f"  📦 Setting alias 'staging' for v{version}...")
    client.set_registered_model_alias(
        name=model_name,
        alias="staging",
        version=int(version),
    )
    print(f"     ✓ Version {version} now has 'staging' alias")

    # --- Set Production Alias ---
    print(f"  🚀 Setting alias 'production' for v{version}...")
    client.set_registered_model_alias(
        name=model_name,
        alias="production",
        version=int(version),
    )
    print(f"     ✓ Version {version} now has 'production' alias")


def main():
    """Register the best model and promote to Production."""
    config = load_config()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    mlflow_config = config["mlflow"]
    tracking_uri = os.path.join(project_root, mlflow_config["tracking_uri"])
    experiment_name = mlflow_config["experiment_name"]
    model_name = mlflow_config["model_name"]

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    print("=" * 65)
    print("  📋 MLflow Model Registry")
    print("=" * 65)
    print(f"  Tracking URI : {tracking_uri}")
    print(f"  Experiment   : {experiment_name}")
    print(f"  Model Name   : {model_name}")
    print("=" * 65)

    # --- Find best run ---
    print("\n  🔍 Searching for best model run...")
    best_run = find_best_run(client, experiment_name)

    print(f"\n  🏆 Best Run Found:")
    print(f"     Run ID       : {best_run['run_id']}")
    print(f"     AUC-ROC      : {best_run['auc_roc']:.4f}")
    print(f"     F1 Score     : {best_run['f1_score']:.4f}")
    print(f"     Log Loss     : {best_run['log_loss']:.4f}")
    print(f"     Avg Precision: {best_run['avg_precision']:.4f}")
    print(f"     Params       :")
    for k, v in best_run["params"].items():
        print(f"       {k}: {v}")

    # --- Register and promote ---
    register_and_promote(client, model_name, best_run)

    # --- Show registry status ---
    print(f"\n  📊 Model Registry Status:")
    for mv in client.search_model_versions(f"name='{model_name}'"):
        aliases_str = ", ".join(mv.aliases) if hasattr(mv, "aliases") and mv.aliases else "none"
        print(f"     v{mv.version} | Aliases: {aliases_str} | "
              f"Run: {mv.run_id[:8]}...")

    print("\n  ✅ Model registry lifecycle complete!")
    print(f"\n  👀 View in MLflow UI:")
    print(f"     mlflow ui --backend-store-uri {tracking_uri}")


if __name__ == "__main__":
    main()
