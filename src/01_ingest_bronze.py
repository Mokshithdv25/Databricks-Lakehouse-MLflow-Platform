"""
01_ingest_bronze.py — Raw CSV → Delta Lake Bronze Layer
========================================================
Ingests raw e-commerce interaction events into the Bronze Delta table.

Bronze Layer Responsibilities:
  - Raw data preservation (no transformations)
  - Schema enforcement via explicit StructType
  - Adds ingestion metadata (ingestion_timestamp, source_file)
  - Partitioned by event_date for efficient querying
  - APPEND mode to support incremental ingestion
"""

import os
import yaml
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, StringType, TimestampType
)
from pyspark.sql.functions import (
    col, lit, current_timestamp, input_file_name, to_date
)
from delta import configure_spark_with_delta_pip


def load_config() -> dict:
    """Load pipeline configuration from YAML."""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config",
        "pipeline_config.yaml",
    )
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_spark_session(config: dict) -> SparkSession:
    """Create a SparkSession configured for Delta Lake."""
    spark_config = config["spark"]
    builder = (
        SparkSession.builder
        .appName(spark_config["app_name"])
        .master(spark_config["master"])
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.driver.memory", "4g")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def define_events_schema() -> StructType:
    """Define the expected schema for raw event data."""
    return StructType([
        StructField("user_id", StringType(), nullable=True),
        StructField("product_id", StringType(), nullable=True),
        StructField("event_type", StringType(), nullable=True),
        StructField("timestamp", StringType(), nullable=True),
    ])


def main():
    """Ingest raw CSV events into the Bronze Delta table."""
    config = load_config()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    raw_events_path = os.path.join(project_root, config["paths"]["raw_events"])
    bronze_path = os.path.join(project_root, config["paths"]["bronze"])

    print("=" * 65)
    print("  🥉 Bronze Layer Ingestion")
    print("=" * 65)
    print(f"  Source : {raw_events_path}")
    print(f"  Target : {bronze_path}")
    print("=" * 65)

    spark = create_spark_session(config)
    spark.sparkContext.setLogLevel("WARN")

    try:
        # --- Read raw CSV with enforced schema ---
        schema = define_events_schema()

        raw_df = (
            spark.read
            .option("header", "true")
            .option("mode", "PERMISSIVE")         # Don't fail on bad rows
            .option("columnNameOfCorruptRecord", "_corrupt_record")
            .schema(schema)
            .csv(raw_events_path)
        )

        initial_count = raw_df.count()
        print(f"\n  📥 Read {initial_count:,} raw records")

        # --- Add ingestion metadata ---
        bronze_df = (
            raw_df
            .withColumn("ingestion_timestamp", current_timestamp())
            .withColumn("source_file", input_file_name())
            .withColumn("event_date", to_date(col("timestamp")))
            .withColumn("ingestion_batch_id",
                        lit(datetime.now().strftime("%Y%m%d_%H%M%S")))
        )

        # --- Write to Delta Bronze (append mode for incremental loads) ---
        print("  💾 Writing to Delta Bronze table...")
        (
            bronze_df.write
            .format("delta")
            .mode("overwrite")                    # overwrite for initial load
            .partitionBy("event_date")
            .option("overwriteSchema", "true")
            .save(bronze_path)
        )

        # --- Verification ---
        bronze_read = spark.read.format("delta").load(bronze_path)
        bronze_count = bronze_read.count()
        num_partitions = bronze_read.select("event_date").distinct().count()

        print(f"\n  ✅ Bronze table written successfully!")
        print(f"     Records     : {bronze_count:,}")
        print(f"     Partitions  : {num_partitions} (by event_date)")
        print(f"     Schema      :")
        bronze_read.printSchema()

        # --- Show sample ---
        print("  📋 Sample records:")
        bronze_read.select(
            "user_id", "product_id", "event_type", "timestamp",
            "event_date", "ingestion_batch_id"
        ).show(5, truncate=False)

        # --- Delta Lake features: show history ---
        print("  📜 Delta Table History:")
        from delta.tables import DeltaTable
        delta_table = DeltaTable.forPath(spark, bronze_path)
        delta_table.history().select(
            "version", "timestamp", "operation", "operationMetrics"
        ).show(truncate=False)

    finally:
        spark.stop()
        print("\n  🛑 Spark session stopped.")


if __name__ == "__main__":
    main()
