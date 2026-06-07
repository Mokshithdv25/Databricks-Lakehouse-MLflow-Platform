"""
02_transform_silver.py — Bronze → Silver Layer (Cleaned & Enriched)
====================================================================
Transforms Bronze data into the Silver layer by applying data quality
rules, enrichment, and sessionization.

Silver Layer Responsibilities:
  - Deduplication of events
  - Null handling (drop anonymous sessions)
  - Type casting (timestamp strings → proper timestamps)
  - Join with product catalog and user profiles for enrichment
  - Session ID assignment (30-min inactivity gap = new session)
  - Temporal feature extraction (hour_of_day, day_of_week)
"""

import os
import yaml

from pyspark.sql import SparkSession, Window
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from pyspark.sql.functions import (
    col, to_timestamp, hour, dayofweek, when, lag, sum as spark_sum,
    lit, monotonically_increasing_id, unix_timestamp, concat_ws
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
        .appName(spark_config["app_name"] + "-Silver")
        .master(spark_config["master"])
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.driver.memory", "4g")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def main():
    """Transform Bronze → Silver with cleaning, enrichment, and sessionization."""
    config = load_config()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    bronze_path = os.path.join(project_root, config["paths"]["bronze"])
    silver_path = os.path.join(project_root, config["paths"]["silver"])
    products_path = os.path.join(project_root, config["paths"]["raw_products"], "products.csv")
    users_path = os.path.join(project_root, config["paths"]["raw_users"], "users.csv")

    print("=" * 65)
    print("  🥈 Silver Layer Transformation")
    print("=" * 65)
    print(f"  Source  : {bronze_path}")
    print(f"  Target  : {silver_path}")
    print("=" * 65)

    spark = create_spark_session(config)
    spark.sparkContext.setLogLevel("WARN")

    try:
        # --- Read Bronze Delta table ---
        bronze_df = spark.read.format("delta").load(bronze_path)
        initial_count = bronze_df.count()
        print(f"\n  📥 Read {initial_count:,} records from Bronze")

        # ============================================================
        # STEP 1: Deduplication
        # ============================================================
        deduped_df = bronze_df.dropDuplicates(
            ["user_id", "product_id", "event_type", "timestamp"]
        )
        deduped_count = deduped_df.count()
        dupes_removed = initial_count - deduped_count
        print(f"  🔄 Deduplication: removed {dupes_removed:,} duplicates")

        # ============================================================
        # STEP 2: Null handling — drop events with null user_id
        # ============================================================
        clean_df = deduped_df.filter(col("user_id").isNotNull())
        nulls_removed = deduped_count - clean_df.count()
        print(f"  🧹 Null handling: removed {nulls_removed:,} anonymous events")

        # ============================================================
        # STEP 3: Type casting
        # ============================================================
        typed_df = clean_df.withColumn(
            "event_timestamp",
            to_timestamp(col("timestamp"), "yyyy-MM-dd HH:mm:ss")
        ).drop("timestamp")

        # ============================================================
        # STEP 4: Temporal feature extraction
        # ============================================================
        temporal_df = (
            typed_df
            .withColumn("hour_of_day", hour(col("event_timestamp")))
            .withColumn("day_of_week", dayofweek(col("event_timestamp")))
            .withColumn("is_weekend", when(
                dayofweek(col("event_timestamp")).isin(1, 7), lit(1)
            ).otherwise(lit(0)))
        )

        # ============================================================
        # STEP 5: Sessionization (30-min gap = new session)
        # ============================================================
        session_window = Window.partitionBy("user_id").orderBy("event_timestamp")

        sessionized_df = temporal_df.withColumn(
            "prev_timestamp", lag("event_timestamp").over(session_window)
        ).withColumn(
            "time_gap_seconds",
            unix_timestamp(col("event_timestamp")) - unix_timestamp(col("prev_timestamp"))
        ).withColumn(
            "new_session",
            when(
                (col("time_gap_seconds") > 1800) | col("prev_timestamp").isNull(),
                lit(1)
            ).otherwise(lit(0))
        ).withColumn(
            "session_num",
            spark_sum("new_session").over(session_window)
        ).withColumn(
            "session_id",
            concat_ws("_", col("user_id"), col("session_num"))
        ).drop("prev_timestamp", "time_gap_seconds", "new_session", "session_num")

        # ============================================================
        # STEP 6: Enrich with product catalog
        # ============================================================
        products_df = (
            spark.read
            .option("header", "true")
            .option("inferSchema", "true")
            .csv(products_path)
        )
        print(f"  📦 Loaded {products_df.count():,} products for enrichment")

        enriched_df = sessionized_df.join(
            products_df.select("product_id", "category", "brand", "price"),
            on="product_id",
            how="left"
        )

        # ============================================================
        # STEP 7: Enrich with user profiles
        # ============================================================
        users_df = (
            spark.read
            .option("header", "true")
            .option("inferSchema", "true")
            .csv(users_path)
        )
        print(f"  👤 Loaded {users_df.count():,} users for enrichment")

        final_df = enriched_df.join(
            users_df.select("user_id", "signup_date", "age_group", "region"),
            on="user_id",
            how="left"
        )

        # --- Select final Silver columns ---
        silver_df = final_df.select(
            "user_id",
            "product_id",
            "event_type",
            "event_timestamp",
            "event_date",
            "hour_of_day",
            "day_of_week",
            "is_weekend",
            "session_id",
            "category",
            "brand",
            "price",
            "signup_date",
            "age_group",
            "region",
        )

        # ============================================================
        # STEP 8: Write to Delta Silver
        # ============================================================
        print("\n  💾 Writing to Delta Silver table...")
        (
            silver_df.write
            .format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .save(silver_path)
        )

        # --- Verification ---
        silver_read = spark.read.format("delta").load(silver_path)
        silver_count = silver_read.count()

        print(f"\n  ✅ Silver table written successfully!")
        print(f"     Records        : {silver_count:,}")
        print(f"     Unique users   : {silver_read.select('user_id').distinct().count():,}")
        print(f"     Unique products: {silver_read.select('product_id').distinct().count():,}")
        print(f"     Sessions       : {silver_read.select('session_id').distinct().count():,}")
        print(f"     Schema         :")
        silver_read.printSchema()

        # --- Event type distribution ---
        print("  📊 Event type distribution:")
        silver_read.groupBy("event_type").count().orderBy("count", ascending=False).show()

        # --- Sample records ---
        print("  📋 Sample records:")
        silver_read.show(5, truncate=False)

    finally:
        spark.stop()
        print("\n  🛑 Spark session stopped.")


if __name__ == "__main__":
    main()
