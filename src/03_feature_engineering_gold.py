"""
03_feature_engineering_gold.py — Silver → Gold Layer (Feature Store)
====================================================================
Builds the Gold feature table for the recommendation ranking model.

Creates three categories of features:
  1. User Features     — Behavioral aggregates per user
  2. Product Features  — Popularity and conversion metrics per product
  3. Interaction Feats — User-product pair-level signals

Also handles:
  - Cold start detection (is_new_user, is_new_product)
  - Label creation (purchased = 1 for user-product pairs with a purchase)
  - Train-ready feature table output

This is the Feature Store that feeds the ML pipeline.
"""

import os
import yaml

from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    col, count, sum as spark_sum, avg, min as spark_min, max as spark_max,
    when, lit, datediff, current_date, countDistinct, first, round as spark_round,
    percent_rank, coalesce, to_date, unix_timestamp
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
        .appName(spark_config["app_name"] + "-Gold")
        .master(spark_config["master"])
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.driver.memory", "4g")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def build_user_features(silver_df):
    """
    Build user-level behavioral features.

    Features:
      - total_views, total_clicks, total_purchases
      - purchase_rate, click_through_rate
      - avg_session_length_mins
      - days_since_signup
      - num_categories_browsed
      - favorite_category
      - is_new_user (< 5 total events)
    """
    # --- Aggregate event counts per user ---
    user_events = silver_df.groupBy("user_id").agg(
        count("*").alias("total_events"),
        spark_sum(when(col("event_type") == "view", 1).otherwise(0)).alias("total_views"),
        spark_sum(when(col("event_type") == "click", 1).otherwise(0)).alias("total_clicks"),
        spark_sum(when(col("event_type") == "purchase", 1).otherwise(0)).alias("total_purchases"),
        countDistinct("session_id").alias("total_sessions"),
        countDistinct("category").alias("num_categories_browsed"),
        first("signup_date").alias("signup_date"),
        first("age_group").alias("age_group"),
        first("region").alias("region"),
    )

    # --- Compute derived rates ---
    user_features = (
        user_events
        .withColumn(
            "purchase_rate",
            spark_round(
                col("total_purchases") / (col("total_events") + lit(1)),
                6
            )
        )
        .withColumn(
            "click_through_rate",
            spark_round(
                col("total_clicks") / (col("total_views") + lit(1)),
                6
            )
        )
        .withColumn(
            "avg_events_per_session",
            spark_round(
                col("total_events") / (col("total_sessions") + lit(1)),
                2
            )
        )
        .withColumn(
            "days_since_signup",
            datediff(current_date(), to_date(col("signup_date")))
        )
        .withColumn(
            "is_new_user",
            when(col("total_events") < 5, lit(1)).otherwise(lit(0))
        )
    )

    # --- Favorite category (most viewed category) ---
    user_cat_counts = (
        silver_df
        .filter(col("event_type") == "view")
        .groupBy("user_id", "category")
        .agg(count("*").alias("cat_views"))
    )
    cat_window = Window.partitionBy("user_id").orderBy(col("cat_views").desc())
    favorite_cat = (
        user_cat_counts
        .withColumn("rank", percent_rank().over(cat_window))
        .filter(col("rank") == 0)
        .select("user_id", col("category").alias("favorite_category"))
        .dropDuplicates(["user_id"])
    )

    user_features = user_features.join(favorite_cat, on="user_id", how="left")

    return user_features


def build_product_features(silver_df):
    """
    Build product-level popularity and conversion features.

    Features:
      - product_view_count, product_click_count, product_purchase_count
      - product_conversion_rate (purchases / views)
      - price, category
      - price_rank_in_category (percentile)
      - category_popularity (total events in category)
      - is_new_product (< 10 total events)
    """
    # --- Aggregate event counts per product ---
    product_events = silver_df.groupBy("product_id").agg(
        count("*").alias("product_total_events"),
        spark_sum(when(col("event_type") == "view", 1).otherwise(0)).alias("product_view_count"),
        spark_sum(when(col("event_type") == "click", 1).otherwise(0)).alias("product_click_count"),
        spark_sum(when(col("event_type") == "purchase", 1).otherwise(0)).alias("product_purchase_count"),
        countDistinct("user_id").alias("product_unique_users"),
        first("category").alias("category"),
        first("brand").alias("brand"),
        first("price").alias("price"),
    )

    # --- Derived metrics ---
    product_features = (
        product_events
        .withColumn(
            "product_conversion_rate",
            spark_round(
                col("product_purchase_count") / (col("product_view_count") + lit(1)),
                6
            )
        )
        .withColumn(
            "product_click_rate",
            spark_round(
                col("product_click_count") / (col("product_view_count") + lit(1)),
                6
            )
        )
        .withColumn(
            "is_new_product",
            when(col("product_total_events") < 10, lit(1)).otherwise(lit(0))
        )
    )

    # --- Price rank within category ---
    cat_window = Window.partitionBy("category").orderBy("price")
    product_features = product_features.withColumn(
        "price_rank_in_category",
        spark_round(percent_rank().over(cat_window), 4)
    )

    # --- Category popularity ---
    cat_popularity = (
        silver_df
        .groupBy("category")
        .agg(count("*").alias("category_popularity"))
    )
    product_features = product_features.join(
        cat_popularity, on="category", how="left"
    )

    return product_features


def build_interaction_features(silver_df):
    """
    Build user-product pair-level interaction features.

    Features:
      - user_views_of_product
      - user_clicks_on_product
      - user_views_in_category (how much user browses this category)
      - user_purchases_in_category
      - interaction_count
      - time_since_last_interaction_hrs
    """
    # --- Per user-product pair ---
    # We exclude purchase events from interaction_count and last_interaction_ts to avoid label leakage
    pair_features = (
        silver_df
        .groupBy("user_id", "product_id")
        .agg(
            spark_sum(when(col("event_type").isin("view", "click"), 1).otherwise(0)).alias("interaction_count"),
            spark_sum(when(col("event_type") == "view", 1).otherwise(0)).alias("user_views_of_product"),
            spark_sum(when(col("event_type") == "click", 1).otherwise(0)).alias("user_clicks_on_product"),
            spark_max(when(col("event_type").isin("view", "click"), col("event_timestamp")).otherwise(lit(None))).alias("last_interaction_ts"),
            first("category").alias("_pair_category"),
        )
    )

    # --- Time since last interaction ---
    pair_features = pair_features.withColumn(
        "time_since_last_interaction_hrs",
        spark_round(
            (unix_timestamp(current_date().cast("timestamp")) -
             unix_timestamp(col("last_interaction_ts"))) / 3600,
            2
        )
    ).drop("last_interaction_ts")

    # --- User-category level features ---
    user_cat_features = (
        silver_df
        .groupBy("user_id", "category")
        .agg(
            spark_sum(when(col("event_type") == "view", 1).otherwise(0)).alias("user_views_in_category"),
            spark_sum(when(col("event_type") == "purchase", 1).otherwise(0)).alias("user_purchases_in_category"),
        )
    )

    # Rename columns in user_cat_features to avoid collision during join
    user_cat_features_renamed = (
        user_cat_features
        .withColumnRenamed("user_id", "uc_user_id")
        .withColumnRenamed("category", "uc_category")
    )

    pair_features = pair_features.join(
        user_cat_features_renamed,
        (pair_features["user_id"] == user_cat_features_renamed["uc_user_id"]) &
        (pair_features["_pair_category"] == user_cat_features_renamed["uc_category"]),
        how="left"
    ).drop("uc_user_id", "uc_category", "_pair_category")

    return pair_features


def create_training_labels(silver_df):
    """
    Create binary labels for training.

    Label = 1 if the user-product pair has at least one purchase event.
    Label = 0 otherwise (only views/clicks).
    """
    labels = (
        silver_df
        .groupBy("user_id", "product_id")
        .agg(
            spark_sum(when(col("event_type") == "purchase", 1).otherwise(0)).alias("purchase_count")
        )
        .withColumn(
            "purchased",
            when(col("purchase_count") > 0, lit(1)).otherwise(lit(0))
        )
    )
    return labels


def main():
    """Build the Gold feature table from Silver data."""
    config = load_config()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    silver_path = os.path.join(project_root, config["paths"]["silver"])
    gold_path = os.path.join(project_root, config["paths"]["gold"])

    print("=" * 65)
    print("  🥇 Gold Layer — Feature Engineering")
    print("=" * 65)
    print(f"  Source : {silver_path}")
    print(f"  Target : {gold_path}")
    print("=" * 65)

    spark = create_spark_session(config)
    spark.sparkContext.setLogLevel("WARN")

    try:
        # --- Read Silver Delta table ---
        silver_df = spark.read.format("delta").load(silver_path)
        silver_count = silver_df.count()
        print(f"\n  📥 Read {silver_count:,} records from Silver")

        # ============================================================
        # STEP 1: Build User Features
        # ============================================================
        print("\n  👤 Building user features...")
        user_features = build_user_features(silver_df)
        print(f"     ✓ {user_features.count():,} users with features")

        # ============================================================
        # STEP 2: Build Product Features
        # ============================================================
        print("  📦 Building product features...")
        product_features = build_product_features(silver_df)
        print(f"     ✓ {product_features.count():,} products with features")

        # ============================================================
        # STEP 3: Build Interaction Features
        # ============================================================
        print("  🔗 Building user-product interaction features...")
        interaction_features = build_interaction_features(silver_df)
        print(f"     ✓ {interaction_features.count():,} user-product pairs")

        # ============================================================
        # STEP 4: Create Labels
        # ============================================================
        print("  🏷️  Creating training labels...")
        labels = create_training_labels(silver_df)
        purchase_rate = labels.filter(col("purchased") == 1).count() / labels.count()
        print(f"     ✓ Purchase rate: {purchase_rate:.2%}")

        # ============================================================
        # STEP 5: Join everything into the Gold feature table
        # ============================================================
        print("\n  🔀 Joining features into Gold table...")

        # Start with interaction-level pairs (this is our grain)
        gold_df = interaction_features

        # Join user features
        user_cols_to_join = [c for c in user_features.columns if c != "user_id"]
        gold_df = gold_df.join(
            user_features.select("user_id", *user_cols_to_join),
            on="user_id",
            how="left"
        )

        # Join product features
        product_cols_to_join = [c for c in product_features.columns if c != "product_id"]
        gold_df = gold_df.join(
            product_features.select("product_id", *product_cols_to_join),
            on="product_id",
            how="left"
        )

        # Join labels
        gold_df = gold_df.join(labels, on=["user_id", "product_id"], how="left")
        gold_df = gold_df.withColumn(
            "purchased", coalesce(col("purchased"), lit(0))
        ).withColumn(
            "purchase_count", coalesce(col("purchase_count"), lit(0))
        )

        # --- Adjust features to prevent label leakage ---
        # Subtract the current pair's purchase_count from aggregated counts
        gold_df = (
            gold_df
            .withColumn(
                "total_purchases",
                when(col("total_purchases") - col("purchase_count") > 0,
                     col("total_purchases") - col("purchase_count")).otherwise(0)
            )
            .withColumn(
                "product_purchase_count",
                when(col("product_purchase_count") - col("purchase_count") > 0,
                     col("product_purchase_count") - col("purchase_count")).otherwise(0)
            )
            .withColumn(
                "user_purchases_in_category",
                when(col("user_purchases_in_category") - col("purchase_count") > 0,
                     col("user_purchases_in_category") - col("purchase_count")).otherwise(0)
            )
            .withColumn(
                "total_events",
                when(col("total_events") - col("purchase_count") > 0,
                     col("total_events") - col("purchase_count")).otherwise(0)
            )
            .withColumn(
                "product_total_events",
                when(col("product_total_events") - col("purchase_count") > 0,
                     col("product_total_events") - col("purchase_count")).otherwise(0)
            )
        )

        # Recalculate derived purchase rates to avoid leakage
        gold_df = (
            gold_df
            .withColumn(
                "purchase_rate",
                spark_round(col("total_purchases") / (col("total_events") + lit(1)), 6)
            )
            .withColumn(
                "product_conversion_rate",
                spark_round(col("product_purchase_count") / (col("product_view_count") + lit(1)), 6)
            )
            .drop("purchase_count")
        )

        # --- Fill nulls ---
        numeric_cols = [
            f.name for f in gold_df.schema.fields
            if f.dataType.simpleString() in ("int", "bigint", "double", "float")
            and f.name != "purchased"
        ]
        gold_df = gold_df.fillna(0, subset=numeric_cols)

        # ============================================================
        # STEP 6: Write to Delta Gold
        # ============================================================
        print("  💾 Writing to Delta Gold table...")
        (
            gold_df.write
            .format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .save(gold_path)
        )

        # --- Verification ---
        gold_read = spark.read.format("delta").load(gold_path)
        gold_count = gold_read.count()
        num_features = len(gold_read.columns) - 2  # Exclude user_id, product_id

        print(f"\n  ✅ Gold feature table written successfully!")
        print(f"     Records        : {gold_count:,}")
        print(f"     Features       : {num_features}")
        print(f"     Unique users   : {gold_read.select('user_id').distinct().count():,}")
        print(f"     Unique products: {gold_read.select('product_id').distinct().count():,}")

        # Label distribution
        print("\n  📊 Label distribution:")
        gold_read.groupBy("purchased").count().show()

        # Cold start stats
        new_users = gold_read.filter(col("is_new_user") == 1).select("user_id").distinct().count()
        new_products = gold_read.filter(col("is_new_product") == 1).select("product_id").distinct().count()
        print(f"  🆕 Cold start entities:")
        print(f"     New users   : {new_users:,}")
        print(f"     New products: {new_products:,}")

        print(f"\n  📋 Schema:")
        gold_read.printSchema()

        print("  📋 Sample records:")
        gold_read.show(5, truncate=True)

    finally:
        spark.stop()
        print("\n  🛑 Spark session stopped.")


if __name__ == "__main__":
    main()
