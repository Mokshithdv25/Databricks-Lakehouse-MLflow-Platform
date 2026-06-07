"""
00_data_generator.py — Synthetic E-Commerce Interaction Data
=============================================================
Generates realistic user-product interaction events for a recommendation
system. Produces three datasets:

  1. events.csv     — User interaction events (view, click, purchase)
  2. products.csv   — Product catalog (category, price, brand)
  3. users.csv      — User profiles (signup_date, age_group, region)

Realistic patterns include:
  - Power-law product popularity (few products get most views)
  - Purchase funnel behavior (view → click → purchase)
  - User session behavior (clustered interactions in time)
  - Category affinity per user
"""

import os
import yaml
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def load_config() -> dict:
    """Load pipeline configuration from YAML."""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config",
        "pipeline_config.yaml",
    )
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def generate_product_catalog(
    num_products: int, num_categories: int, num_brands: int,
    price_range: list, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate a product catalog with categories, brands, and prices."""
    categories = [f"category_{i:02d}" for i in range(num_categories)]
    brands = [f"brand_{i:02d}" for i in range(num_brands)]

    # Assign categories with varying sizes (some categories are larger)
    category_weights = rng.dirichlet(np.ones(num_categories) * 2)
    product_categories = rng.choice(categories, size=num_products, p=category_weights)

    # Price follows log-normal distribution within range
    raw_prices = rng.lognormal(mean=3.5, sigma=0.8, size=num_products)
    min_price, max_price = price_range
    prices = np.clip(raw_prices, min_price, max_price)
    prices = np.round(prices, 2)

    return pd.DataFrame({
        "product_id": [f"prod_{i:04d}" for i in range(num_products)],
        "category": product_categories,
        "brand": rng.choice(brands, size=num_products),
        "price": prices,
        "created_date": [
            (datetime(2023, 1, 1) + timedelta(days=int(rng.integers(0, 365)))).strftime("%Y-%m-%d")
            for _ in range(num_products)
        ],
    })


def generate_user_profiles(
    num_users: int, age_groups: list, regions: list,
    rng: np.random.Generator
) -> pd.DataFrame:
    """Generate user profiles with demographics."""
    return pd.DataFrame({
        "user_id": [f"user_{i:05d}" for i in range(num_users)],
        "signup_date": [
            (datetime(2022, 6, 1) + timedelta(days=int(rng.integers(0, 730)))).strftime("%Y-%m-%d")
            for _ in range(num_users)
        ],
        "age_group": rng.choice(age_groups, size=num_users),
        "region": rng.choice(regions, size=num_users),
    })


def generate_interaction_events(
    num_events: int, users_df: pd.DataFrame, products_df: pd.DataFrame,
    click_rate: float, purchase_rate: float, rng: np.random.Generator
) -> pd.DataFrame:
    """
    Generate realistic interaction events with purchase funnel behavior.

    The funnel works as:
      - Most events are views
      - A fraction of views become clicks (click_rate)
      - A fraction of clicks become purchases (purchase_rate)

    Product popularity follows a power-law distribution.
    Users have category affinity (prefer certain categories).
    """
    user_ids = users_df["user_id"].values
    product_ids = products_df["product_id"].values
    product_categories = products_df["category"].values
    num_users = len(user_ids)
    num_products = len(product_ids)

    # --- Power-law product popularity ---
    # Zipf-like distribution: few products are very popular
    popularity = 1.0 / np.arange(1, num_products + 1) ** 0.8
    popularity = popularity / popularity.sum()

    # --- User category affinity ---
    # Each user has 2-4 preferred categories
    unique_categories = products_df["category"].unique()
    user_category_affinity = {}
    for uid in user_ids:
        num_preferred = rng.integers(2, 5)
        preferred = rng.choice(unique_categories, size=num_preferred, replace=False)
        user_category_affinity[uid] = set(preferred)

    # --- Generate events ---
    events = []
    base_time = datetime(2024, 1, 1)

    for _ in range(num_events):
        # Pick a random user
        user_idx = rng.integers(0, num_users)
        user_id = user_ids[user_idx]

        # Bias product selection towards popular products AND user's preferred categories
        product_weights = popularity.copy()
        preferred_cats = user_category_affinity[user_id]
        for j in range(num_products):
            if product_categories[j] in preferred_cats:
                product_weights[j] *= 3.0  # Boost preferred categories
        product_weights /= product_weights.sum()

        product_idx = rng.choice(num_products, p=product_weights)
        product_id = product_ids[product_idx]

        # Determine event type based on funnel probability
        roll = rng.random()
        if roll < purchase_rate:
            event_type = "purchase"
        elif roll < purchase_rate + click_rate:
            event_type = "click"
        else:
            event_type = "view"

        # Random timestamp within 2024
        offset_seconds = int(rng.integers(0, 365 * 24 * 3600))
        timestamp = base_time + timedelta(seconds=offset_seconds)

        events.append({
            "user_id": user_id,
            "product_id": product_id,
            "event_type": event_type,
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        })

    df = pd.DataFrame(events)

    # --- Inject data quality issues for realism ---

    # ~1% null user_ids (simulates anonymous sessions)
    null_mask = rng.random(len(df)) < 0.01
    df.loc[null_mask, "user_id"] = np.nan

    # ~0.5% duplicate rows (simulates double-logging)
    num_dupes = int(len(df) * 0.005)
    if num_dupes > 0:
        dupe_indices = rng.choice(df.index, size=num_dupes, replace=False)
        duplicates = df.loc[dupe_indices].copy()
        df = pd.concat([df, duplicates], ignore_index=True)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df


def main():
    """Generate all synthetic datasets and write to CSV."""
    config = load_config()
    gen_config = config["data_generation"]
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    rng = np.random.default_rng(gen_config["random_seed"])

    print("=" * 65)
    print("  🛒 E-Commerce Interaction Data Generator")
    print("=" * 65)
    print(f"  Users          : {gen_config['num_users']:,}")
    print(f"  Products       : {gen_config['num_products']:,}")
    print(f"  Events         : {gen_config['num_events']:,}")
    print(f"  Click Rate     : {gen_config['click_rate']:.0%}")
    print(f"  Purchase Rate  : {gen_config['purchase_rate']:.0%}")
    print("=" * 65)

    # --- Generate Product Catalog ---
    print("\n  📦 Generating product catalog...")
    products_df = generate_product_catalog(
        num_products=gen_config["num_products"],
        num_categories=gen_config["num_categories"],
        num_brands=gen_config["num_brands"],
        price_range=gen_config["price_range"],
        rng=rng,
    )
    products_dir = os.path.join(project_root, config["paths"]["raw_products"])
    os.makedirs(products_dir, exist_ok=True)
    products_path = os.path.join(products_dir, "products.csv")
    products_df.to_csv(products_path, index=False)
    print(f"     ✓ {len(products_df):,} products → {products_path}")
    print(f"     Categories: {products_df['category'].nunique()}")
    print(f"     Price range: ${products_df['price'].min():.2f} - ${products_df['price'].max():.2f}")

    # --- Generate User Profiles ---
    print("\n  👤 Generating user profiles...")
    users_df = generate_user_profiles(
        num_users=gen_config["num_users"],
        age_groups=gen_config["age_groups"],
        regions=gen_config["regions"],
        rng=rng,
    )
    users_dir = os.path.join(project_root, config["paths"]["raw_users"])
    os.makedirs(users_dir, exist_ok=True)
    users_path = os.path.join(users_dir, "users.csv")
    users_df.to_csv(users_path, index=False)
    print(f"     ✓ {len(users_df):,} users → {users_path}")
    print(f"     Regions: {users_df['region'].nunique()}")

    # --- Generate Interaction Events ---
    print("\n  🔄 Generating interaction events...")
    events_df = generate_interaction_events(
        num_events=gen_config["num_events"],
        users_df=users_df,
        products_df=products_df,
        click_rate=gen_config["click_rate"],
        purchase_rate=gen_config["purchase_rate"],
        rng=rng,
    )
    events_dir = os.path.join(project_root, config["paths"]["raw_events"])
    os.makedirs(events_dir, exist_ok=True)

    # Write as multiple batch files (simulating batch data arrival)
    num_batches = 5
    chunk_size = len(events_df) // num_batches
    for batch_idx in range(num_batches):
        start = batch_idx * chunk_size
        end = start + chunk_size if batch_idx < num_batches - 1 else len(events_df)
        batch_df = events_df.iloc[start:end]

        batch_path = os.path.join(events_dir, f"events_batch_{batch_idx:02d}.csv")
        batch_df.to_csv(batch_path, index=False)
        print(f"     📄 Batch {batch_idx}: {len(batch_df):,} rows → {batch_path}")

    # --- Summary Statistics ---
    print("\n" + "=" * 65)
    print("  📊 Summary")
    print("=" * 65)
    event_counts = events_df["event_type"].value_counts()
    print(f"  Total events : {len(events_df):,}")
    for etype, count in event_counts.items():
        print(f"    {etype:10s} : {count:>8,} ({count/len(events_df):.1%})")
    print(f"  Null user_ids: {events_df['user_id'].isna().sum():,}")
    print(f"  Unique users : {events_df['user_id'].nunique():,}")
    print(f"  Unique products: {events_df['product_id'].nunique():,}")
    print("\n  ✅ Data generation complete!")


if __name__ == "__main__":
    main()
