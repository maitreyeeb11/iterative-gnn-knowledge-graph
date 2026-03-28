import os
import random
from collections import defaultdict, Counter
import pandas as pd
from itertools import combinations

# =====================================================
# CONFIGURATION
# =====================================================
NUM_BATCHES = 10
TARGET_ORDERS_PER_BATCH = 40000
ORDER_TOLERANCE = 1000   # allows 39k–41k
MAX_TOTAL_NODES = 100000

MIN_BATCH_COUNT = 70
MIN_BATCHES_FOR_STABLE = 5
MIN_POOLED_COUNT = 600

# =====================================================
# PATH SETUP
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "batches")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\nLoading dataset...")

products = pd.read_csv(os.path.join(DATA_DIR, "products.csv"))
aisles = pd.read_csv(os.path.join(DATA_DIR, "aisles.csv"))
departments = pd.read_csv(os.path.join(DATA_DIR, "departments.csv"))
orders = pd.read_csv(os.path.join(DATA_DIR, "orders.csv"))
prior = pd.read_csv(os.path.join(DATA_DIR, "order_products__prior.csv"))

print("Dataset loaded successfully.")

# =====================================================
# FILTER PRIOR ORDERS ONLY
# =====================================================
prior_orders = orders[orders["eval_set"] == "prior"]
all_order_ids = list(prior_orders["order_id"].unique())

random.shuffle(all_order_ids)

total_available_orders = len(all_order_ids)

print(f"Total available prior orders: {total_available_orders}")

# =====================================================
# SPLIT ORDERS INTO BATCHES
# =====================================================
batches_order_ids = []
start = 0

for i in range(NUM_BATCHES):
    end = start + TARGET_ORDERS_PER_BATCH

    if end > total_available_orders:
        end = total_available_orders

    batch_ids = all_order_ids[start:end]

    batches_order_ids.append(batch_ids)
    start = end

print("\nOrder splitting complete.")

# =====================================================
# PROCESS EACH BATCH
# =====================================================
all_batch_results = []

for batch_index, order_ids in enumerate(batches_order_ids, start=1):

    if len(order_ids) == 0:
        continue

    print(f"\nProcessing Batch {batch_index}...")

    batch_folder = os.path.join(OUTPUT_DIR, f"batch_{batch_index}")
    os.makedirs(batch_folder, exist_ok=True)

    # Copy full catalog
    products.to_csv(os.path.join(batch_folder, "products.csv"), index=False)
    aisles.to_csv(os.path.join(batch_folder, "aisles.csv"), index=False)
    departments.to_csv(os.path.join(batch_folder, "departments.csv"), index=False)

    # Orders
    batch_orders_df = prior_orders[
        prior_orders["order_id"].isin(order_ids)
    ]

    batch_orders_df.to_csv(os.path.join(batch_folder, "orders.csv"), index=False)

    # Order-Products
    batch_prior_df = prior[
        prior["order_id"].isin(order_ids)
    ]

    batch_prior_df.to_csv(
        os.path.join(batch_folder, "order_products__prior.csv"),
        index=False
    )

    # Users derived automatically
    batch_users = batch_orders_df["user_id"].unique()

    # =====================================================
    # NODE COUNT CHECK
    # =====================================================
    total_nodes = (
        products.shape[0] +
        aisles.shape[0] +
        departments.shape[0] +
        len(batch_users) +
        len(order_ids)
    )

    print(f"Users: {len(batch_users)}")
    print(f"Orders: {len(order_ids)}")
    print(f"Total Nodes: {total_nodes}")

    if total_nodes > MAX_TOTAL_NODES:
        print("WARNING: Node count exceeded 100k.")

    # =====================================================
    # CO-PURCHASE COUNTING
    # =====================================================
    pair_counts = Counter()
    product_counts = Counter()

    grouped = batch_prior_df.groupby("order_id")["product_id"].apply(list)

    for product_list in grouped:
        unique = sorted(set(product_list))

        for p in unique:
            product_counts[p] += 1

        for a, b in combinations(unique, 2):
            pair_counts[(a, b)] += 1

    filtered_pairs = {k: v for k, v in pair_counts.items() if v >= MIN_BATCH_COUNT}

    # Save batch pair counts
    pairs_df = pd.DataFrame(
        [(a, b, c) for (a, b), c in filtered_pairs.items()],
        columns=["product_a", "product_b", "count"]
    )

    pairs_df.sort_values("count", ascending=False).to_csv(
        os.path.join(batch_folder, "pair_counts.csv"),
        index=False
    )

    all_batch_results.append({
        "pair_counts": filtered_pairs,
        "product_counts": product_counts,
        "orders": len(order_ids)
    })

# =====================================================
# AGGREGATE ACROSS BATCHES
# =====================================================
print("\nAggregating across all batches...")

pooled_pairs = Counter()
pooled_products = Counter()
batch_presence = Counter()
total_orders = 0

for batch in all_batch_results:
    total_orders += batch["orders"]

    for pair, cnt in batch["pair_counts"].items():
        pooled_pairs[pair] += cnt
        batch_presence[pair] += 1

    for prod, cnt in batch["product_counts"].items():
        pooled_products[prod] += cnt

results = []

for pair, cnt in pooled_pairs.items():

    if batch_presence[pair] >= MIN_BATCHES_FOR_STABLE and cnt >= MIN_POOLED_COUNT:

        a, b = pair

        support = cnt / total_orders
        support_a = pooled_products[a] / total_orders
        support_b = pooled_products[b] / total_orders

        conf_ab = cnt / pooled_products[a]
        conf_ba = cnt / pooled_products[b]

        lift = support / (support_a * support_b)

        results.append({
            "product_a": a,
            "product_b": b,
            "pooled_count": cnt,
            "batches_seen": batch_presence[pair],
            "support": support,
            "confidence_a_to_b": conf_ab,
            "confidence_b_to_a": conf_ba,
            "lift": lift,
            "final_score": lift * support
        })

final_df = pd.DataFrame(results)

if not final_df.empty:
    final_df.sort_values(
        ["batches_seen", "final_score"],
        ascending=False
    ).to_csv(
        os.path.join(OUTPUT_DIR, "aggregated_top_pairs_with_metrics.csv"),
        index=False
    )
    print("Stable co-purchase links saved.")
else:
    print("No stable pairs found. Consider relaxing thresholds.")

print("\nPipeline completed successfully.")
