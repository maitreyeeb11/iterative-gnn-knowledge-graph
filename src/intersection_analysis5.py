import os
import pandas as pd
from collections import defaultdict

# -----------------------------
# SETTINGS
# -----------------------------
NUM_BATCHES = 10
THRESHOLD = 6   # greater than 5 batches

BASE_PATH = "../dataset/products.csv"

# -----------------------------
# Load product names
# -----------------------------
products_df = pd.read_csv(BASE_PATH)
product_map = dict(zip(products_df["product_id"], products_df["product_name"]))

# -----------------------------
# Canonical pair function
# -----------------------------
def canonical_pair(a, b):
    return tuple(sorted((int(a), int(b))))

# -----------------------------
# Count occurrences across batches
# -----------------------------
pair_batch_count = defaultdict(int)

for batch_id in range(1, NUM_BATCHES + 1):
    file_path = f"top20_batch_{batch_id}.csv"
    df = pd.read_csv(file_path)

    # Convert to unique canonical pairs
    batch_pairs = set(
        canonical_pair(row["product_a"], row["product_b"])
        for _, row in df.iterrows()
    )

    for pair in batch_pairs:
        pair_batch_count[pair] += 1

# -----------------------------
# Filter pairs >= threshold
# -----------------------------
stable_pairs = [
    (pair[0], pair[1], count)
    for pair, count in pair_batch_count.items()
    if count >= THRESHOLD
]

print(f"\nPairs appearing in ≥ {THRESHOLD} batches:")
print("Total:", len(stable_pairs))

# -----------------------------
# Create result dataframe
# -----------------------------
results = []

for a, b, count in stable_pairs:
    results.append({
        "product_a_id": a,
        "product_b_id": b,
        "product_a_name": product_map.get(a, "Unknown"),
        "product_b_name": product_map.get(b, "Unknown"),
        "batches_appeared": count
    })

results_df = pd.DataFrame(results)

# Sort by highest stability
results_df = results_df.sort_values("batches_appeared", ascending=False)

results_df.to_csv("stable_pairs_greater_than_5_batches.csv", index=False)

print("\nSaved: stable_pairs_greater_than_5_batches.csv")
print("\nTop Stable Relations:\n")
print(results_df.head(10))
