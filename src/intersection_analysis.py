import os
import pandas as pd

# -----------------------------
# SETTINGS
# -----------------------------
BATCHES = 10
TOP_LIMIT = 10
TOP_UNIQUE_OUTPUT = 5

BASE_PATH = "../"
TOP_FILES_PATH = "."

PRODUCTS_FILE = os.path.join(BASE_PATH, "dataset/products.csv")


# -----------------------------
# Load product names
# -----------------------------
print("Loading product names...")
products_df = pd.read_csv(PRODUCTS_FILE)
product_map = dict(zip(products_df["product_id"], products_df["product_name"]))


# -----------------------------
# Helper: canonical pair
# -----------------------------
def canonical_pair(a, b):
    return tuple(sorted((int(a), int(b))))


# -----------------------------
# Load all top20 files
# -----------------------------
print("Loading top20 batch files...")

batch_pairs = []

for i in range(1, BATCHES + 1):
    file_path = f"top20_batch_{i}.csv"
    df = pd.read_csv(file_path)

    pairs = [
        canonical_pair(row["product_a"], row["product_b"])
        for _, row in df.iterrows()
    ]

    batch_pairs.append(pairs)


# -----------------------------
# Compute intersections
# -----------------------------
print("\nComputing intersections...\n")

results = []

for k in range(1, TOP_LIMIT + 1):

    # Take top-k from each batch
    topk_sets = [
        set(batch[:k]) for batch in batch_pairs
    ]

    # Intersection across all batches
    intersect = set.intersection(*topk_sets)

    print(f"Top {k} Intersection Size: {len(intersect)}")

    for pair in intersect:
        results.append({
            "top_k_level": k,
            "product_a_id": pair[0],
            "product_b_id": pair[1],
            "product_a_name": product_map.get(pair[0], "Unknown"),
            "product_b_name": product_map.get(pair[1], "Unknown")
        })


# -----------------------------
# Remove duplicates (already canonical)
# -----------------------------
results_df = pd.DataFrame(results)

# Keep only first TOP_UNIQUE_OUTPUT unique relations
unique_relations = (
    results_df
    .drop_duplicates(subset=["product_a_id", "product_b_id"])
    .head(TOP_UNIQUE_OUTPUT)
)

# -----------------------------
# Save results
# -----------------------------
output_file = "stable_top5_unique_relations.csv"
unique_relations.to_csv(output_file, index=False)

print("\nSaved:", output_file)
print("\nTop 5 Stable Unique Relations:\n")
print(unique_relations)
