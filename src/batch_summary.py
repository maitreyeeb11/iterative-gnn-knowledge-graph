import os
import pandas as pd

# ============================================
# PATH SETUP
# ============================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")
BATCHES_DIR = os.path.join(ROOT_DIR, "batches")

results = []

# ============================================
# LOOP THROUGH BATCHES
# ============================================

for batch_id in range(1, 11):

    batch_path = os.path.join(BATCHES_DIR, f"batch_{batch_id}")

    if not os.path.exists(batch_path):
        continue

    print(f"Processing Batch {batch_id}")

    # Load files
    orders = pd.read_csv(os.path.join(batch_path, "orders.csv"))
    products = pd.read_csv(os.path.join(batch_path, "products.csv"))
    aisles = pd.read_csv(os.path.join(batch_path, "aisles.csv"))
    departments = pd.read_csv(os.path.join(batch_path, "departments.csv"))

    # Counts
    user_count = orders["user_id"].nunique()
    order_count = orders["order_id"].nunique()
    product_count = products["product_id"].nunique()
    aisle_count = aisles["aisle_id"].nunique()
    department_count = departments["department_id"].nunique()

    results.append({
        "batch_id": batch_id,
        "users": user_count,
        "orders": order_count,
        "products": product_count,
        "aisles": aisle_count,
        "departments": department_count
    })

# ============================================
# SAVE SUMMARY TABLE
# ============================================

summary_df = pd.DataFrame(results)

summary_df.to_csv("batch_node_summary.csv", index=False)

print("\nBatch Node Summary Saved Successfully!")
print(summary_df)
