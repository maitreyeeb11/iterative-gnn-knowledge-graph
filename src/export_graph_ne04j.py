import os
import pandas as pd
from collections import defaultdict

###################################################
# CONFIG
###################################################

TOTAL_BATCHES = 10

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")

print("Project root:", ROOT_DIR)

###################################################
# LOAD PRODUCT NAMES
###################################################

products_path = os.path.join(ROOT_DIR, "dataset", "products.csv")

products_df = pd.read_csv(products_path)

id_to_name = dict(zip(products_df["product_id"], products_df["product_name"]))

print("Loaded product names:", len(id_to_name))

###################################################
# BUILD UNION GRAPH (AGGREGATE WEIGHTS)
###################################################

edge_weights = defaultdict(float)

for batch_id in range(1, TOTAL_BATCHES + 1):

    path = os.path.join(
        ROOT_DIR,
        "batches",
        f"batch_{batch_id}",
        "pair_counts.csv"
    )

    print("Reading:", path)

    df = pd.read_csv(path)

    for _, row in df.iterrows():
        a = int(row["product_a"])
        b = int(row["product_b"])
        w = float(row["count"])

        # Undirected aggregation (sort pair)
        key = tuple(sorted((a, b)))
        edge_weights[key] += w

###################################################
# BUILD NODE LIST
###################################################

nodes = set()

for (a, b) in edge_weights.keys():
    nodes.add(a)
    nodes.add(b)

nodes = list(nodes)

print("Total unique products:", len(nodes))
print("Total unique edges:", len(edge_weights))

###################################################
# CREATE NODES CSV
###################################################

df_nodes = pd.DataFrame({
    "product_id:ID(Product)": nodes,
    "name": [id_to_name.get(i, "Unknown") for i in nodes],
    ":LABEL": ["Product"] * len(nodes)
})

df_nodes.to_csv("neo4j_nodes.csv", index=False)

###################################################
# CREATE EDGES CSV
###################################################

edge_rows = []

for (a, b), weight in edge_weights.items():
    edge_rows.append((a, b, weight))

df_edges = pd.DataFrame(edge_rows, columns=[
    ":START_ID(Product)",
    ":END_ID(Product)",
    "weight"
])

df_edges[":TYPE"] = "CO_PURCHASE"

df_edges.to_csv("neo4j_edges.csv", index=False)

###################################################
# DONE
###################################################

print("\nExport completed successfully.")
print("Generated files:")
print(" - neo4j_nodes.csv")
print(" - neo4j_edges.csv")
