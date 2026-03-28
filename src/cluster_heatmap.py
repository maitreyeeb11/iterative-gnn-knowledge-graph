# Research-Grade Stability Heatmap (Improved Academic Color Scheme)
# Single matplotlib plot, publication style

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

###################################################
# STABLE LINKS DATA
###################################################

data = [
    ["Skyr Blueberry","Raspberry Yogurt",10],
    ["Sparkling Lemon","Lime Sparkling",10],
    ["Greek Blueberry","Greek Strawberry",10],
    ["Greek Strawberry","Greek Peach",10],
    ["Greek Blueberry","Greek Peach",9],
    ["Vanilla Skyr","Skyr Blueberry",9],
    ["Lime Sparkling","Grapefruit Water",8],
    ["Sparkling Lemon","Grapefruit Water",7],
    ["Yellow Pepper","Orange Pepper",6],
]

df = pd.DataFrame(data, columns=[
    "product_a_name",
    "product_b_name",
    "batches_appeared"
])

###################################################
# BUILD PRODUCT LIST
###################################################

products = sorted(set(df["product_a_name"]).union(set(df["product_b_name"])))
n = len(products)

index_map = {p: i for i, p in enumerate(products)}

###################################################
# BUILD SIMILARITY MATRIX
###################################################

similarity = np.zeros((n, n))

for _, row in df.iterrows():
    i = index_map[row["product_a_name"]]
    j = index_map[row["product_b_name"]]
    value = row["batches_appeared"] / 10.0
    similarity[i, j] = value
    similarity[j, i] = value

np.fill_diagonal(similarity, 1.0)

###################################################
# HEATMAP (RESEARCH COLOR MAP)
###################################################

plt.figure(figsize=(7, 6))

im = plt.imshow(
    similarity,
    cmap="cividis",        # perceptually uniform, journal-safe
    interpolation="nearest",
    aspect="equal"
)

plt.xticks(range(n), products, rotation=90, fontsize=8)
plt.yticks(range(n), products, fontsize=8)

plt.xlabel("Products", fontsize=10)
plt.ylabel("Products", fontsize=10)
plt.title("Stability-Based Similarity Matrix", fontsize=11)

cbar = plt.colorbar(im)
cbar.set_label("Normalized Stability Score", fontsize=9)

plt.tight_layout()
plt.savefig("Visualisations/figure_stability_heatmap_research.pdf", format="pdf")
plt.show()

print("Saved research-style heatmap as figure_stability_heatmap_research.pdf")
