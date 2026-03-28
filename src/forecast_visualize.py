import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import matplotlib.gridspec as gridspec

###################################################
# CONFIG
###################################################

EMB_FILE = "final_embeddings.npy"
FORECAST_FILE = "top10_forecast_deterministic.csv"
OUTPUT_FILE = "figure_structural_forecast_ieee_named.pdf"

###################################################
# LOAD DATA
###################################################

embeddings = np.load(EMB_FILE)
forecast_df = pd.read_csv(FORECAST_FILE)

###################################################
# UNIQUE IDS (STABLE ORDER)
###################################################

unique_ids = sorted(
    set(forecast_df["product_a_id"].tolist() +
        forecast_df["product_b_id"].tolist())
)

###################################################
# PCA PROJECTION
###################################################

pca = PCA(n_components=2)
coords = pca.fit_transform(embeddings[unique_ids])
explained = pca.explained_variance_ratio_

###################################################
# OVERLAP CORRECTION (STRONGER + ITERATIVE)
###################################################

adjusted_coords = coords.copy()

for _ in range(3):  # repeat separation passes
    for i in range(len(adjusted_coords)):
        for j in range(i+1, len(adjusted_coords)):
            dist = np.linalg.norm(adjusted_coords[i] - adjusted_coords[j])
            if dist < 0.05:
                shift = (adjusted_coords[i] - adjusted_coords[j])
                if np.linalg.norm(shift) == 0:
                    shift = np.random.rand(2) * 0.01
                shift = shift / np.linalg.norm(shift) * 0.02
                adjusted_coords[j] -= shift
                adjusted_coords[i] += shift

coord_map = {pid: adjusted_coords[i] for i, pid in enumerate(unique_ids)}

###################################################
# INDEX MAP
###################################################

index_map = {pid: idx+1 for idx, pid in enumerate(unique_ids)}

###################################################
# SHORT NAME (2 WORDS MAX)
###################################################

def short_name(name):
    words = name.split()
    return " ".join(words[:2])

name_map = {}
for _, row in forecast_df.iterrows():
    name_map[row["product_a_id"]] = short_name(row["product_a_name"])
    name_map[row["product_b_id"]] = short_name(row["product_b_name"])

###################################################
# LAYOUT USING GRIDSPEC (PROPER OUTSIDE LEGEND)
###################################################

fig = plt.figure(figsize=(10,6))
gs = gridspec.GridSpec(1, 2, width_ratios=[3.5, 1])

ax = fig.add_subplot(gs[0])

###################################################
# EDGES
###################################################

for _, row in forecast_df.iterrows():
    a = row["product_a_id"]
    b = row["product_b_id"]

    ax.plot(
        [coord_map[a][0], coord_map[b][0]],
        [coord_map[a][1], coord_map[b][1]],
        linewidth=1.8,
        alpha=0.75
    )

###################################################
# NODES
###################################################

ax.scatter(
    adjusted_coords[:,0],
    adjusted_coords[:,1],
    s=200,
    zorder=3
)

###################################################
# NODE NUMBERS
###################################################

for pid in unique_ids:
    idx = index_map[pid]
    x, y = coord_map[pid]
    ax.text(
        x, y, str(idx),
        fontsize=9,
        ha='center',
        va='center',
        color="white",
        weight='bold'
    )

###################################################
# AXES CLEAN
###################################################

ax.set_xlabel(f"Principal Component 1 ({explained[0]*100:.1f}% variance)")
ax.set_ylabel(f"Principal Component 2 ({explained[1]*100:.1f}% variance)")
ax.set_title("Structural Forecasted Co-Purchase Links")

###################################################
# LEGEND PANEL (RIGHT SIDE — TRUE OUTSIDE GRID)
###################################################

ax_leg = fig.add_subplot(gs[1])
ax_leg.axis("off")

sorted_items = sorted(index_map.items(), key=lambda x: x[1])

legend_text = "\n".join(
    [f"{idx}. {name_map.get(pid,'Product')}"
     for pid, idx in sorted_items]
)

ax_leg.text(
    0.0, 1.0,
    legend_text,
    fontsize=9,
    va='top'
)

###################################################
# SAVE
###################################################

plt.tight_layout()
plt.savefig(OUTPUT_FILE, format="pdf")
plt.close()

print(f"Saved clean IEEE-style figure to {OUTPUT_FILE}")
