import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

###################################################
# DATA (Short Clean Names)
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
# BUILD GRAPH
###################################################

G = nx.Graph()

for _, row in df.iterrows():
    G.add_edge(
        row["product_a_name"],
        row["product_b_name"],
        weight=row["batches_appeared"]
    )

###################################################
# MANUAL LAYOUT (NO OVERLAP GUARANTEED)
###################################################

pos = {
    # Skyr cluster
    "Skyr Blueberry": (-1, 2),
    "Raspberry Yogurt": (0, 2),
    "Vanilla Skyr": (-2, 1.5),

    # Sparkling cluster
    "Sparkling Lemon": (-2, -1),
    "Lime Sparkling": (-3, 0),
    "Grapefruit Water": (-1, 0),

    # Greek yogurt cluster
    "Greek Blueberry": (3, 1),
    "Greek Strawberry": (2, 0),
    "Greek Peach": (4, 0),

    # Pepper cluster
    "Yellow Pepper": (1, -3),
    "Orange Pepper": (3, -3),
}

###################################################
# EDGE STYLE
###################################################

edge_colors = []
edge_widths = []

for _, _, d in G.edges(data=True):
    w = d["weight"]
    edge_widths.append(1.5 + w * 0.35)

    if w >= 10:
        edge_colors.append("#1f77b4")   # Blue
    elif w >= 8:
        edge_colors.append("#2ca02c")   # Green
    elif w >= 7:
        edge_colors.append("#ff7f0e")   # Orange
    else:
        edge_colors.append("#d62728")   # Red

###################################################
# PLOT
###################################################

plt.figure(figsize=(9, 6))

# Nodes (white fill, black border)
nx.draw_networkx_nodes(
    G,
    pos,
    node_size=1400,
    node_color="white",
    edgecolors="black",
    linewidths=1.4
)

# Edges
nx.draw_networkx_edges(
    G,
    pos,
    width=edge_widths,
    edge_color=edge_colors,
    alpha=0.95
)

###################################################
# LABELS (OFFSET TO PREVENT OVERLAP)
###################################################

label_pos = {}
for node, (x, y) in pos.items():
    label_pos[node] = (x, y + 0.25)  # shift upward

nx.draw_networkx_labels(
    G,
    label_pos,
    font_size=10,
    font_weight="medium"
)

###################################################
# LEGEND
###################################################

legend_elements = [
    Line2D([0], [0], color="#1f77b4", lw=3, label="10 Batches"),
    Line2D([0], [0], color="#2ca02c", lw=3, label="8–9 Batches"),
    Line2D([0], [0], color="#ff7f0e", lw=3, label="7 Batches"),
    Line2D([0], [0], color="#d62728", lw=3, label="6 Batches"),
]

plt.legend(
    handles=legend_elements,
    title="Stability (Batch Presence)",
    fontsize=9,
    title_fontsize=10,
    loc="upper right",
    frameon=False
)

###################################################
# AXIS + TITLE
###################################################

plt.title("Stable Co-Purchase Communities Across Batches",
          fontsize=14,
          pad=20)

plt.xlabel("Graph Layout Coordinate 1", fontsize=12)
plt.ylabel("Graph Layout Coordinate 2", fontsize=12)

plt.xticks(fontsize=9)
plt.yticks(fontsize=9)



plt.tight_layout()
plt.savefig("figure_stable_links_final.pdf",
            format="pdf",
            bbox_inches="tight")

plt.show()

print("Saved as figure_stable_links_final.pdf")
