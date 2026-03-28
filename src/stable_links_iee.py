import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec

###################################################
# DATA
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
# MANUAL LAYOUT (CLEAR + SEPARATED)
###################################################

pos = {
    # Skyr cluster
    "Skyr Blueberry": (-1.5, 2.2),
    "Raspberry Yogurt": (0, 2.2),
    "Vanilla Skyr": (-2.5, 1.6),

    # Sparkling cluster
    "Sparkling Lemon": (-2.5, -1.2),
    "Lime Sparkling": (-3.6, -0.2),
    "Grapefruit Water": (-1.4, -0.2),

    # Greek cluster
    "Greek Blueberry": (3.5, 1.3),
    "Greek Strawberry": (2.4, 0.2),
    "Greek Peach": (4.6, 0.2),

    # Pepper cluster
    "Yellow Pepper": (1.2, -3.0),
    "Orange Pepper": (3.2, -3.0),
}

###################################################
# EDGE STYLE
###################################################

edge_colors = []
edge_widths = []

for _, _, d in G.edges(data=True):
    w = d["weight"]
    edge_widths.append(1.8 + w * 0.35)

    if w >= 10:
        edge_colors.append("#1f77b4")   # Blue
    elif w >= 8:
        edge_colors.append("#2ca02c")   # Green
    elif w >= 7:
        edge_colors.append("#ff7f0e")   # Orange
    else:
        edge_colors.append("#d62728")   # Red

###################################################
# FIGURE LAYOUT (GRAPH + LEGEND PANEL)
###################################################

fig = plt.figure(figsize=(10,6))
gs = gridspec.GridSpec(1, 2, width_ratios=[3.5, 1])

ax = fig.add_subplot(gs[0])

###################################################
# DRAW GRAPH
###################################################

nx.draw_networkx_nodes(
    G,
    pos,
    node_size=1500,
    node_color="white",
    edgecolors="black",
    linewidths=1.6,
    ax=ax
)

nx.draw_networkx_edges(
    G,
    pos,
    width=edge_widths,
    edge_color=edge_colors,
    alpha=0.95,
    ax=ax
)

# Slight upward shift for labels
label_pos = {node: (x, y + 0.28) for node, (x, y) in pos.items()}

nx.draw_networkx_labels(
    G,
    label_pos,
    font_size=10,
    font_weight="medium",
    ax=ax
)

###################################################
# CLEAN AXIS
###################################################

ax.set_title("Stable Co-Purchase Communities Across Batches",
             fontsize=14,
             pad=20)

ax.set_xlabel("Graph Layout Coordinate 1", fontsize=12)
ax.set_ylabel("Graph Layout Coordinate 2", fontsize=12)

ax.tick_params(labelsize=9)

###################################################
# LEGEND PANEL (RIGHT SIDE)
###################################################

ax_leg = fig.add_subplot(gs[1])
ax_leg.axis("off")

legend_elements = [
    Line2D([0], [0], color="#1f77b4", lw=4, label="10 Batches"),
    Line2D([0], [0], color="#2ca02c", lw=4, label="8–9 Batches"),
    Line2D([0], [0], color="#ff7f0e", lw=4, label="7 Batches"),
    Line2D([0], [0], color="#d62728", lw=4, label="6 Batches"),
]

ax_leg.legend(
    handles=legend_elements,
    title="Stability (Batch Presence)",
    loc="upper left",
    frameon=False,
    fontsize=10,
    title_fontsize=11
)

###################################################
# SAVE
###################################################

plt.tight_layout()
plt.savefig("figure_stable_links_ieee_clean.pdf",
            format="pdf")
plt.close()

print("Saved as figure_stable_links_ieee_clean.pdf")
