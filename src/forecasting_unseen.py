import os
import torch
import pandas as pd
import numpy as np
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

###################################################
# CONFIG
###################################################

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_PRODUCTS = 49688
EMB_DIM = 128
TOTAL_BATCHES = 10
MODEL_PATH = "cumulative_model.pt"

# Deterministic search limit (first N products)
SEARCH_LIMIT = 2000   # You can increase to 3000 if GPU allows

###################################################
# MODEL
###################################################

class ProductGCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(NUM_PRODUCTS, EMB_DIM)
        self.conv1 = GCNConv(EMB_DIM, EMB_DIM)
        self.conv2 = GCNConv(EMB_DIM, EMB_DIM)

    def forward(self, edge_index, edge_weight):
        x = self.embedding.weight
        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)
        x = self.conv2(x, edge_index, edge_weight)
        return x

###################################################
# LOAD EDGES
###################################################

def load_edges(batch_id):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.join(BASE_DIR, "..")
    path = os.path.join(ROOT_DIR, "batches", f"batch_{batch_id}", "pair_counts.csv")
    return pd.read_csv(path)

###################################################
# LOAD PRODUCT NAMES
###################################################

def load_product_names():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.join(BASE_DIR, "..")
    product_path = os.path.join(ROOT_DIR, "dataset", "products.csv")
    df = pd.read_csv(product_path)
    return dict(zip(df["product_id"], df["product_name"]))

###################################################
# BUILD UNION GRAPH
###################################################

all_sources = []
all_targets = []
all_weights = []
existing_set = set()

for batch_id in range(1, TOTAL_BATCHES + 1):
    df = load_edges(batch_id)

    for _, row in df.iterrows():
        a = int(row["product_a"])
        b = int(row["product_b"])
        w = float(row["count"])

        all_sources.append(a)
        all_targets.append(b)
        all_weights.append(w)

        existing_set.add((a, b))
        existing_set.add((b, a))

source_tensor = torch.tensor(all_sources, dtype=torch.long)
target_tensor = torch.tensor(all_targets, dtype=torch.long)

edge_index = torch.stack([source_tensor, target_tensor], dim=0)
edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

edge_weight = torch.tensor(all_weights, dtype=torch.float)
edge_weight = torch.cat([edge_weight, edge_weight], dim=0)

edge_index = edge_index.to(DEVICE)
edge_weight = edge_weight.to(DEVICE)

###################################################
# LOAD MODEL
###################################################

model = ProductGCN().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

print("\nComputing normalized embeddings...\n")

with torch.no_grad():
    embeddings = model(edge_index, edge_weight)

# Normalize embeddings (IMPORTANT)
embeddings = F.normalize(embeddings, p=2, dim=1)
np.save("final_embeddings.npy", embeddings.cpu().numpy())

###################################################
# DETERMINISTIC FORECAST
###################################################

print("Forecasting deterministically (no randomness)...\n")

candidates = []

for a in range(SEARCH_LIMIT):
    for b in range(a + 1, SEARCH_LIMIT):

        if (a, b) in existing_set:
            continue

        score = torch.dot(embeddings[a], embeddings[b]).item()
        candidates.append((a, b, score))

# Sort by cosine similarity
candidates = sorted(candidates, key=lambda x: x[2], reverse=True)

top10 = candidates[:10]

###################################################
# LOAD NAMES
###################################################

product_names = load_product_names()

###################################################
# DISPLAY RESULTS
###################################################

print("========================================")
print("TOP 10 FORECASTED FUTURE LINKS (DETERMINISTIC)")
print("========================================")

results = []

for i, (a, b, score) in enumerate(top10):
    name_a = product_names.get(a, f"Product {a}")
    name_b = product_names.get(b, f"Product {b}")

    print(f"{i+1}. {name_a}  <-->  {name_b}  | Cosine: {round(score,4)}")

    results.append([a, name_a, b, name_b, score])

print("========================================")

df_out = pd.DataFrame(results,
                      columns=["product_a_id",
                               "product_a_name",
                               "product_b_id",
                               "product_b_name",
                               "cosine_similarity"])

df_out.to_csv("top10_forecast_deterministic.csv", index=False)

print("\nSaved as top10_forecast_deterministic.csv")

###################################################
# BASELINE COMPARISON (DETERMINISTIC)
###################################################

baseline_scores = []

for a in range(100):
    for b in range(a + 1, 200):
        score = torch.dot(embeddings[a], embeddings[b]).item()
        baseline_scores.append(score)

print("\nBaseline cosine mean:", round(np.mean(baseline_scores), 4))
print("Top-10 cosine mean:", round(np.mean([x[2] for x in top10]), 4))
