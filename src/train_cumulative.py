import os
import torch
import pandas as pd
from torch_geometric.nn import GCNConv
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_PRODUCTS = 49688
EMB_DIM = 128
EPOCHS_PER_BATCH = 10
LR = 0.001

###################################################
# DELETE OLD MODEL (Force Clean Restart)
###################################################

if os.path.exists("cumulative_model.pt"):
    os.remove("cumulative_model.pt")
    print("Old model deleted. Starting fresh.")

# delete old top20 files
for i in range(1, 11):
    file = f"top20_batch_{i}.csv"
    if os.path.exists(file):
        os.remove(file)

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
# GRAPH BUILDER
###################################################

def build_graph(batch_id):

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.join(BASE_DIR, "..")

    path = os.path.join(ROOT_DIR, "batches", f"batch_{batch_id}", "pair_counts.csv")

    df = pd.read_csv(path)

    source = torch.tensor(df["product_a"].values, dtype=torch.long)
    target = torch.tensor(df["product_b"].values, dtype=torch.long)

    edge_index = torch.stack([source, target], dim=0)
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

    edge_weight = torch.tensor(df["count"].values, dtype=torch.float)
    edge_weight = torch.cat([edge_weight, edge_weight], dim=0)

    return edge_index.to(DEVICE), edge_weight.to(DEVICE)

###################################################
# INITIALIZE MODEL
###################################################

model = ProductGCN().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

###################################################
# TRAINING LOOP
###################################################

for batch_id in range(1, 11):

    print(f"\n==============================")
    print(f"Training on Batch {batch_id}")
    print(f"==============================")

    edge_index, edge_weight = build_graph(batch_id)

    model.train()

    for epoch in range(EPOCHS_PER_BATCH):

        optimizer.zero_grad()

        embeddings = model(edge_index, edge_weight)

        row, col = edge_index
        diff = embeddings[row] - embeddings[col]
        loss = (diff.pow(2).sum(dim=1) * edge_weight).mean()

        loss.backward()
        optimizer.step()

    print("Final Loss:", round(loss.item(), 4))

    torch.save(model.state_dict(), "cumulative_model.pt")

    ###################################################
    # SAFE TOP-20 EXTRACTION (NO FULL MATRIX)
    ###################################################

    model.eval()
    with torch.no_grad():
        embeddings = model(edge_index, edge_weight)

    row, col = edge_index
    scores = (embeddings[row] * embeddings[col]).sum(dim=1)

    topk = torch.topk(scores, 20)

    top_pairs = []
    for idx in topk.indices:
        a = row[idx].item()
        b = col[idx].item()
        top_pairs.append((a, b))

    df_top = pd.DataFrame(top_pairs, columns=["product_a", "product_b"])
    df_top.to_csv(f"top20_batch_{batch_id}.csv", index=False)

    print(f"Saved top20_batch_{batch_id}.csv")

print("\nCumulative Training Completed Successfully")
