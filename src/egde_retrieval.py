import os
import torch
import pandas as pd

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_PRODUCTS = 49688

def build_graph(batch_id):

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.join(BASE_DIR, "..")

    path = os.path.join(ROOT_DIR, "batches", f"batch_{batch_id}", "pair_counts.csv")

    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")

    df = pd.read_csv(path)

    df["product_a"] = df["product_a"].astype(int)
    df["product_b"] = df["product_b"].astype(int)
    df["count"] = df["count"].astype(float)

    df = df[
        (df["product_a"] < NUM_PRODUCTS) &
        (df["product_b"] < NUM_PRODUCTS)
    ]

    source = torch.tensor(df["product_a"].values, dtype=torch.long)
    target = torch.tensor(df["product_b"].values, dtype=torch.long)

    edge_index = torch.stack([source, target], dim=0)

    edge_index_rev = torch.stack([target, source], dim=0)
    edge_index = torch.cat([edge_index, edge_index_rev], dim=1)

    edge_weight = torch.tensor(df["count"].values, dtype=torch.float)
    edge_weight = torch.cat([edge_weight, edge_weight], dim=0)

    edge_index = edge_index.to(DEVICE)
    edge_weight = edge_weight.to(DEVICE)

    print(f"\nBatch {batch_id} Graph Built:")
    print("Edges:", edge_index.shape[1])
    print("Nodes:", NUM_PRODUCTS)

    return edge_index, edge_weight


if __name__ == "__main__":
    edge_index, edge_weight = build_graph(batch_id=1)
    print("Edge Index shape:", edge_index.shape)
    print("Edge Weight shape:", edge_weight.shape)
