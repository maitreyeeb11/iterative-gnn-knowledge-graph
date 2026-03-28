import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np
# -----------------------------
# SETTINGS
# -----------------------------
MODEL_PATH = "cumulative_model.pt"
NUM_PRODUCTS = 49688
EMB_DIM = 128

# -----------------------------
# Define minimal embedding model
# -----------------------------
class ProductEmbedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(NUM_PRODUCTS, EMB_DIM)

    def forward(self):
        return self.embedding.weight


# -----------------------------
# Load trained embedding weights
# -----------------------------
model = ProductEmbedding()
state_dict = torch.load(MODEL_PATH, map_location="cpu")

model.embedding.weight.data = state_dict["embedding.weight"]
model.eval()

with torch.no_grad():
    embeddings = model().numpy()

# -----------------------------
# PCA Reduction to 2D
# -----------------------------
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(embeddings)

# -----------------------------
# Plot
# -----------------------------
# Stable product IDs (from your results)
stable_ids = [
    28465, 36865,
    21709, 35221,
    4957, 33754, 33787,
    24799,
    44632,
    2295, 15290
]

stable_ids = np.array(stable_ids)

plt.figure()

# Plot all products lightly
plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], s=1)

# Highlight stable products
plt.scatter(
    embeddings_2d[stable_ids, 0],
    embeddings_2d[stable_ids, 1],
    s=50
)

plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("Stable Product Clusters in Embedding Space")

plt.show()