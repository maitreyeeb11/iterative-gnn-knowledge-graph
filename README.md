# Cumulative Graph Neural Network for Scalable Product Embedding and Link Forecasting

📌 A scalable Graph Neural Network framework for learning product embeddings and forecasting co-purchase relationships from large-scale retail transaction data.

This project combines **Knowledge Graphs** and **Graph Neural Networks (GNNs)** to model complex relationships among users, orders, products, aisles and departments using the **Instacart 2017 Market Basket Analysis Dataset**.

Unlike traditional Graph Convolutional Networks (GCNs) that require the entire graph to fit into memory, the proposed **Cumulative Graph Neural Network (C-GNN)** learns incrementally from graph partitions while preserving structural consistency across batches.

---

## Problem Statement

Large transactional datasets often contain:

- Millions of orders
- Hundreds of thousands of users
- Tens of thousands of products
- Complex multi-hop relationships

Traditional GNN approaches face several challenges:

- High memory consumption
- Scalability limitations
- Structural information loss during graph partitioning

This project addresses these issues through **cumulative graph learning** and **stability-aware link reinforcement**.

---

## Dataset

### Instacart Market Basket Analysis Dataset (2017)

| Entity | Count |
|----------|----------:|
| Users | 206,209 |
| Orders | 3,421,083 |
| Products | 49,688 |
| Aisles | 134 |
| Departments | 21 |

---

## Knowledge Graph Construction

The relational dataset is transformed into a **multi-relational knowledge graph** consisting of five primary entities:

### Entities

- User
- Order
- Product
- Aisle
- Department

### Relationships

- User places Order
- Order contains Product
- Product belongs to Aisle
- Product belongs to Department
- Aisle belongs to Department

This structure enables:

- Multi-hop reasoning
- Graph-based analytics
- Relationship discovery
- Enterprise-scale knowledge representation

---

## Proposed C-GNN Framework

### 1. Data Partitioning

- Dataset divided into 10 disjoint batches
- Each batch processed independently
- Reduces memory overhead during training

### 2. Co-Purchase Graph Generation

- Product pairs extracted from purchase baskets
- Co-occurrence frequencies computed
- Weak associations filtered using threshold constraints

### 3. Stability-Aware Reinforcement

- Relationships retained only if observed across multiple batches
- Eliminates noisy and unstable co-purchase links
- Preserves meaningful structural patterns

### 4. Cumulative Graph Learning

- Product embeddings learned incrementally
- Knowledge retained across training iterations
- Structural consistency preserved across partitions

### 5. Link Forecasting

- Cosine similarity applied to learned embeddings
- Existing links excluded from prediction
- Top potential co-purchase relationships identified

---

## Tech Stack

### Graph Learning
- PyTorch
- PyTorch Geometric
- Graph Convolutional Networks (GCN)

### Data Processing
- Pandas
- NumPy

### Knowledge Graph & Visualization
- Neo4j
- NetworkX
- Matplotlib

### Programming Language
- Python

---

## Key Contributions

✅ Multi-relational retail knowledge graph construction

✅ Stability-aware cumulative graph learning

✅ Scalable product embedding generation

✅ Cross-batch structural reinforcement

✅ Co-purchase link forecasting

---

## Results

The proposed framework successfully:

- Reduced memory requirements through incremental graph training
- Preserved stable co-purchase relationships across graph partitions
- Generated meaningful product embeddings
- Forecasted future co-purchase links using graph representation learning
- Enabled scalable graph analytics on enterprise-scale retail data



