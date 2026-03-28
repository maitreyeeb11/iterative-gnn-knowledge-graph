import pandas as pd

def unique_pairs(file):
    df = pd.read_csv(file)
    return set(tuple(sorted(x)) for x in zip(df.product_a, df.product_b))

batches = {}

for i in range(1, 11):
    batches[i] = unique_pairs(f"top20_batch_{i}.csv")

print("\nPair Overlap Between Consecutive Batches:\n")

for i in range(1, 10):
    overlap = len(batches[i] & batches[i+1])
    print(f"Batch {i} vs {i+1}: {overlap}/10 = {overlap*10}%")
