import os
import pandas as pd


DATASET_PATH = r"D:\BI\IterativeGNN100000\dataset"
results = []

for file in os.listdir(DATASET_PATH):
    if file.endswith(".csv"):
        file_path = os.path.join(DATASET_PATH, file)
        
        # Read CSV
        df = pd.read_csv(file_path)
        
        num_rows = df.shape[0]
        num_cols = df.shape[1]
        
        results.append([file, num_rows, num_cols])

# Print results neatly
print("\nDataset Statistics:\n")
print("{:<30} {:<15} {:<15}".format("File Name", "Instances (Rows)", "Features (Columns)"))
print("-" * 65)

for r in results:
    print("{:<30} {:<15} {:<15}".format(r[0], r[1], r[2]))
