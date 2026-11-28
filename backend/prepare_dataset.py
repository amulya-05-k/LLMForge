import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_FOLDER = os.path.join(BASE_DIR, "uploaded_datasets")

INPUT_FILE = os.path.join(DATASET_FOLDER, "customer_support.csv")
TRAIN_FILE = os.path.join(DATASET_FOLDER, "customer_support_train.csv")
TEST_FILE = os.path.join(DATASET_FOLDER, "customer_support_test.csv")

print("================================")
print("LLMForge Dataset Preparation")
print("================================")

print("\nLoading dataset:")
print(INPUT_FILE)

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print(f"\nOriginal records: {len(df)}")
print(f"Columns: {list(df.columns)}")

required_columns = ["instruction", "response"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

# Remove rows with missing instruction or response
df = df.dropna(subset=["instruction", "response"])

# Remove duplicate instruction/response pairs
df = df.drop_duplicates(
    subset=["instruction", "response"]
).reset_index(drop=True)

print(f"Records after cleaning: {len(df)}")

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Select 4,000 records
total_records = min(4000, len(df))

df = df.iloc[:total_records].copy()

# 80/20 split
train_size = int(total_records * 0.8)

train_df = df.iloc[:train_size].copy()
test_df = df.iloc[train_size:].copy()

# Save datasets
train_df.to_csv(TRAIN_FILE, index=False, encoding="utf-8")
test_df.to_csv(TEST_FILE, index=False, encoding="utf-8")

print("\n================================")
print("DATASET PREPARATION COMPLETE")
print("================================")

print(f"\nTraining records: {len(train_df)}")
print(f"Test records: {len(test_df)}")

print("\nTraining dataset:")
print(TRAIN_FILE)

print("\nTest dataset:")
print(TEST_FILE)

print("\n================================")
print("READY FOR LLMFORGE")
print("================================")