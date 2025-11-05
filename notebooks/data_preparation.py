from datasets import load_dataset
import pandas as pd
from sklearn.model_selection import train_test_split
import os

# load yelp dataset
ds = load_dataset("yelp_review_full")

# map 1–5 stars to 0/1/2
def label_map(label):
    stars = label + 1
    if stars in [1, 2]:
        return 0  # negative
    elif stars == 3:
        return 1  # neutral
    else:
        return 2  # positive

# split -> dataframe
def to_df(split):
    texts = split["text"]
    labels = [label_map(x) for x in split["label"]]
    return pd.DataFrame({"text": texts, "label": labels})

train_df = to_df(ds["train"])
test_df = to_df(ds["test"])

# smaller train for faster runs
subset_size = 100000  # Increased from 10000 to 100000
train_small, _ = train_test_split(
    train_df,
    train_size=subset_size,
    stratify=train_df["label"],
    random_state=42
)

# stratified test subset
test_size = 20000  # Increased from 5000 to 20000
test_small, _ = train_test_split(
    test_df,
    train_size=test_size,
    stratify=test_df["label"],
    random_state=42
)

os.makedirs("data/processed", exist_ok=True)
train_small.to_csv("data/processed/train_small.csv", index=False)
test_small.to_csv("data/processed/test_small.csv", index=False)
