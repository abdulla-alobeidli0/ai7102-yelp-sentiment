# libs
import os, json, re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# read csvs
train_df = pd.read_csv("data/processed/train_small.csv")
test_df  = pd.read_csv("data/processed/test_small.csv")

# split 80/20 from train_small for val
X_all, y_all = train_df["text"].tolist(), train_df["label"].astype(int).tolist()
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
)

# basic tokenizer
def tokenize(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s']", " ", s)
    return s.split()

# build vocab
min_freq = 3
freq = {}
for txt in X_train:
    for tok in tokenize(txt):
        freq[tok] = freq.get(tok, 0) + 1

itos = ["<pad>", "<unk>"]
for w, c in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
    if c >= min_freq:
        itos.append(w)
stoi = {w:i for i,w in enumerate(itos)}

# encode
def encode(text, max_len=256):
    toks = tokenize(text)[:max_len]
    ids = [stoi.get(t, stoi["<unk>"]) for t in toks]
    if len(ids) < max_len:
        ids += [stoi["<pad>"]] * (max_len - len(ids))
    return ids

def encode_batch(texts, max_len=256):
    arr = np.zeros((len(texts), max_len), dtype=np.int32)
    for i, t in enumerate(texts):
        arr[i] = np.array(encode(t, max_len), dtype=np.int32)
    return arr

max_len = 256
X_train_ids = encode_batch(X_train, max_len)
X_val_ids   = encode_batch(X_val, max_len)
X_test_ids  = encode_batch(test_df["text"].tolist(), max_len)

y_train = np.array(y_train, dtype=np.int64)
y_val   = np.array(y_val,   dtype=np.int64)
y_test  = test_df["label"].astype(int).to_numpy()

# load GloVe 100d (expects file in data/glove/glove.6B.100d.txt)
def load_glove(path, dim=100):
    vecs = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1: 
                continue
            w = parts[0]
            v = np.asarray(parts[1:], dtype=np.float32)
            vecs[w] = v
    return vecs

Path("data/glove").mkdir(parents=True, exist_ok=True)
# place glove.6B.100d.txt in data/glove/   We got this from stanford website

emb_dim = 100
emb = np.random.normal(0, 0.05, (len(itos), emb_dim)).astype(np.float32)
emb[stoi["<pad>"]] = 0

glove_path = "data/glove/glove.6B.100d.txt"
if os.path.exists(glove_path):
    g = load_glove(glove_path, dim=emb_dim)
    hits = 0
    for w, i in stoi.items():
        if w in g:
            emb[i] = g[w]
            hits += 1

# save artifacts
Path("data/nn").mkdir(parents=True, exist_ok=True)
np.save("data/nn/X_train_ids.npy", X_train_ids)
np.save("data/nn/X_val_ids.npy",   X_val_ids)
np.save("data/nn/X_test_ids.npy",  X_test_ids)
np.save("data/nn/y_train.npy", y_train)
np.save("data/nn/y_val.npy",   y_val)
np.save("data/nn/y_test.npy",  y_test)
np.save("data/nn/emb_matrix.npy", emb)
with open("data/nn/vocab.json", "w") as f:
    json.dump({"itos": itos}, f)