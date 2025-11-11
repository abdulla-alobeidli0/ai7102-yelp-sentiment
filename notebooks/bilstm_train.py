# libs
import json
import numpy as np
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# seeds
torch.manual_seed(42)
np.random.seed(42)

# load arrays
X_train = np.load("data/nn/X_train_ids.npy")
X_val   = np.load("data/nn/X_val_ids.npy")
X_test  = np.load("data/nn/X_test_ids.npy")
y_train = np.load("data/nn/y_train.npy")
y_val   = np.load("data/nn/y_val.npy")
y_test  = np.load("data/nn/y_test.npy")
emb_mat = np.load("data/nn/emb_matrix.npy")

# dataset
class NpDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).long()
        self.y = torch.from_numpy(y).long()
    def __len__(self): return self.X.size(0)
    def __getitem__(self, i): return self.X[i], self.y[i]

bs = 128  # Increased to 128 to utilize 16GB VRAM
train_dl = DataLoader(NpDataset(X_train, y_train), batch_size=bs, shuffle=True)
val_dl   = DataLoader(NpDataset(X_val,   y_val),   batch_size=bs, shuffle=False)
test_dl  = DataLoader(NpDataset(X_test,  y_test),  batch_size=bs, shuffle=False)

# model: pack -> 2-layer lstm -> pad back -> attention pooling
class BiLSTM(nn.Module):
    def __init__(self, emb_matrix, hidden=256, num_classes=3, drop=0.5, freeze=False):
        super().__init__()
        n_tok, d = emb_matrix.shape
        self.emb = nn.Embedding(n_tok, d, padding_idx=0)
        self.emb.weight.data.copy_(torch.from_numpy(emb_matrix))
        self.emb.weight.requires_grad = not freeze
        self.lstm = nn.LSTM(d, hidden, batch_first=True, bidirectional=True, num_layers=2, dropout=drop)
        self.dropout = nn.Dropout(drop)
        # Attention mechanism
        self.attention = nn.Linear(hidden * 2, 1)
        self.fc = nn.Linear(hidden * 2, num_classes)
    def forward(self, x, lengths):
        e = self.emb(x)
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.lstm(packed)
        o, _ = pad_packed_sequence(out_packed, batch_first=True, total_length=x.size(1))
        # Attention pooling
        mask = (x != 0).unsqueeze(-1)
        attn_scores = self.attention(o).squeeze(-1)  # [batch, seq_len]
        attn_scores = attn_scores.masked_fill(~mask.squeeze(-1), float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)  # [batch, seq_len, 1]
        feat = (o * attn_weights).sum(dim=1)  # [batch, hidden*2]
        feat = self.dropout(feat)
        return self.fc(feat)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BiLSTM(emb_mat, hidden=512, num_classes=3, drop=0.5, freeze=False).to(device)

# loss with class weights
from collections import Counter
cnt = Counter(y_train.tolist()); total = sum(cnt.values())
weights = torch.tensor([total / cnt[i] for i in range(3)], dtype=torch.float32).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

# optim
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

def run_epoch(dl, train=True):
    if train: model.train()
    else: model.eval()
    losses, ys, ps = [], [], []
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        lengths = (xb != 0).sum(dim=1)
        # Skip batches with any empty sequences
        if (lengths == 0).any():
            continue
        with torch.set_grad_enabled(train):
            logits = model(xb, lengths)
            loss = criterion(logits, yb)
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        losses.append(loss.detach().cpu().item())
        ys.append(yb.detach().cpu().numpy())
        ps.append(logits.detach().cpu().argmax(1).numpy())
    y_true = np.concatenate(ys); y_pred = np.concatenate(ps)
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="macro")
    return float(np.mean(losses)), float(acc), float(f1)

# train with early stopping on val macro-F1
best_f1, best_state, patience, max_pat = 0.0, None, 0, 4
for _ in range(15):
    run_epoch(train_dl, train=True)
    _, _, va_f1 = run_epoch(val_dl, train=False)
    if va_f1 > best_f1:
        best_f1, best_state, patience = va_f1, {k: v.cpu() for k, v in model.state_dict().items()}, 0
    else:
        patience += 1
        if patience > max_pat:
            break

if best_state is not None:
    model.load_state_dict(best_state)

# final eval
_, _, val_f1  = run_epoch(val_dl,  train=False)
_, _, test_f1 = run_epoch(test_dl, train=False)

# save
Path("models").mkdir(exist_ok=True)
torch.save(model.state_dict(), "models/bilstm_best.pt")
Path("results").mkdir(exist_ok=True)
with open("results/metrics_bilstm.json", "w") as f:
    json.dump({"val_macro_f1": val_f1, "test_macro_f1": test_f1}, f, indent=2)

# final numbers only
print("val  bilstm macro_f1:", round(val_f1, 4))
print("test bilstm macro_f1:", round(test_f1, 4))
