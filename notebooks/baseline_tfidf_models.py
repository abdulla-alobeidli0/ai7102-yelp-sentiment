# load libs
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import json

# load processed data
train_df = pd.read_csv("data/processed/train_small.csv")
test_df  = pd.read_csv("data/processed/test_small.csv")

X_all, y_all = train_df["text"].values, train_df["label"].values
X_test, y_test = test_df["text"].values, test_df["label"].values

# 80/20 split (train/val)
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
)

# tf-idf + models
tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), lowercase=True)
lr = LogisticRegression(max_iter=2000, n_jobs=-1)
svm = LinearSVC()

pipe_lr = make_pipeline(tfidf, lr)
pipe_svm = make_pipeline(tfidf, svm)

# train
pipe_lr.fit(X_train, y_train)
pipe_svm.fit(X_train, y_train)

# validate
y_val_lr = pipe_lr.predict(X_val)
y_val_svm = pipe_svm.predict(X_val)

# final test (holdout)
y_test_lr = pipe_lr.predict(X_test)
y_test_svm = pipe_svm.predict(X_test)

def summary(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": classification_report(y_true, y_pred, output_dict=True)
    }

metrics = {
    "val": {
        "tfidf_logreg": summary(y_val, y_val_lr),
        "tfidf_linearsvm": summary(y_val, y_val_svm),
    },
    "test": {
        "tfidf_logreg": summary(y_test, y_test_lr),
        "tfidf_linearsvm": summary(y_test, y_test_svm),
    }
}

Path("results/plots").mkdir(parents=True, exist_ok=True)

# confusion matrices on test set
def cm_plot(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2])
    fig = plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.xticks([0,1,2], ["neg","neu","pos"])
    plt.yticks([0,1,2], ["neg","neu","pos"])
    for i in range(3):
        for j in range(3):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("pred")
    plt.ylabel("true")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

cm_plot(y_test, y_test_lr, "results/plots/cm_tfidf_lr_test.png")
cm_plot(y_test, y_test_svm, "results/plots/cm_tfidf_svm_test.png")

with open("results/metrics_baseline_80_20.json", "w") as f:
    json.dump(metrics, f, indent=2)

# minimal output (final numbers only)
print("val  tfidf+logreg macro_f1:", round(metrics["val"]["tfidf_logreg"]["macro_f1"], 4))
print("val  tfidf+svm    macro_f1:", round(metrics["val"]["tfidf_linearsvm"]["macro_f1"], 4))
print("test tfidf+logreg macro_f1:", round(metrics["test"]["tfidf_logreg"]["macro_f1"], 4))
print("test tfidf+svm    macro_f1:", round(metrics["test"]["tfidf_linearsvm"]["macro_f1"], 4))
