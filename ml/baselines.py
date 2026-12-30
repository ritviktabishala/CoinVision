"""Classical-ML baselines on the same train/validation split as train.py.

Features: (a) 8x8x8 RGB colour histogram (hand-crafted), (b) frozen ImageNet ResNet18
embeddings (512-d, no coin training), (c) the fine-tuned model's own 512-d embeddings.
Classifiers: majority class, k-NN, logistic regression, linear SVM.

Run from the repo root:  python -m ml.baselines
Writes results/baselines.csv (features are cached in results/cache/).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from ml.dataset import CoinDataset
from ml.evaluate import DATA, OUT, load_split
from ml.inference import load_label_encoder, load_model
from ml.near_duplicates import LEAK_COSINE, nearest_train

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def colour_hist(x, bins=8):
    """x: (B,3,H,W) in [0,1] -> (B, bins^3) normalised joint RGB histogram."""
    q = (x * (bins - 1e-3)).long()
    code = q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2]
    code = code.flatten(1) + torch.arange(len(x)).unsqueeze(1) * bins ** 3
    h = torch.bincount(code.flatten(), minlength=len(x) * bins ** 3).view(len(x), -1).float()
    return h / h.sum(1, keepdim=True)


def extract(df):
    """One pass over the images, computing all three feature sets."""
    imagenet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    imagenet.fc = nn.Identity()
    finetuned = load_model(load_label_encoder())
    finetuned.fc = nn.Identity()
    imagenet.eval(), finetuned.eval()

    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    loader = DataLoader(CoinDataset(df, DATA / "train", tf), batch_size=64, num_workers=4)
    feats = {"colour_hist": [], "imagenet_r18": [], "finetuned_r18": []}
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            feats["colour_hist"].append(colour_hist(x))
            xn = (x - MEAN) / STD
            feats["imagenet_r18"].append(imagenet(xn))
            feats["finetuned_r18"].append(finetuned(xn))
            print(f"batch {i + 1}/{len(loader)}", flush=True)
    return {k: torch.cat(v).numpy() for k, v in feats.items()}


def load_features(train_df, val_df):
    cache = OUT / "cache" / "features.npz"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        both = pd.concat([train_df, val_df], ignore_index=True)
        np.savez_compressed(cache, ids=both["Id"].to_numpy(), **extract(both))
    z = np.load(cache)
    assert (z["ids"] == np.r_[train_df["Id"], val_df["Id"]]).all(), "cache from a different split"
    n = len(train_df)
    return {k: (z[k][:n], z[k][n:]) for k in ("colour_hist", "imagenet_r18", "finetuned_r18")}


def main():
    train_df, val_df, _ = load_split()
    ytr, yva = train_df["label"].to_numpy(), val_df["label"].to_numpy()
    F = load_features(train_df, val_df)

    # Fixed, untuned hyper-parameters: the validation split is only used for reporting here.
    runs = [
        ("Majority class", "none", "colour_hist", DummyClassifier(strategy="most_frequent")),
        ("Logistic regression", "Colour histogram", "colour_hist",
         make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        ("k-NN (k=1, cosine)", "ImageNet ResNet18 (frozen)", "imagenet_r18",
         make_pipeline(Normalizer(), KNeighborsClassifier(n_neighbors=1))),
        ("k-NN (k=5, cosine, distance-weighted)", "ImageNet ResNet18 (frozen)", "imagenet_r18",
         make_pipeline(Normalizer(), KNeighborsClassifier(n_neighbors=5, weights="distance"))),
        ("Logistic regression", "ImageNet ResNet18 (frozen)", "imagenet_r18",
         make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        ("Linear SVM", "ImageNet ResNet18 (frozen)", "imagenet_r18",
         make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=5000))),
        ("k-NN (k=1, cosine)", "Fine-tuned ResNet18", "finetuned_r18",
         make_pipeline(Normalizer(), KNeighborsClassifier(n_neighbors=1))),
        ("Logistic regression", "Fine-tuned ResNet18", "finetuned_r18",
         make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
    ]
    # Validation images with a near-copy in train (see ml/near_duplicates.py) inflate accuracy;
    # report each method on the full split and on the images without such a copy.
    clean = nearest_train(train_df, val_df)[1] < LEAK_COSINE
    finetuned = pd.read_csv(OUT / "val_predictions.csv")
    assert (finetuned["Id"].to_numpy() == val_df["Id"].to_numpy()).all()
    ok = finetuned["correct"].to_numpy()
    rows = [{"classifier": "Fine-tuned end-to-end (CoinVision)", "features": "ResNet18 + MLP head",
             "feature_dim": 512, "top1": round(ok.mean() * 100, 2),
             "top1_no_near_copy": round(ok[clean].mean() * 100, 2),
             "macro_f1": round(json.loads((OUT / "metrics_finetuned.json").read_text())["macro_f1"], 2),
             "fit_seconds": None}]
    for name, feat_name, key, clf in runs:
        Xtr, Xva = F[key]
        t = time.time()
        clf.fit(Xtr, ytr)
        fit_s = time.time() - t
        pred = clf.predict(Xva)
        rows.append({"classifier": name, "features": feat_name,
                     "feature_dim": 0 if feat_name == "none" else Xtr.shape[1],
                     "top1": round((pred == yva).mean() * 100, 2),
                     "top1_no_near_copy": round((pred == yva)[clean].mean() * 100, 2),
                     "macro_f1": round(f1_score(yva, pred, average="macro", zero_division=0) * 100, 2),
                     "fit_seconds": round(fit_s, 1)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "baselines.csv", index=False)
    print(f"validation images without a near-copy in train: {clean.sum()} / {len(clean)}")


if __name__ == "__main__":
    main()
