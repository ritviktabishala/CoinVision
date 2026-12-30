"""Evaluate the trained classifier on the validation split used in train.py.

Run from the repo root:  python -m ml.evaluate
Writes CSV/JSON results and Grad-CAM overlays to results/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from ml.dataset import CoinDataset
from ml.gradcam import generate_gradcam
from ml.inference import get_inference_transform, load_label_encoder, load_model

ROOT = Path(__file__).parent.parent
DATA = ROOT / "datasets"
OUT = ROOT / "results"


def load_split():
    """Rebuild train.py's exact stratified 80/20 split (same encoder, same seed)."""
    df = pd.read_csv(DATA / "train.csv")
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["Class"])
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), le


def parse_class(name):
    """'1 Cent,Australian dollar,australia' -> (denomination, currency, country)."""
    denom, currency, country = (p.strip().lower() for p in name.rsplit(",", 2))
    return denom, currency, country


def main():
    OUT.mkdir(exist_ok=True)
    train_df, val_df, le = load_split()
    saved_le = load_label_encoder()
    assert list(saved_le.classes_) == list(le.classes_), "label encoder differs from training"

    model = load_model(saved_le)
    loader = DataLoader(CoinDataset(val_df, DATA / "train", get_inference_transform()),
                        batch_size=64, shuffle=False, num_workers=4)

    logits = []
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            logits.append(model(x))
            print(f"batch {i + 1}/{len(loader)}", flush=True)
    probs = torch.softmax(torch.cat(logits), 1).numpy()
    y = val_df["label"].to_numpy()
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, 1)[:, :5]
    conf = probs.max(1)

    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    metrics = {
        "n_val": int(len(y)),
        "n_classes": int(len(le.classes_)),
        "top1": float((pred == y).mean() * 100),
        "top3": float((top5[:, :3] == y[:, None]).any(1).mean() * 100),
        "top5": float((top5 == y[:, None]).any(1).mean() * 100),
        "balanced_acc": float(balanced_accuracy_score(y, pred) * 100),
        "macro_precision": float(p * 100),
        "macro_recall": float(r * 100),
        "macro_f1": float(f1 * 100),
        "weighted_f1": float(wf1 * 100),
        "mean_conf_correct": float(conf[pred == y].mean() * 100),
        "mean_conf_wrong": float(conf[pred != y].mean() * 100),
    }

    # Per-prediction table (the raw result everything else is derived from).
    names = le.classes_
    parts_true = [parse_class(n) for n in names[y]]
    parts_pred = [parse_class(n) for n in names[pred]]
    preds = pd.DataFrame({
        "Id": val_df["Id"], "true": names[y], "pred": names[pred],
        "top2": names[top5[:, 1]], "top3": names[top5[:, 2]],
        "confidence": conf.round(4), "correct": pred == y,
        "true_country": [t[2] for t in parts_true], "pred_country": [q[2] for q in parts_pred],
    })
    preds.to_csv(OUT / "val_predictions.csv", index=False)

    # E4: what kind of mistake? (wrong denomination of the right currency vs. wrong country)
    kinds = []
    for t, q, ok in zip(parts_true, parts_pred, preds["correct"]):
        if ok:
            kinds.append("correct")
        elif t[2] == q[2] and t[1] == q[1]:
            kinds.append("same currency, wrong denomination")
        elif t[1] == q[1]:  # e.g. Euro: one face is identical across countries
            kinds.append("same currency, wrong country")
        elif t[2] == q[2]:
            kinds.append("same country, wrong currency")
        else:
            kinds.append("wrong country")
    err = pd.Series(kinds).value_counts().rename_axis("outcome").reset_index(name="count")
    err["percent_of_val"] = (err["count"] / len(y) * 100).round(2)
    err.to_csv(OUT / "error_types.csv", index=False)
    metrics["country_acc"] = float((preds["true_country"] == preds["pred_country"]).mean() * 100)
    euro = np.array([t[1] == "euro" for t in parts_true])
    metrics["euro_acc"] = float(preds["correct"][euro].mean() * 100)
    metrics["non_euro_acc"] = float(preds["correct"][~euro].mean() * 100)

    # Per-class accuracy vs. how many training images the class had.
    train_counts = train_df["label"].value_counts()
    cm = confusion_matrix(y, pred, labels=range(len(names)))
    support = cm.sum(1)
    per_class = pd.DataFrame({
        "class": names, "train_images": train_counts.reindex(range(len(names))).to_numpy(),
        "val_images": support, "val_correct": np.diag(cm),
    })
    per_class["val_acc"] = (per_class["val_correct"] / per_class["val_images"] * 100).round(2)
    per_class.to_csv(OUT / "per_class_accuracy.csv", index=False)

    per_country = (preds.assign(n=1).groupby("true_country")
                   .agg(val_images=("n", "sum"), acc=("correct", "mean")).reset_index())
    per_country["acc"] = (per_country["acc"] * 100).round(2)
    per_country.sort_values("val_images", ascending=False).to_csv(OUT / "per_country_accuracy.csv", index=False)

    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(np.argsort(-off, axis=None)[:15], off.shape)
    pd.DataFrame({"true": names[i], "predicted": names[j], "count": off[i, j]}).to_csv(
        OUT / "top_confusions.csv", index=False)

    # Accuracy if the app only answers when confident enough (coverage trade-off).
    rows = []
    for t in [0.0, 0.3, 0.5, 0.7, 0.9]:
        keep = conf >= t
        rows.append({"threshold": t, "coverage": round(keep.mean() * 100, 2),
                     "accuracy": round((pred[keep] == y[keep]).mean() * 100, 2) if keep.any() else None})
    pd.DataFrame(rows).to_csv(OUT / "confidence_coverage.csv", index=False)

    (OUT / "metrics_finetuned.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # E5: Grad-CAM on the 3 most confident correct and 3 most confident wrong predictions.
    cam_dir = OUT / "gradcam"
    cam_dir.mkdir(exist_ok=True)
    ds = CoinDataset(val_df, DATA / "train")
    tf = get_inference_transform()
    picks = (preds[preds.correct].nlargest(3, "confidence").index.tolist()
             + preds[~preds.correct].nlargest(3, "confidence").index.tolist())
    rows = []
    for k in picks:
        img = Image.open(ds.paths[str(val_df.loc[k, "Id"])]).convert("RGB").resize((224, 224))
        overlay = generate_gradcam(tf(img).unsqueeze(0), img, model, model.layer4[-1])
        tag = "correct" if preds.loc[k, "correct"] else "wrong"
        fname = f"{tag}_{val_df.loc[k, 'Id']}"
        img.save(cam_dir / f"{fname}_input.png")
        Image.fromarray(overlay).save(cam_dir / f"{fname}_cam.png")
        rows.append({"file": fname, "true": preds.loc[k, "true"], "pred": preds.loc[k, "pred"],
                     "confidence": preds.loc[k, "confidence"]})
    pd.DataFrame(rows).to_csv(cam_dir / "index.csv", index=False)


if __name__ == "__main__":
    main()
