"""Check train/validation leakage: how many validation images have a near-copy
(e.g. the same photo mirrored or re-cropped) in the training split?

Uses the frozen ImageNet ResNet18 features cached by ml/baselines.py.
Run from the repo root:  python -m ml.near_duplicates
Writes results/near_duplicates.csv and results/near_duplicates_summary.json.
"""
import json

import numpy as np
import pandas as pd

from ml.evaluate import OUT, load_split


# Picked by eye from sampled pairs: >=0.99 is the same file, ~0.975-0.99 the same photo
# rotated/re-cropped (pre-augmented copies in the dataset), <0.96 different photos of one coin type.
LEAK_COSINE = 0.975


def nearest_train(train_df, val_df):
    """Index and cosine of each validation image's most similar training image."""
    z = np.load(OUT / "cache" / "features.npz")
    n = len(train_df)
    assert (z["ids"] == np.r_[train_df["Id"], val_df["Id"]]).all(), "cache from a different split"
    f = z["imagenet_r18"]
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    sim = f[n:] @ f[:n].T  # cosine similarity, val x train
    nn_idx = sim.argmax(1)
    return nn_idx, sim[np.arange(len(sim)), nn_idx]


def main():
    train_df, val_df, _ = load_split()
    nn_idx, nn_sim = nearest_train(train_df, val_df)

    preds = pd.read_csv(OUT / "val_predictions.csv")
    assert (preds["Id"].to_numpy() == val_df["Id"].to_numpy()).all()
    out = pd.DataFrame({
        "val_id": val_df["Id"], "nearest_train_id": train_df["Id"].to_numpy()[nn_idx],
        "cosine": nn_sim.round(4),
        "same_class": val_df["label"].to_numpy() == train_df["label"].to_numpy()[nn_idx],
        "model_correct": preds["correct"],
    })
    out.sort_values("cosine", ascending=False).to_csv(OUT / "near_duplicates.csv", index=False)

    summary = {}
    for t in (0.95, LEAK_COSINE, 0.99):
        dup = out["cosine"] >= t
        summary[f"cos>={t}"] = {
            "val_images": int(dup.sum()), "percent_of_val": round(dup.mean() * 100, 2),
            "acc_on_these": round(out.loc[dup, "model_correct"].mean() * 100, 2) if dup.any() else None,
            "acc_on_rest": round(out.loc[~dup, "model_correct"].mean() * 100, 2),
        }
    (OUT / "near_duplicates_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
