# 🪙 CoinVision

CoinVision is a Transfer Learning-powered coin classification platform that identifies coins from around the world using a fine-tuned ResNet18 model and provides visual explanations through Grad-CAM.

The project combines Computer Vision, Explainable AI, FastAPI, SQLAlchemy, and a web-based interface into a complete end-to-end machine learning application.

---

## 🚀 Features

* 🌍 Multi-class coin classification across **315+ coin categories**
* 🧠 Transfer Learning using a fine-tuned ResNet18 model
* 🔥 Grad-CAM Explainable AI visualizations
* 🎯 Top-3 prediction support with confidence scores
* ⚡ FastAPI REST API backend
* 🗄️ SQLAlchemy + SQLite prediction history storage
* 🖼️ Interactive web interface for image uploads
* 📊 Validation-based model checkpointing and training pipeline

---

# 📸 Application Preview

## Home Dashboard

The main interface for uploading images and interacting with the system.

![Home Dashboard](screenshots/home.png)

---

## Coin Classification

Predict a coin's denomination and country using the trained model.

![Prediction Result](screenshots/prediction.png)

---

## Explainable AI with Grad-CAM

Visualize which regions of the image influenced the model's prediction.

![Grad-CAM Visualization](screenshots/gradcam.png)

---

## Training Progress

Multi-phase fine-tuning strategy used during training.

![Training Progress](screenshots/multi_phase_training.png)

---

## Best Validation Checkpoint

Model performance tracking and checkpoint selection.

![Best Epoch](screenshots/best_epoch.png)

---

## Development Notebook

Experimentation and model development workflow.

![Notebook](screenshots/notebook.png)

---

# 🏗️ System Architecture

```text
User Upload
     │
     ▼
 FastAPI Backend
     │
     ▼
 ResNet18 Model
     │
     ├── Prediction
     ├── Top-3 Predictions
     └── Grad-CAM Heatmap
     │
     ▼
 Frontend Visualization
```

---

# 🤖 Machine Learning Pipeline

## Dataset

* ~10,000 coin images
* 315+ unique classes
* Stratified train-validation split
* Data augmentation:

  * Random Crop
  * Horizontal Flip
  * Rotation
  * Color Jitter

## Model

* Backbone: ResNet18
* Pretrained on ImageNet
* Transfer Learning
* Multi-phase fine-tuning

### Phase 1

Train only the classification head.

### Phase 2

Unfreeze Layer4 and continue fine-tuning with a smaller learning rate.

---

# 🔥 Explainable AI

CoinVision integrates Grad-CAM (Gradient-weighted Class Activation Mapping) to make model predictions interpretable.

Rather than acting as a black box, the model highlights the regions of the coin image that contributed most to the final prediction.

This allows users to understand why a prediction was made and verify whether the model is focusing on meaningful visual features.

---

# 📊 Evaluation

All numbers below are on the 2,074-image validation split that `ml/train.py` creates (stratified 80/20, seed 42). `ml/evaluate.py` rebuilds that exact split and reproduces the logged 70.88%.

Dataset: [dataset-coin-classification on Kaggle](https://www.kaggle.com/datasets/ayachihoub/dataset-coin-classification) (Apache 2.0), labelled `train` folder only. Place `train.csv` and `train/` under `datasets/`.

## Run it

From the repo root, in this order (a CPU is enough; roughly 15–20 minutes in total):

```bash
python -m ml.evaluate          # fine-tuned model: metrics, errors, Grad-CAM  (~3 min)
python -m ml.baselines         # extracts and caches features, fits the baselines (most of the time; the linear SVM alone ~10 min)
python -m ml.near_duplicates   # train/validation near-copy audit             (seconds)
```

The order matters: `ml.baselines` needs `results/val_predictions.csv` from `ml.evaluate`, and `ml.near_duplicates` needs that file plus the feature cache (`results/cache/`, git-ignored) that `ml.baselines` writes.

## Main results

| Features | Classifier | Top-1, all val (%) | Top-1, leak-free (%) | Macro-F1 (%) |
|---|---|---|---|---|
| Fine-tuned ResNet18 | Logistic regression | **79.8** | **68.0** | **77.1** |
| ImageNet ResNet18 (frozen) | Logistic regression | 77.2 | 63.6 | 73.2 |
| Fine-tuned ResNet18 | 1-NN (cosine) | 76.1 | 61.7 | 71.2 |
| ImageNet ResNet18 (frozen) | Linear SVM | 75.8 | 61.7 | 70.6 |
| **Fine-tuned ResNet18** | **MLP head, end-to-end (this app)** | 70.9 | 56.8 | 66.3 |
| ImageNet ResNet18 (frozen) | 1-NN (cosine) | 70.4 | 51.9 | 64.1 |
| ImageNet ResNet18 (frozen) | 5-NN (cosine, distance-weighted) | 69.4 | 50.3 | 63.2 |
| Colour histogram | Logistic regression | 37.5 | 12.4 | 29.0 |
| — | Majority class | 1.1 | 1.6 | 0.0 |

*Leak-free* means the 1,198 validation images that have no near-copy in the training split.

What the evaluation found:

* **The features are better than the head.** A logistic regression on the fine-tuned network's own 512-d features scores 8.9 points higher than the network's softmax head.
* **The random split leaks.** 876 of 2,074 validation images (42.2%) have a near-copy in training (cosine ≥ 0.975 on frozen ImageNet features): either the same file under another Id, or the same photo rotated and padded. The model is right on 90.2% of those but on only 56.8% of the rest.
* **Most errors are look-alikes.** 241 errors pick the wrong denomination of the right currency (e.g. Mexico 50 → 10 Centavos). 101 pick the right coin from another Euro country, because the Euro common side is identical everywhere. Euro coins score 57.8%, against 74.5% for all other coins.
* **Confidence is useful.** Answering only when the model is at least 70% confident gives 95.1% accuracy on 49.1% of images.
* **Dataset note.** Ids 10211, 11270 and 11353 in `train.csv` point to macOS `.DS_Store` files, not images. The loader substitutes a blank image for them.

## Output files (`results/`)

| File | Contents |
|---|---|
| `metrics_finetuned.json` | Top-1/3/5, balanced accuracy, macro and weighted P/R/F1, country accuracy, Euro vs. non-Euro accuracy |
| `val_predictions.csv` | Every validation image: true class, top-3 predictions, confidence, correct or not |
| `baselines.csv` | The table above |
| `near_duplicates.csv`, `near_duplicates_summary.json` | Nearest training image and cosine similarity for every validation image, and accuracy on near-copies vs. the rest |
| `error_types.csv`, `top_confusions.csv` | Error taxonomy and the 15 most frequent confusions |
| `per_class_accuracy.csv`, `per_country_accuracy.csv` | Accuracy per class (with training-image count) and per country |
| `confidence_coverage.csv` | Accuracy and coverage when answering only above a confidence threshold |
| `gradcam/` | Grad-CAM overlays for the 3 most confident correct and 3 most confident wrong predictions |
| `training_log.csv` | Per-epoch loss and accuracy, copied from the training screenshots; epochs 12–25 were not logged |

---

# 🛠️ Tech Stack

## Machine Learning

* PyTorch
* Torchvision
* Scikit-Learn

## Backend

* FastAPI
* SQLAlchemy
* SQLite

## Frontend

* HTML
* CSS
* JavaScript

---

# 📂 Project Structure

```text
CoinVision/
│
├── app/
│   ├── database/
│   ├── models/
│   ├── routers/
│   ├── schemas/
│   └── services/
│
├── ml/
│   ├── dataset.py
│   ├── train.py
│   ├── inference.py
│   ├── evaluate.py
│   ├── baselines.py
│   ├── near_duplicates.py
│   └── gradcam.py
│
├── results/
│
├── frontend/
│
├── trained_models/
│
├── screenshots/
│
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/ritviktabishala/CoinVision.git
cd CoinVision
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

to access the interactive API documentation.

---

# 🎯 Project Highlights

* Built an end-to-end machine learning application from training to deployment-ready API design.
* Implemented Transfer Learning and staged fine-tuning for large-scale coin classification.
* Integrated Explainable AI using Grad-CAM.
* Designed a modular FastAPI backend following service-based architecture.
* Added prediction history tracking using SQLAlchemy and SQLite.

---

# 🚀 Future Improvements

* Cloud deployment
* User authentication
* Analytics dashboard
* Additional currency support
* Model versioning and experiment tracking
* Mobile-friendly UI

---

# 👨‍💻 Author

**Ritvik Rohan Reddy**

B.Tech, IIT Hyderabad

Interested in Backend Engineering, Machine Learning, and Systems Design.
