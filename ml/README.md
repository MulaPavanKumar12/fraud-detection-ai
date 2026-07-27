# Model training

This trains the deep learning fraud-detection model used by the backend API.

## 1. Get the dataset

This project uses the real Kaggle **Credit Card Fraud Detection** dataset
(anonymized European card transactions, ~285,000 transactions, ~0.17% fraud):

https://www.kaggle.com/mlg-ulb/creditcardfraud

Steps:
1. Create a free Kaggle account if you don't have one.
2. Open the link above and click **Download** (you may need to accept the
   dataset's terms first).
3. Unzip it — you'll get a file called `creditcard.csv`.
4. Place it here: `ml/data/creditcard.csv`.

(Alternatively, if you have the Kaggle CLI set up: `kaggle datasets download -d mlg-ulb/creditcardfraud -p ml/data --unzip`)

The dataset is **not included in this repo** — it's ~150MB and Kaggle's terms
require downloading it directly from them.

## 2. Install training dependencies

```bash
cd ml
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Train the model

```bash
python train.py
```

This will:
- Load and clean `data/creditcard.csv`
- Scale the `Time` and `Amount` features
- Train a neural network (Dense layers with dropout + batch norm) with class
  weighting to handle the severe fraud/legitimate imbalance
- Evaluate on a held-out test set (precision, recall, F1, ROC-AUC — accuracy
  alone is misleading on such an imbalanced dataset)
- Save everything the backend needs into `ml/saved_model/`:
  - `fraud_model.h5` — the trained neural network
  - `scaler.joblib` — the fitted StandardScaler for Time/Amount
  - `feature_order.json` — exact column order the model expects
  - `metrics.json` — test-set performance, shown on the dashboard

## 4. Point the backend at the trained model

The backend automatically loads from `ml/saved_model/` — no extra config
needed as long as you run training before starting the API (see the root
README).

## Retraining

Just re-run `python train.py` any time — it overwrites the saved model,
scaler, and metrics with a fresh run.
