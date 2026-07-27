# 🛡️ Credit Card Fraud Detection using Deep Learning

An AI system that learns the difference between normal and fraudulent
transactions from historical data, using a neural network trained on the
real Kaggle Credit Card Fraud dataset. Once trained, it predicts whether a
new transaction is likely fraudulent.

```
Historical Transaction Data
        │
        ▼
Data Preprocessing (cleaning, encoding, scaling)
        │
        ▼
Feature Engineering (amount, time, V1-V28)
        │
        ▼
Train Deep Learning Model (Neural Network)
        │
        ▼
Model Learns Fraud Patterns
        │
        ▼
New Transaction → Fraud Probability → Legitimate / Fraud
```

## Tech stack

- **ML:** TensorFlow/Keras neural network (Dense layers, dropout, batch norm,
  class-weighted for imbalance), scikit-learn for preprocessing/evaluation
- **Backend:** FastAPI serving predictions from the trained model
- **Frontend:** React (Vite) + Tailwind CSS
- **Deployment:** Docker + docker-compose

## Project structure

```
fraud-detection-ai/
├── ml/
│   ├── train.py                # Full training pipeline
│   ├── requirements.txt
│   ├── README.md               # Dataset download + training instructions
│   ├── data/                   # Place creditcard.csv here (not included)
│   └── saved_model/            # Trained model, scaler, metrics (generated)
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── schemas.py
│   │   ├── services/model_service.py   # Loads model, serves predictions
│   │   ├── routers/
│   │   │   ├── predict_router.py       # CSV / batch / single / samples
│   │   │   └── metrics_router.py       # Training performance for dashboard
│   │   └── data/sample_transactions.json  # Synthetic demo transactions
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── pages/Dashboard.jsx  # Model performance (precision/recall/AUC)
│   │   ├── pages/Predict.jsx    # Upload CSV, try samples, paste JSON
│   │   └── components/
│   ├── package.json
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```

## 1. Get the dataset and train the model

This is a **required first step** — the API has nothing to serve until a
model is trained. Full instructions are in [`ml/README.md`](ml/README.md),
short version:

```bash
# Download creditcard.csv from https://www.kaggle.com/mlg-ulb/creditcardfraud
# and place it at ml/data/creditcard.csv, then:

cd ml
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py
```

This produces `ml/saved_model/fraud_model.h5`, `scaler.joblib`,
`feature_order.json`, and `metrics.json` — everything the backend needs.

## 2. Run the backend

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API at `http://localhost:8000`, docs at `http://localhost:8000/docs`.

## 3. Run the frontend

```bash
cd frontend
npm install
npm run dev
```

App at `http://localhost:5173`.

- **Dashboard** — shows precision, recall, F1, ROC-AUC, and a confusion
  matrix from the held-out test set.
- **Check Transactions** — three ways to test the model:
  - **Upload CSV**: same columns as the training data (`Time`, `V1`..`V28`,
    `Amount`, optional `Class` for ground-truth comparison).
  - **Try sample transactions**: bundled *synthetic* demo transactions (not
    real Kaggle data) so you can try the UI with zero setup.
  - **Paste transaction JSON**: for testing a single custom transaction.

## Running with Docker

```bash
# train the model on your host machine first (Docker doesn't do this for you)
docker-compose up --build
```

- Frontend: http://localhost:4173
- Backend: http://localhost:8000

The backend container mounts `ml/saved_model` as a read-only volume, so
retraining on your host and restarting the container picks up the new model
automatically.

## Why precision/recall matter more than accuracy here

Fraud is rare — usually under 1% of transactions in this dataset. A model
that always predicts "legitimate" would score over 99% accuracy while
catching zero fraud. That's why training (`train.py`) reports precision,
recall, F1, and ROC-AUC instead, and why class weighting is used during
training to stop the model from just ignoring the minority (fraud) class.

## Extending this project

- **Threshold tuning**: the API accepts a `threshold` parameter (default
  0.5) on prediction endpoints — lower it to catch more fraud at the cost
  of more false positives, or raise it for the opposite tradeoff.
- **Model experimentation**: swap the architecture in `ml/train.py` (try
  more layers, different dropout rates, or a different optimizer) and
  re-run `train.py` — the backend picks up whatever's saved automatically.
- **User accounts & history**: add a database to log every checked
  transaction and flag trends over time (same pattern as the SleepSense AI
  project, if you've built that one too).
- **Real-time streaming**: connect the `/api/predict/transaction` endpoint
  to a live transaction feed (e.g. via a message queue) instead of manual
  upload, for production-style real-time fraud screening.

## License

MIT — see [LICENSE](LICENSE).
