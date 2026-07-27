import React, { useEffect, useState } from "react";
import api from "../api/client";

function ConfusionMatrix({ matrix, labels }) {
  // matrix = [[TN, FP], [FN, TP]]
  const [[tn, fp], [fn, tp]] = matrix;
  const cells = [
    { label: "Predicted Legitimate\n(Actual Legitimate)", value: tn, tone: "safe" },
    { label: "Predicted Fraud\n(Actual Legitimate)", value: fp, tone: "alert" },
    { label: "Predicted Legitimate\n(Actual Fraud)", value: fn, tone: "alert" },
    { label: "Predicted Fraud\n(Actual Fraud)", value: tp, tone: "safe" },
  ];
  return (
    <div className="grid grid-cols-2 gap-3">
      {cells.map((c, i) => (
        <div
          key={i}
          className={`rounded-xl p-4 border ${
            c.tone === "safe" ? "border-safe-500/30 bg-safe-500/5" : "border-alert-500/30 bg-alert-500/5"
          }`}
        >
          <p className="font-display text-2xl text-slate-100">{c.value.toLocaleString()}</p>
          <p className="text-xs text-slate-400 whitespace-pre-line mt-1">{c.label}</p>
        </div>
      ))}
    </div>
  );
}

export default function Dashboard() {
  const [metrics, setMetrics] = useState(null);
  const [notTrained, setNotTrained] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .get("/metrics")
      .then((res) => setMetrics(res.data))
      .catch((err) => {
        if (err.response?.status === 404) setNotTrained(true);
      })
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-center py-20 text-slate-400">Loading...</div>;

  if (notTrained) {
    return (
      <div className="max-w-2xl mx-auto px-6 py-20 text-center card p-10">
        <h2 className="font-display text-2xl text-slate-100 mb-3">Model not trained yet</h2>
        <p className="text-slate-400 mb-6 text-sm">
          Download the Kaggle Credit Card Fraud dataset, place it at{" "}
          <code className="text-signal-400">ml/data/creditcard.csv</code>, then run:
        </p>
        <pre className="bg-slate-800 text-signal-400 rounded-lg p-4 text-sm text-left overflow-x-auto mb-4">
          cd ml{"\n"}pip install -r requirements.txt{"\n"}python train.py
        </pre>
        <p className="text-slate-500 text-xs">See ml/README.md for full setup instructions.</p>
      </div>
    );
  }

  const StatCard = ({ label, value }) => (
    <div className="card p-5">
      <p className="text-slate-400 text-xs uppercase tracking-wide">{label}</p>
      <p className="font-display text-3xl text-slate-100 mt-1">{value}</p>
    </div>
  );

  return (
    <div className="max-w-5xl mx-auto px-6 py-12">
      <h1 className="font-display text-3xl text-slate-100 mb-1">Model performance</h1>
      <p className="text-slate-400 mb-8 text-sm">
        Evaluated on a held-out test set of {metrics.test_set_size?.toLocaleString()} transactions
        ({metrics.fraud_count_test} actual fraud cases).
      </p>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-10">
        <StatCard label="Precision" value={metrics.precision} />
        <StatCard label="Recall" value={metrics.recall} />
        <StatCard label="F1 Score" value={metrics.f1_score} />
        <StatCard label="ROC-AUC" value={metrics.roc_auc} />
      </div>

      <div className="card p-6 mb-8">
        <h3 className="font-display text-lg text-signal-400 mb-4">Confusion matrix</h3>
        <ConfusionMatrix matrix={metrics.confusion_matrix} labels={metrics.confusion_matrix_labels} />
      </div>

      <div className="card p-6 text-sm text-slate-400 leading-relaxed">
        <p>
          <span className="text-slate-200 font-medium">Why not just look at accuracy?</span> Fraud is
          rare (usually under 1% of transactions), so a model that always predicts "legitimate" would
          still score over 99% accuracy while catching zero fraud. Precision, recall, and ROC-AUC give
          a much more honest picture of how well the model actually distinguishes fraud from normal
          activity.
        </p>
      </div>
    </div>
  );
}
