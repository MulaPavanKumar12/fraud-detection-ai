import React, { useState } from "react";
import api from "../api/client";
import PredictionResults from "../components/PredictionResults";

const TABS = [
  { id: "csv", label: "📄 Upload CSV" },
  { id: "sample", label: "🎲 Try sample transactions" },
  { id: "manual", label: "🧾 Paste transaction JSON" },
];

export default function Predict() {
  const [tab, setTab] = useState("csv");
  const [csvFile, setCsvFile] = useState(null);
  const [samples, setSamples] = useState(null);
  const [manualJson, setManualJson] = useState("");
  const [batchResult, setBatchResult] = useState(null);
  const [singleResult, setSingleResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notTrained, setNotTrained] = useState(false);

  const handleError = (err) => {
    if (err.response?.status === 503) {
      setNotTrained(true);
    } else {
      setError(err.response?.data?.detail || "Something went wrong.");
    }
  };

  const uploadCsv = async () => {
    if (!csvFile) return;
    setLoading(true);
    setError("");
    setNotTrained(false);
    setBatchResult(null);
    try {
      const formData = new FormData();
      formData.append("file", csvFile);
      const res = await api.post("/predict/csv", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setBatchResult(res.data);
    } catch (err) {
      handleError(err);
    } finally {
      setLoading(false);
    }
  };

  const loadSamples = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.get("/predict/sample-transactions");
      setSamples(res.data.samples);
    } catch (err) {
      setError("Could not load sample transactions.");
    } finally {
      setLoading(false);
    }
  };

  const trySample = async (sample) => {
    setLoading(true);
    setError("");
    setNotTrained(false);
    setSingleResult(null);
    const { label, ...transaction } = sample;
    try {
      const res = await api.post("/predict/transaction", transaction);
      setSingleResult({ ...res.data, label });
    } catch (err) {
      handleError(err);
    } finally {
      setLoading(false);
    }
  };

  const submitManualJson = async () => {
    setLoading(true);
    setError("");
    setNotTrained(false);
    setSingleResult(null);
    try {
      const parsed = JSON.parse(manualJson);
      const res = await api.post("/predict/transaction", parsed);
      setSingleResult(res.data);
    } catch (err) {
      if (err instanceof SyntaxError) {
        setError("That's not valid JSON. Check your formatting and try again.");
      } else {
        handleError(err);
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto px-6 py-12">
      <h1 className="font-display text-3xl text-slate-100 mb-1">Check transactions for fraud</h1>
      <p className="text-slate-400 mb-8 text-sm">
        Upload a CSV of transactions, try a synthetic sample, or paste a raw transaction as JSON.
      </p>

      <div className="flex flex-wrap gap-2 mb-6">
        {TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => {
              setTab(t.id);
              setError("");
              setNotTrained(false);
              if (t.id === "sample" && !samples) loadSamples();
            }}
            className={tab === t.id ? "btn-primary text-sm" : "btn-secondary text-sm"}
          >
            {t.label}
          </button>
        ))}
      </div>

      {notTrained && (
        <div className="card p-6 mb-6 border-alert-500/30">
          <p className="text-slate-200 font-medium mb-2">Model not trained yet</p>
          <p className="text-slate-400 text-sm">
            Run <code className="text-signal-400">python train.py</code> inside the{" "}
            <code className="text-signal-400">ml/</code> folder first (see ml/README.md).
          </p>
        </div>
      )}
      {error && <p className="text-alert-400 text-sm mb-4">{error}</p>}

      {tab === "csv" && (
        <div className="card p-6">
          <label className="block border-2 border-dashed border-white/10 rounded-xl p-8 text-center cursor-pointer hover:border-signal-500 transition-colors">
            <input
              type="file"
              accept=".csv"
              className="hidden"
              onChange={(e) => {
                setCsvFile(e.target.files[0]);
                setBatchResult(null);
              }}
            />
            <p className="text-slate-400 text-sm">
              {csvFile ? csvFile.name : "Click to choose a CSV (same columns as training data: Time, V1-V28, Amount)"}
            </p>
          </label>
          <button onClick={uploadCsv} disabled={!csvFile || loading} className="btn-primary w-full mt-4">
            {loading ? "Analyzing transactions..." : "Check for fraud"}
          </button>
        </div>
      )}

      {tab === "sample" && (
        <div className="grid md:grid-cols-2 gap-3">
          {samples?.map((s, i) => (
            <button
              key={i}
              onClick={() => trySample(s)}
              disabled={loading}
              className="card p-4 text-left hover:border-signal-500/50 border border-transparent transition-colors"
            >
              <p className="text-slate-100 font-medium text-sm">{s.label}</p>
              <p className="text-slate-500 text-xs mt-1">Amount: ${s.Amount}</p>
            </button>
          ))}
        </div>
      )}

      {tab === "manual" && (
        <div className="card p-6">
          <label className="label-text">Transaction JSON (Time, V1..V28, Amount)</label>
          <textarea
            className="input-field font-mono h-48 resize-none"
            placeholder='{"Time": 40000, "V1": -1.2, "V2": 0.5, ..., "Amount": 149.62}'
            value={manualJson}
            onChange={(e) => setManualJson(e.target.value)}
          />
          <button onClick={submitManualJson} disabled={loading || !manualJson} className="btn-primary w-full mt-4">
            {loading ? "Checking..." : "Check transaction"}
          </button>
        </div>
      )}

      {singleResult && (
        <div className="card p-6 mt-6 text-center">
          {singleResult.label && <p className="text-slate-400 text-sm mb-2">{singleResult.label}</p>}
          <p
            className={`font-display text-3xl mb-2 ${
              singleResult.prediction === "Fraud" ? "text-alert-400" : "text-safe-400"
            }`}
          >
            {singleResult.prediction}
          </p>
          <p className="text-slate-400 text-sm">
            Fraud probability: {(singleResult.fraud_probability * 100).toFixed(2)}%
          </p>
        </div>
      )}

      {batchResult && (
        <PredictionResults
          predictions={batchResult.predictions}
          totalTransactions={batchResult.total_transactions}
          flaggedFraud={batchResult.flagged_fraud}
        />
      )}
    </div>
  );
}
