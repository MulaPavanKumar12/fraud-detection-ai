import React from "react";

export default function PredictionResults({ predictions, totalTransactions, flaggedFraud }) {
  return (
    <div className="card p-6 mt-6">
      <div className="flex items-center justify-between mb-4">
        <h3 className="font-display text-lg text-slate-100">Results</h3>
        <div className="flex gap-3 text-xs">
          <span className="text-slate-400">{totalTransactions} transactions checked</span>
          <span className={flaggedFraud > 0 ? "tag-fraud" : "tag-legit"}>{flaggedFraud} flagged as fraud</span>
        </div>
      </div>
      <div className="max-h-[420px] overflow-y-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-xs uppercase tracking-wide text-slate-500 sticky top-0 bg-slate-900">
            <tr>
              <th className="py-2 pr-4">#</th>
              <th className="py-2 pr-4">Fraud probability</th>
              <th className="py-2 pr-4">Prediction</th>
              {predictions[0]?.actual && <th className="py-2 pr-4">Actual (ground truth)</th>}
            </tr>
          </thead>
          <tbody className="divide-y divide-white/5">
            {predictions.map((p) => (
              <tr key={p.row_index}>
                <td className="py-2 pr-4 text-slate-500 font-mono">{p.row_index}</td>
                <td className="py-2 pr-4 font-mono">{(p.fraud_probability * 100).toFixed(2)}%</td>
                <td className="py-2 pr-4">
                  <span className={p.prediction === "Fraud" ? "tag-fraud" : "tag-legit"}>{p.prediction}</span>
                </td>
                {p.actual && (
                  <td className="py-2 pr-4">
                    <span className={p.actual === "Fraud" ? "tag-fraud" : "tag-legit"}>{p.actual}</span>
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
