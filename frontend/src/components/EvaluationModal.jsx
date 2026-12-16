import { useState } from "react";
import { BarChart3, Loader2, Play, X } from "lucide-react";
import { runEvaluation } from "../api/client";

export default function EvaluationModal({ isOpen, onClose, documents }) {
  const [topK, setTopK] = useState(5);
  const [useReranker, setUseReranker] = useState(true);
  const [customJson, setCustomJson] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [report, setReport] = useState(null);

  if (!isOpen) return null;

  const handleRun = async () => {
    setError("");
    setLoading(true);
    try {
      let parsedCases = null;
      if (customJson.trim()) {
        parsedCases = JSON.parse(customJson);
        if (!Array.isArray(parsedCases)) {
          throw new Error("Custom cases JSON must be an array of test objects.");
        }
      }
      const res = await runEvaluation({
        cases: parsedCases,
        top_k: Number(topK) || 5,
        use_reranker: useReranker,
      });
      setReport(res);
    } catch (err) {
      setError(err.message || "Evaluation failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-xs">
      <div className="flex max-h-[90vh] w-full max-w-3xl flex-col rounded-2xl border border-slate-200 bg-white shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-200 px-6 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-100 text-indigo-600">
              <BarChart3 className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-900">
                RAG Retrieval Quality Evaluation
              </h3>
              <p className="text-xs text-slate-500">
                Measure Precision@K, Recall@K, MRR, and Retrieval Relevance
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-6 space-y-4">
          <div className="grid gap-4 sm:grid-cols-3">
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">
                Top-K Window
              </label>
              <input
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(e.target.value)}
                className="w-full rounded-lg border border-slate-200 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="sm:col-span-2 flex items-end">
              <label className="flex items-center gap-2.5 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-700 cursor-pointer w-full">
                <input
                  type="checkbox"
                  checked={useReranker}
                  onChange={(e) => setUseReranker(e.target.checked)}
                  className="h-4 w-4 rounded text-indigo-600"
                />
                Enable Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)
              </label>
            </div>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-700 mb-1">
              Optional Evaluation Cases JSON (leave blank to auto-test indexed PDFs)
            </label>
            <textarea
              rows={4}
              value={customJson}
              onChange={(e) => setCustomJson(e.target.value)}
              placeholder={`[\n  {\n    "question": "What is the refund policy?",\n    "relevant_document_names": ["${documents[0]?.document_name || "policy.pdf"}"],\n    "expected_keywords": ["refund", "30 days"]\n  }\n]`}
              className="w-full rounded-xl border border-slate-200 bg-slate-50 p-3 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:bg-white focus:outline-none"
            />
          </div>

          {error && (
            <div className="rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2 text-xs text-rose-700">
              {error}
            </div>
          )}

          {report && (
            <div className="space-y-4 pt-2">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <p className="text-[11px] font-medium text-slate-500">
                    Precision@{report.top_k}
                  </p>
                  <p className="mt-1 text-xl font-bold text-slate-900">
                    {(report.mean_precision_at_k * 100).toFixed(1)}%
                  </p>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <p className="text-[11px] font-medium text-slate-500">
                    Recall@{report.top_k}
                  </p>
                  <p className="mt-1 text-xl font-bold text-slate-900">
                    {(report.mean_recall_at_k * 100).toFixed(1)}%
                  </p>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <p className="text-[11px] font-medium text-slate-500">MRR</p>
                  <p className="mt-1 text-xl font-bold text-indigo-600">
                    {report.mrr.toFixed(3)}
                  </p>
                </div>
                <div className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                  <p className="text-[11px] font-medium text-slate-500">
                    Retrieval Relevance
                  </p>
                  <p className="mt-1 text-xl font-bold text-emerald-600">
                    {(report.mean_retrieval_relevance * 100).toFixed(1)}%
                  </p>
                </div>
              </div>

              <div className="space-y-2">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Per-Query Breakdown ({report.total_cases})
                </h4>
                <div className="space-y-2">
                  {report.cases.map((c, idx) => (
                    <div
                      key={idx}
                      className="rounded-xl border border-slate-200 p-3 text-xs space-y-1.5"
                    >
                      <p className="font-semibold text-slate-800">{c.question}</p>
                      <div className="flex flex-wrap gap-3 text-[11px] text-slate-600">
                        <span>P@K: {(c.precision_at_k * 100).toFixed(0)}%</span>
                        <span>R@K: {(c.recall_at_k * 100).toFixed(0)}%</span>
                        <span>RR: {c.reciprocal_rank.toFixed(2)}</span>
                        <span>Relevance: {(c.retrieval_relevance * 100).toFixed(1)}%</span>
                      </div>
                      <p className="text-[11px] text-slate-500 truncate">
                        Retrieved: {c.retrieved_documents.join(", ") || "None"}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2.5 border-t border-slate-200 px-6 py-3.5">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-200 px-4 py-2 text-xs font-semibold text-slate-600 hover:bg-slate-50"
          >
            Close
          </button>
          <button
            type="button"
            disabled={loading || documents.length === 0}
            onClick={handleRun}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:bg-slate-300"
          >
            {loading ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            Run Evaluation
          </button>
        </div>
      </div>
    </div>
  );
}
