import { useState } from "react";
import { BookOpen, ChevronDown, ChevronUp, FileText } from "lucide-react";

export default function CitationList({ citations }) {
  const [expandedIds, setExpandedIds] = useState({});
  const [selectedDocFilter, setSelectedDocFilter] = useState(null);

  if (!citations || citations.length === 0) {
    return null;
  }

  // Group unique supporting documents so user sees which PDFs backed this answer
  const supportingDocs = Array.from(
    citations.reduce((map, cit) => {
      if (!map.has(cit.document_name)) {
        map.set(cit.document_name, {
          name: cit.document_name,
          pages: new Set([cit.page_number]),
        });
      } else {
        map.get(cit.document_name).pages.add(cit.page_number);
      }
      return map;
    }, new Map()).values()
  );

  const visibleCitations = selectedDocFilter
    ? citations.filter((c) => c.document_name === selectedDocFilter)
    : citations;

  const toggleExpand = (chunkId) => {
    setExpandedIds((prev) => ({ ...prev, [chunkId]: !prev[chunkId] }));
  };

  return (
    <div className="mt-3.5 border-t border-slate-200/80 pt-3 space-y-2.5">
      {/* Supporting Documents Summary */}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-slate-500 mr-1">
          <BookOpen className="h-3.5 w-3.5 text-indigo-500" />
          Sources:
        </span>
        {supportingDocs.map((doc) => {
          const pages = Array.from(doc.pages).sort((a, b) => a - b);
          const isActive = selectedDocFilter === doc.name;
          return (
            <button
              key={doc.name}
              type="button"
              onClick={() =>
                setSelectedDocFilter(isActive ? null : doc.name)
              }
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                isActive
                  ? "border-indigo-500 bg-indigo-600 text-white"
                  : "border-slate-200 bg-slate-50 text-slate-700 hover:border-indigo-300 hover:bg-indigo-50"
              }`}
              title="Click to filter citations by this document"
            >
              <FileText className="h-3 w-3 shrink-0" />
              <span className="max-w-[180px] truncate">{doc.name}</span>
              <span className={isActive ? "text-indigo-100" : "text-slate-400"}>
                p.{pages.join(", ")}
              </span>
            </button>
          );
        })}
      </div>

      {/* Individual Citation Cards */}
      <div className="grid gap-2 sm:grid-cols-2">
        {visibleCitations.map((cit) => {
          const isExpanded = !!expandedIds[cit.chunk_id];
          const rerankPct = Math.round((cit.rerank_score || 0) * 100);
          return (
            <div
              key={cit.chunk_id}
              className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-xs transition-colors hover:border-indigo-200"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0 flex items-center gap-1.5">
                  <span className="inline-flex h-5 shrink-0 items-center rounded bg-indigo-100 px-1.5 text-[10px] font-bold text-indigo-700">
                    Source {cit.source_number}
                  </span>
                  <span
                    className="truncate font-semibold text-slate-800"
                    title={cit.document_name}
                  >
                    {cit.document_name}
                  </span>
                </div>
                <span className="shrink-0 rounded bg-white px-1.5 py-0.5 text-[10px] font-semibold text-slate-600 border border-slate-200">
                  Page {cit.page_number}
                </span>
              </div>

              <p
                className={`mt-1.5 text-[11px] leading-relaxed text-slate-600 ${
                  isExpanded ? "" : "line-clamp-2"
                }`}
              >
                {cit.snippet}
              </p>

              <div className="mt-2 flex items-center justify-between text-[10px] text-slate-400">
                <span>
                  Rerank: <strong className="text-slate-600">{rerankPct}%</strong>
                  {" · "}
                  Semantic:{" "}
                  <strong className="text-slate-600">
                    {Math.round((cit.retrieval_score || 0) * 100)}%
                  </strong>
                </span>
                <button
                  type="button"
                  onClick={() => toggleExpand(cit.chunk_id)}
                  className="inline-flex items-center gap-0.5 font-medium text-indigo-600 hover:text-indigo-700"
                >
                  {isExpanded ? (
                    <>
                      Less <ChevronUp className="h-3 w-3" />
                    </>
                  ) : (
                    <>
                      Snippet <ChevronDown className="h-3 w-3" />
                    </>
                  )}
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
