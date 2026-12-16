import { CheckSquare, FileText, Square, Trash2 } from "lucide-react";

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function DocumentList({
  documents,
  selectedDocIds,
  onToggleDoc,
  onSelectAllDocs,
  onDeleteDoc,
  deletingDocId,
}) {
  if (documents.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5 text-center">
        <FileText className="mx-auto h-5 w-5 text-slate-400" />
        <p className="mt-1.5 text-xs font-medium text-slate-600">
          No documents indexed yet
        </p>
        <p className="mt-0.5 text-[11px] text-slate-400">
          Upload one or more PDFs above to start querying.
        </p>
      </div>
    );
  }

  const isFiltered = selectedDocIds.length > 0;

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between px-0.5">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
          Indexed PDFs ({documents.length})
        </span>
        {isFiltered && (
          <button
            type="button"
            onClick={onSelectAllDocs}
            className="text-[11px] font-medium text-indigo-600 hover:text-indigo-700"
          >
            Query all
          </button>
        )}
      </div>

      <ul className="space-y-1.5 max-h-56 overflow-y-auto pr-0.5">
        {documents.map((doc) => {
          const isSelected = selectedDocIds.includes(doc.document_id);
          const isDeleting = deletingDocId === doc.document_id;
          return (
            <li
              key={doc.document_id}
              className={`group flex items-start gap-2 rounded-lg border p-2 transition-colors ${
                isSelected
                  ? "border-indigo-300 bg-indigo-50/60"
                  : "border-slate-200/80 bg-white hover:border-slate-300"
              }`}
            >
              <button
                type="button"
                onClick={() => onToggleDoc(doc.document_id)}
                className="mt-0.5 text-slate-400 hover:text-indigo-600 shrink-0"
                title={
                  isSelected
                    ? "Remove from document filter"
                    : "Filter answers to this document"
                }
              >
                {isSelected ? (
                  <CheckSquare className="h-4 w-4 text-indigo-600" />
                ) : (
                  <Square className="h-4 w-4" />
                )}
              </button>

              <div className="min-w-0 flex-1">
                <p
                  className="truncate text-xs font-medium text-slate-800"
                  title={doc.document_name}
                >
                  {doc.document_name}
                </p>
                <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[10px] text-slate-500">
                  <span>{doc.page_count} pg</span>
                  <span>•</span>
                  <span>{doc.chunk_count} chunks</span>
                  <span>•</span>
                  <span>{formatBytes(doc.file_size_bytes)}</span>
                </div>
              </div>

              <button
                type="button"
                disabled={isDeleting}
                onClick={() => onDeleteDoc(doc.document_id)}
                className="rounded p-1 text-slate-400 opacity-70 hover:bg-rose-50 hover:text-rose-600 hover:opacity-100 disabled:opacity-40"
                title="Delete document"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
