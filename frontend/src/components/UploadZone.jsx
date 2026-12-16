import { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  CopyCheck,
  FileUp,
  Loader2,
  X,
} from "lucide-react";

const MAX_MB = 25;

export default function UploadZone({ onUploadFiles, isUploading }) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState([]);

  const handleFiles = async (fileList) => {
    const incoming = Array.from(fileList || []);
    if (incoming.length === 0) return;

    const valid = [];
    const localErrors = [];

    for (const file of incoming) {
      if (!file.name.toLowerCase().endsWith(".pdf")) {
        localErrors.push({
          document_name: file.name,
          status: "error",
          message: "Only .pdf files are supported.",
        });
      } else if (file.size === 0) {
        localErrors.push({
          document_name: file.name,
          status: "error",
          message: "File is empty (0 bytes).",
        });
      } else if (file.size > MAX_MB * 1024 * 1024) {
        localErrors.push({
          document_name: file.name,
          status: "error",
          message: `Exceeds ${MAX_MB} MB limit.`,
        });
      } else {
        valid.push(file);
      }
    }

    if (localErrors.length > 0) {
      setUploadFeedback(localErrors);
    }

    if (valid.length === 0) return;

    setUploadFeedback([
      ...localErrors,
      ...valid.map((f) => ({
        document_name: f.name,
        status: "processing",
        message: "Extracting, chunking & indexing...",
      })),
    ]);

    try {
      const response = await onUploadFiles(valid);
      setUploadFeedback([...localErrors, ...(response?.results || [])]);
    } catch (err) {
      setUploadFeedback([
        ...localErrors,
        {
          document_name: valid.map((f) => f.name).join(", "),
          status: "error",
          message: err.message || "Upload failed.",
        },
      ]);
    }
  };

  const onDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (!isUploading) {
      handleFiles(e.dataTransfer.files);
    }
  };

  return (
    <div className="space-y-2.5">
      <div
        role="button"
        tabIndex={0}
        onClick={() => !isUploading && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !isUploading) {
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={onDrop}
        className={`group relative rounded-xl border-2 border-dashed p-4 text-center transition-all cursor-pointer ${
          isDragging
            ? "border-indigo-500 bg-indigo-50/70"
            : "border-slate-200 bg-slate-50/80 hover:border-indigo-400 hover:bg-indigo-50/30"
        } ${isUploading ? "opacity-75 cursor-wait" : ""}`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,application/pdf"
          multiple
          className="hidden"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <div className="flex flex-col items-center gap-1.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-100 text-indigo-600 group-hover:scale-105 transition-transform">
            {isUploading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <FileUp className="h-4 w-4" />
            )}
          </div>
          <p className="text-xs font-semibold text-slate-700">
            {isUploading ? "Processing PDFs..." : "Drop PDFs here or click to upload"}
          </p>
          <p className="text-[11px] text-slate-500">
            Multi-PDF • Up to {MAX_MB} MB each
          </p>
        </div>
      </div>

      {uploadFeedback.length > 0 && (
        <div className="space-y-1.5 rounded-lg border border-slate-200 bg-white p-2.5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Upload Status
            </span>
            {!isUploading && (
              <button
                type="button"
                onClick={() => setUploadFeedback([])}
                className="text-slate-400 hover:text-slate-600"
                title="Dismiss"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
          <ul className="space-y-1.5 max-h-32 overflow-y-auto">
            {uploadFeedback.map((item, idx) => (
              <li
                key={`${item.document_name}-${idx}`}
                className="flex items-start gap-2 text-xs"
              >
                {item.status === "processing" && (
                  <Loader2 className="mt-0.5 h-3.5 w-3.5 shrink-0 animate-spin text-indigo-600" />
                )}
                {item.status === "ingested" && (
                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-600" />
                )}
                {item.status === "duplicate" && (
                  <CopyCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
                )}
                {item.status === "error" && (
                  <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-600" />
                )}
                <div className="min-w-0 flex-1">
                  <p className="truncate font-medium text-slate-700">
                    {item.document_name}
                  </p>
                  <p className="text-[11px] text-slate-500 leading-snug">
                    {item.message}
                  </p>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
