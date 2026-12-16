import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  FileSearch,
  Layers,
  Loader2,
  Menu,
  Send,
  ShieldCheck,
  Sparkles,
  Square,
} from "lucide-react";
import MessageBubble from "./MessageBubble";

const STAGE_LABELS = {
  rewriting: "Rewriting query with conversation context...",
  retrieving: "Retrieving semantic candidates from ChromaDB...",
  reranking: "Reranking chunks with Cross-Encoder...",
  generating: "Generating grounded answer with Groq...",
};

const SAMPLE_PROMPTS = [
  "Summarize the key findings across the uploaded documents.",
  "What specific metrics, dates, or figures are mentioned?",
  "Compare the main recommendations or conclusions in these PDFs.",
];

export default function ChatArea({
  onOpenMobileSidebar,
  health,
  documents,
  selectedDocIds,
  messages,
  isStreaming,
  streamStage,
  errorBanner,
  onDismissError,
  onSendMessage,
  onStopStreaming,
}) {
  const [input, setInput] = useState("");
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming, streamStage]);

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || isStreaming) return;
    setInput("");
    onSendMessage(trimmed);
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  const hasDocuments = documents.length > 0;
  const scopedCount = selectedDocIds.length;

  return (
    <main className="flex flex-1 flex-col min-w-0 h-full bg-slate-50">
      {/* Top Bar */}
      <header className="flex items-center justify-between border-b border-slate-200 bg-white/90 backdrop-blur px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileSidebar}
            className="rounded-lg border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
            aria-label="Open sidebar"
          >
            <Menu className="h-4 w-4" />
          </button>

          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h2 className="truncate text-sm font-semibold text-slate-900">
                Document Intelligence Workspace
              </h2>
              <span className="hidden sm:inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700 border border-emerald-200/70">
                <ShieldCheck className="h-3 w-3" />
                Grounded Citations
              </span>
            </div>
            <p className="text-xs text-slate-500">
              {hasDocuments
                ? scopedCount > 0
                  ? `Searching ${scopedCount} selected PDF${scopedCount > 1 ? "s" : ""}`
                  : `Searching across all ${documents.length} uploaded PDF${documents.length > 1 ? "s" : ""}`
                : "Upload PDFs in the sidebar to begin"}
            </p>
          </div>
        </div>

        <div className="hidden md:flex items-center gap-2 text-[11px] text-slate-500">
          <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-1 font-medium text-slate-600">
            <Layers className="h-3 w-3 text-indigo-500" />
            MiniLM + MS-MARCO Reranker
          </span>
        </div>
      </header>

      {/* Warning if Groq API key missing */}
      {health && !health.groq_configured && (
        <div className="mx-4 mt-3 flex items-center gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900 sm:mx-6">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
          <span>
            <strong>GROQ_API_KEY is not configured.</strong> PDF upload, indexing, and retrieval evaluation work offline, while LLM answers require a valid Groq key in <code className="rounded bg-amber-100 px-1 py-0.5 font-mono">.env</code>.
          </span>
        </div>
      )}

      {/* Error Banner */}
      {errorBanner && (
        <div className="mx-4 mt-3 flex items-center justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800 sm:mx-6">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600" />
            <span>{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={onDismissError}
            className="font-semibold text-rose-700 hover:underline shrink-0"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
        <div className="mx-auto max-w-4xl space-y-5">
          {messages.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-12 text-center">
              <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-600 to-violet-600 text-white shadow-md">
                {hasDocuments ? (
                  <Sparkles className="h-7 w-7" />
                ) : (
                  <FileSearch className="h-7 w-7" />
                )}
              </div>

              <h3 className="mt-4 text-lg font-bold text-slate-900">
                {hasDocuments
                  ? "Ask anything about your documents"
                  : "Welcome to DocuMind AI"}
              </h3>
              <p className="mt-1.5 max-w-md text-sm text-slate-500">
                {hasDocuments
                  ? "Every answer uses semantic search + cross-encoder reranking and includes verified page-level citations."
                  : "Drag and drop one or more PDF files in the left panel. DocuMind AI extracts text, indexes chunks in ChromaDB, and answers with exact page citations."}
              </p>

              {hasDocuments && (
                <div className="mt-6 grid w-full max-w-2xl gap-2.5 sm:grid-cols-3">
                  {SAMPLE_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => onSendMessage(prompt)}
                      className="rounded-xl border border-slate-200 bg-white p-3 text-left text-xs font-medium text-slate-700 shadow-xs hover:border-indigo-300 hover:bg-indigo-50/40 transition-colors"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            messages.map((msg, idx) => {
              const isLastAssistant =
                isStreaming &&
                idx === messages.length - 1 &&
                msg.role === "assistant";
              return (
                <MessageBubble
                  key={msg.id}
                  message={msg}
                  isStreaming={isLastAssistant}
                />
              );
            })
          )}

          {isStreaming && streamStage && (
            <div className="flex items-center gap-2 pl-11 text-xs font-medium text-indigo-600">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              <span>{STAGE_LABELS[streamStage] || "Processing..."}</span>
            </div>
          )}

          <div ref={endRef} />
        </div>
      </div>

      {/* Prompt Composer */}
      <div className="border-t border-slate-200 bg-white px-4 py-3 sm:px-6">
        <form
          onSubmit={handleSubmit}
          className="mx-auto flex max-w-4xl items-end gap-2.5 rounded-2xl border border-slate-200 bg-slate-50 p-2 focus-within:border-indigo-400 focus-within:bg-white focus-within:ring-2 focus-within:ring-indigo-100 transition-all"
        >
          <textarea
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={!hasDocuments || isStreaming}
            placeholder={
              hasDocuments
                ? "Ask a question about your uploaded PDFs (Enter to send, Shift+Enter for newline)..."
                : "Upload at least one PDF document to start asking questions..."
            }
            className="max-h-36 min-h-[40px] flex-1 resize-none bg-transparent px-2.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none disabled:cursor-not-allowed"
          />

          {isStreaming ? (
            <button
              type="button"
              onClick={onStopStreaming}
              className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-rose-600 px-3.5 text-xs font-semibold text-white hover:bg-rose-700 transition-colors shrink-0"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!hasDocuments || !input.trim()}
              className="inline-flex h-10 items-center gap-1.5 rounded-xl bg-indigo-600 px-4 text-xs font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-300 transition-colors shrink-0"
            >
              <Send className="h-3.5 w-3.5" />
              Ask
            </button>
          )}
        </form>
      </div>
    </main>
  );
}
