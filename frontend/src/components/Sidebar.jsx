import {
  BarChart3,
  MessageSquare,
  Plus,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import UploadZone from "./UploadZone";
import DocumentList from "./DocumentList";

export default function Sidebar({
  isOpenMobile,
  onCloseMobile,
  health,
  documents,
  selectedDocIds,
  onToggleDoc,
  onSelectAllDocs,
  onUploadFiles,
  isUploading,
  onDeleteDoc,
  deletingDocId,
  conversations,
  activeConversationId,
  onSelectConversation,
  onNewConversation,
  onDeleteConversation,
  onOpenEvaluation,
}) {
  const content = (
    <div className="flex h-full flex-col bg-white border-r border-slate-200">
      {/* Brand Header */}
      <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-600 to-violet-600 text-white shadow-sm">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-slate-900">
              DocuMind AI
            </h1>
            <p className="text-[11px] text-slate-500">Multi-Document RAG</p>
          </div>
        </div>

        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600 lg:hidden"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Scrollable Sidebar Body */}
      <div className="flex-1 overflow-y-auto px-3.5 py-4 space-y-5">
        {/* PDF Upload */}
        <UploadZone onUploadFiles={onUploadFiles} isUploading={isUploading} />

        {/* Uploaded Documents */}
        <DocumentList
          documents={documents}
          selectedDocIds={selectedDocIds}
          onToggleDoc={onToggleDoc}
          onSelectAllDocs={onSelectAllDocs}
          onDeleteDoc={onDeleteDoc}
          deletingDocId={deletingDocId}
        />

        {/* Conversations */}
        <div className="space-y-2 pt-1 border-t border-slate-100">
          <div className="flex items-center justify-between px-0.5 pt-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Conversations
            </span>
            <button
              type="button"
              onClick={onNewConversation}
              className="inline-flex items-center gap-1 rounded-md bg-indigo-50 px-2 py-1 text-[11px] font-semibold text-indigo-600 hover:bg-indigo-100 transition-colors"
            >
              <Plus className="h-3 w-3" />
              New Chat
            </button>
          </div>

          {conversations.length === 0 ? (
            <p className="px-1 text-xs text-slate-400">
              Your conversations will appear here.
            </p>
          ) : (
            <ul className="space-y-1">
              {conversations.map((conv) => {
                const isActive = conv.conversation_id === activeConversationId;
                return (
                  <li
                    key={conv.conversation_id}
                    className={`group flex items-center gap-2 rounded-lg px-2.5 py-2 text-xs transition-colors cursor-pointer ${
                      isActive
                        ? "bg-slate-900 text-white"
                        : "text-slate-700 hover:bg-slate-100"
                    }`}
                    onClick={() => {
                      onSelectConversation(conv.conversation_id);
                      onCloseMobile();
                    }}
                  >
                    <MessageSquare
                      className={`h-3.5 w-3.5 shrink-0 ${
                        isActive ? "text-indigo-300" : "text-slate-400"
                      }`}
                    />
                    <span className="min-w-0 flex-1 truncate font-medium">
                      {conv.title}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteConversation(conv.conversation_id);
                      }}
                      className={`rounded p-0.5 opacity-0 group-hover:opacity-100 transition-opacity ${
                        isActive
                          ? "text-slate-300 hover:text-white"
                          : "text-slate-400 hover:text-rose-600"
                      }`}
                      title="Delete conversation"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>

      {/* Footer Status & Evaluation Trigger */}
      <div className="border-t border-slate-200 bg-slate-50/70 p-3 space-y-2.5">
        <button
          type="button"
          onClick={onOpenEvaluation}
          className="flex w-full items-center justify-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:border-indigo-300 hover:text-indigo-600 transition-colors"
        >
          <BarChart3 className="h-3.5 w-3.5" />
          RAG Retrieval Evaluation
        </button>

        <div className="flex items-center justify-between text-[11px] text-slate-500 px-0.5">
          <div className="flex items-center gap-1.5">
            <span
              className={`h-2 w-2 rounded-full ${
                health?.status === "ok"
                  ? health.groq_configured
                    ? "bg-emerald-500"
                    : "bg-amber-500"
                  : "bg-rose-500"
              }`}
            />
            <span>
              {health?.status === "ok"
                ? health.groq_configured
                  ? "Groq Ready"
                  : "API Key Missing"
                : "Backend Offline"}
            </span>
          </div>
          <span className="truncate max-w-[120px]" title={health?.groq_model}>
            {health?.groq_model || "llama-3.3-70b"}
          </span>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block lg:w-80 lg:shrink-0 h-full">
        {content}
      </aside>

      {/* Mobile Drawer */}
      {isOpenMobile && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40 backdrop-blur-xs"
            onClick={onCloseMobile}
          />
          <div className="relative z-50 w-80 max-w-[85vw] h-full shadow-2xl">
            {content}
          </div>
        </div>
      )}
    </>
  );
}
