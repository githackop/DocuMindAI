import { Bot, Search, User } from "lucide-react";
import CitationList from "./CitationList";

function renderInlineSegments(text) {
  // Highlight [Source N], **bold**, and `code` cleanly without unsafe HTML injection
  const tokenRegex = /(\[Source\s+\d+(?:\s*,\s*Source\s+\d+)*\]|\*\*[^*]+\*\*|`[^`]+`)/g;
  const parts = text.split(tokenRegex);
  return parts.map((part, idx) => {
    if (!part) return null;
    if (part.startsWith("[Source")) {
      return (
        <span
          key={idx}
          className="mx-0.5 inline-flex items-center rounded bg-indigo-50 px-1.5 py-0.5 text-[11px] font-semibold text-indigo-700 border border-indigo-200/70"
        >
          {part.slice(1, -1)}
        </span>
      );
    }
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={idx} className="font-semibold text-slate-900">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return (
        <code
          key={idx}
          className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[12px] text-slate-800"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

function FormattedAnswer({ content, isStreaming }) {
  if (!content && isStreaming) {
    return (
      <div className="flex items-center gap-1.5 py-1 text-slate-400">
        <span className="h-2 w-2 animate-bounce rounded-full bg-indigo-500 [animation-delay:-0.3s]" />
        <span className="h-2 w-2 animate-bounce rounded-full bg-indigo-500 [animation-delay:-0.15s]" />
        <span className="h-2 w-2 animate-bounce rounded-full bg-indigo-500" />
      </div>
    );
  }

  const lines = (content || "").split("\n");
  return (
    <div className="space-y-1.5 text-sm leading-relaxed text-slate-800">
      {lines.map((line, i) => {
        const trimmed = line.trim();
        if (!trimmed) {
          return <div key={i} className="h-1.5" />;
        }
        if (/^[-*•]\s+/.test(trimmed)) {
          return (
            <div key={i} className="flex items-start gap-2 pl-1">
              <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-indigo-500" />
              <span>{renderInlineSegments(trimmed.replace(/^[-*•]\s+/, ""))}</span>
            </div>
          );
        }
        if (/^\d+\.\s+/.test(trimmed)) {
          const match = trimmed.match(/^(\d+\.)\s+(.*)$/);
          return (
            <div key={i} className="flex items-start gap-2 pl-1">
              <span className="font-semibold text-indigo-600 shrink-0">
                {match[1]}
              </span>
              <span>{renderInlineSegments(match[2])}</span>
            </div>
          );
        }
        return <p key={i}>{renderInlineSegments(trimmed)}</p>;
      })}
      {isStreaming && (
        <span className="inline-block h-4 w-1.5 animate-pulse bg-indigo-500 align-middle ml-1 rounded-xs" />
      )}
    </div>
  );
}

export default function MessageBubble({ message, isStreaming = false }) {
  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div className="flex justify-end">
        <div className="flex max-w-[85%] sm:max-w-[75%] items-start gap-2.5">
          <div className="rounded-2xl rounded-tr-sm bg-slate-900 px-4 py-2.5 text-sm text-white shadow-sm">
            <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>
          </div>
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-200 text-slate-700">
            <User className="h-4 w-4" />
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex items-start gap-3">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-indigo-600 to-violet-600 text-white shadow-sm">
        <Bot className="h-4 w-4" />
      </div>

      <div className="min-w-0 flex-1 rounded-2xl rounded-tl-sm border border-slate-200 bg-white p-4 shadow-sm">
        {message.standalone_query && (
          <div className="mb-2.5 inline-flex items-center gap-1.5 rounded-md bg-slate-100 px-2 py-1 text-[11px] text-slate-600">
            <Search className="h-3 w-3 text-indigo-500 shrink-0" />
            <span>
              Searched: <em className="not-italic font-medium text-slate-800">{message.standalone_query}</em>
            </span>
          </div>
        )}

        <FormattedAnswer content={message.content} isStreaming={isStreaming} />

        <CitationList citations={message.citations} />
      </div>
    </div>
  );
}
