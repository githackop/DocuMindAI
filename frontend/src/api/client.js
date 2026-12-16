const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

function apiUrl(path) {
  return `${API_BASE}${path}`;
}

async function parseError(res) {
  try {
    const data = await res.json();
    return data.detail || data.error || `Request failed (${res.status})`;
  } catch {
    return `Request failed (${res.status})`;
  }
}

export async function fetchHealth() {
  const res = await fetch(apiUrl("/api/health"));
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchDocuments() {
  const res = await fetch(apiUrl("/api/documents"));
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadDocuments(files) {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  const res = await fetch(apiUrl("/api/documents/upload"), {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteDocument(documentId) {
  const res = await fetch(apiUrl(`/api/documents/${encodeURIComponent(documentId)}`), {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchConversations() {
  const res = await fetch(apiUrl("/api/conversations"));
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createConversation() {
  const res = await fetch(apiUrl("/api/conversations"), { method: "POST" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchConversation(conversationId) {
  const res = await fetch(
    apiUrl(`/api/conversations/${encodeURIComponent(conversationId)}`)
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteConversation(conversationId) {
  const res = await fetch(
    apiUrl(`/api/conversations/${encodeURIComponent(conversationId)}`),
    { method: "DELETE" }
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function runEvaluation({ cases = null, top_k = 5, use_reranker = true }) {
  const res = await fetch(apiUrl("/api/evaluate"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cases, top_k, use_reranker }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

/**
 * Stream RAG responses over Server-Sent Events (POST + ReadableStream).
 */
export async function streamChat({
  question,
  conversationId,
  documentIds,
  signal,
  onStatus,
  onCitations,
  onToken,
  onDone,
  onError,
}) {
  const res = await fetch(apiUrl("/api/chat/stream"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      conversation_id: conversationId || null,
      document_ids: documentIds && documentIds.length > 0 ? documentIds : null,
    }),
    signal,
  });

  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  if (!res.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchBlock = (rawBlock) => {
    const block = rawBlock.replace(/\r\n/g, "\n").trim();
    if (!block) return;

    let eventName = "message";
    const dataLines = [];

    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    let payload;
    try {
      payload = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }

    if (eventName === "status") onStatus?.(payload);
    else if (eventName === "citations") onCitations?.(payload);
    else if (eventName === "token") onToken?.(payload);
    else if (eventName === "done") onDone?.(payload);
    else if (eventName === "error") onError?.(payload);
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const normalized = buffer.replace(/\r\n/g, "\n");
    const parts = normalized.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      dispatchBlock(part);
    }
  }

  if (buffer.trim()) {
    dispatchBlock(buffer);
  }
}
