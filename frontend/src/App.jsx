import { useCallback, useEffect, useRef, useState } from "react";
import {
  createConversation,
  deleteConversation,
  deleteDocument,
  fetchConversation,
  fetchConversations,
  fetchDocuments,
  fetchHealth,
  streamChat,
  uploadDocuments,
} from "./api/client";
import ChatArea from "./components/ChatArea";
import EvaluationModal from "./components/EvaluationModal";
import Sidebar from "./components/Sidebar";

export default function App() {
  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [conversations, setConversations] = useState([]);
  const [activeConversationId, setActiveConversationId] = useState(null);
  const [messages, setMessages] = useState([]);

  const [isUploading, setIsUploading] = useState(false);
  const [deletingDocId, setDeletingDocId] = useState(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamStage, setStreamStage] = useState(null);
  const [errorBanner, setErrorBanner] = useState("");
  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false);
  const [isEvalOpen, setIsEvalOpen] = useState(false);

  const abortRef = useRef(null);

  const loadInitialData = useCallback(async () => {
    try {
      const [h, docsRes, convs] = await Promise.all([
        fetchHealth(),
        fetchDocuments(),
        fetchConversations(),
      ]);
      setHealth(h);
      setDocuments(docsRes.documents || []);
      setConversations(convs || []);
    } catch (err) {
      setErrorBanner(
        err.message || "Could not reach backend API. Ensure FastAPI is running on port 8000."
      );
    }
  }, []);

  useEffect(() => {
    loadInitialData();
  }, [loadInitialData]);

  const refreshDocumentsAndHealth = async () => {
    const [h, docsRes] = await Promise.all([fetchHealth(), fetchDocuments()]);
    setHealth(h);
    setDocuments(docsRes.documents || []);
  };

  const refreshConversations = async () => {
    const convs = await fetchConversations();
    setConversations(convs || []);
  };

  const handleUploadFiles = async (files) => {
    setIsUploading(true);
    setErrorBanner("");
    try {
      const result = await uploadDocuments(files);
      await refreshDocumentsAndHealth();
      return result;
    } finally {
      setIsUploading(false);
    }
  };

  const handleDeleteDoc = async (documentId) => {
    setDeletingDocId(documentId);
    setErrorBanner("");
    try {
      await deleteDocument(documentId);
      setSelectedDocIds((prev) => prev.filter((id) => id !== documentId));
      await refreshDocumentsAndHealth();
    } catch (err) {
      setErrorBanner(err.message || "Failed to delete document.");
    } finally {
      setDeletingDocId(null);
    }
  };

  const handleToggleDoc = (documentId) => {
    setSelectedDocIds((prev) =>
      prev.includes(documentId)
        ? prev.filter((id) => id !== documentId)
        : [...prev, documentId]
    );
  };

  const handleSelectConversation = async (conversationId) => {
    setErrorBanner("");
    try {
      const detail = await fetchConversation(conversationId);
      setActiveConversationId(detail.conversation_id);
      setMessages(detail.messages || []);
    } catch (err) {
      setErrorBanner(err.message || "Failed to load conversation.");
    }
  };

  const handleNewConversation = async () => {
    setErrorBanner("");
    try {
      const created = await createConversation();
      setActiveConversationId(created.conversation_id);
      setMessages([]);
      await refreshConversations();
    } catch (err) {
      setErrorBanner(err.message || "Could not create a new conversation.");
    }
  };

  const handleDeleteConversation = async (conversationId) => {
    try {
      await deleteConversation(conversationId);
      if (activeConversationId === conversationId) {
        setActiveConversationId(null);
        setMessages([]);
      }
      await refreshConversations();
    } catch (err) {
      setErrorBanner(err.message || "Failed to delete conversation.");
    }
  };

  const handleStopStreaming = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setStreamStage(null);
  };

  const handleSendMessage = async (question) => {
    setErrorBanner("");
    const userMsgId = `local-user-${Date.now()}`;
    const assistantMsgId = `local-assistant-${Date.now()}`;

    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: "user", content: question },
      {
        id: assistantMsgId,
        role: "assistant",
        content: "",
        citations: [],
        standalone_query: null,
      },
    ]);

    setIsStreaming(true);
    setStreamStage("rewriting");
    const controller = new AbortController();
    abortRef.current = controller;

    let resolvedConvId = activeConversationId;
    let streamError = null;

    try {
      await streamChat({
        question,
        conversationId: activeConversationId,
        documentIds: selectedDocIds,
        signal: controller.signal,
        onStatus: (payload) => {
          if (payload.conversation_id) {
            resolvedConvId = payload.conversation_id;
            setActiveConversationId(payload.conversation_id);
          }
          if (payload.stage) {
            setStreamStage(payload.stage);
          }
        },
        onCitations: (payload) => {
          if (payload.conversation_id) {
            resolvedConvId = payload.conversation_id;
            setActiveConversationId(payload.conversation_id);
          }
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? {
                    ...m,
                    citations: payload.citations || [],
                    standalone_query:
                      payload.standalone_query &&
                      payload.standalone_query !== question
                        ? payload.standalone_query
                        : null,
                  }
                : m
            )
          );
        },
        onToken: (payload) => {
          const token = payload.token || "";
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantMsgId
                ? { ...m, content: (m.content || "") + token }
                : m
            )
          );
        },
        onDone: async (payload) => {
          if (payload.conversation_id) {
            resolvedConvId = payload.conversation_id;
            setActiveConversationId(payload.conversation_id);
          }
          await refreshConversations();
        },
        onError: (payload) => {
          streamError = payload.error || "An error occurred while generating the answer.";
          setErrorBanner(streamError);
        },
      });
    } catch (err) {
      if (err.name !== "AbortError") {
        streamError = err.message || "Connection interrupted during streaming.";
        setErrorBanner(streamError);
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
      setStreamStage(null);

      // Remove empty assistant placeholder if an error prevented any tokens
      if (streamError) {
        setMessages((prev) =>
          prev.filter((m) => !(m.id === assistantMsgId && !m.content))
        );
      } else if (resolvedConvId) {
        refreshConversations().catch(() => {});
      }
    }
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-slate-50">
      <Sidebar
        isOpenMobile={isMobileSidebarOpen}
        onCloseMobile={() => setIsMobileSidebarOpen(false)}
        health={health}
        documents={documents}
        selectedDocIds={selectedDocIds}
        onToggleDoc={handleToggleDoc}
        onSelectAllDocs={() => setSelectedDocIds([])}
        onUploadFiles={handleUploadFiles}
        isUploading={isUploading}
        onDeleteDoc={handleDeleteDoc}
        deletingDocId={deletingDocId}
        conversations={conversations}
        activeConversationId={activeConversationId}
        onSelectConversation={handleSelectConversation}
        onNewConversation={handleNewConversation}
        onDeleteConversation={handleDeleteConversation}
        onOpenEvaluation={() => setIsEvalOpen(true)}
      />

      <ChatArea
        onOpenMobileSidebar={() => setIsMobileSidebarOpen(true)}
        health={health}
        documents={documents}
        selectedDocIds={selectedDocIds}
        messages={messages}
        isStreaming={isStreaming}
        streamStage={streamStage}
        errorBanner={errorBanner}
        onDismissError={() => setErrorBanner("")}
        onSendMessage={handleSendMessage}
        onStopStreaming={handleStopStreaming}
      />

      <EvaluationModal
        isOpen={isEvalOpen}
        onClose={() => setIsEvalOpen(false)}
        documents={documents}
      />
    </div>
  );
}
