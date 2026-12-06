import { useState, useEffect, useRef } from 'react'
import { useDocuments } from '@/hooks/useDocuments'
import { useQuery } from '@/hooks/useQuery'
import { Message } from '@/types'
import { MessageBubble } from '@/components/MessageBubble'
import { MessageComposer } from '@/components/MessageComposer'
import { Sidebar } from '@/components/Sidebar'
import { getConversation } from '@/api/api'

const ACTIVE_CONVERSATION_KEY = 'graphrag.activeConversationId'

export const ChatPage = () => {
  const {
    documents,
    isLoading,
    error: docsError,
    deleteDocument,
    uploadDocument,
    resumeDocumentIngestion,
    reindexDocument,
  } = useDocuments()
  const { mutate: submitQuery } = useQuery()

  const [selectedDoc, setSelectedDoc] = useState<number | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [conversationId, setConversationId] = useState<string | null>(() =>
    typeof window === 'undefined'
      ? null
      : window.localStorage.getItem(ACTIVE_CONVERSATION_KEY)
  )
  const [input, setInput] = useState<string>('')
  const [submitting, setSubmitting] = useState(false)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [queryError, setQueryError] = useState<string | null>(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)

  const selectedDocument = documents.find((d) => d.id === selectedDoc)

  useEffect(() => {
    if (!conversationId) {
      setMessages([])
      setHistoryLoading(false)
      return
    }

    let active = true
    setHistoryLoading(true)
    getConversation(conversationId)
      .then((conversation) => {
        if (!active) return
        setSelectedDoc(conversation.document_id)
        setMessages(
          conversation.messages.map((message) => ({
            role: message.role,
            content: message.content,
            citations: message.citations,
          }))
        )
      })
      .catch((err: any) => {
        if (!active) return
        if (err?.response?.status === 404) {
          setConversationId(null)
          setMessages([])
        } else {
          setQueryError('Conversation history could not be loaded.')
        }
      })
      .finally(() => {
        if (active) setHistoryLoading(false)
      })

    return () => {
      active = false
    }
  }, [conversationId])

  useEffect(() => {
    if (conversationId) {
      window.localStorage.setItem(ACTIVE_CONVERSATION_KEY, conversationId)
    } else {
      window.localStorage.removeItem(ACTIVE_CONVERSATION_KEY)
    }
  }, [conversationId])

  const handleNewChat = () => {
    setSelectedDoc(null)
    setMessages([])
    setConversationId(null)
    setQueryError(null)
  }

  const handleSelectDocument = (docId: number | null) => {
    if (docId !== selectedDoc) {
      setMessages([])
      setConversationId(null)
      setQueryError(null)
    }
    setSelectedDoc(docId)
  }

  const handleSend = async () => {
    const trimmed = input.trim()
    if (!trimmed || submitting || historyLoading) return

    const userMessage: Message = { role: 'user', content: trimmed }
    setMessages((prev) => [...prev, userMessage])
    setInput('')
    setSubmitting(true)
    setQueryError(null)

    try {
      const response = await submitQuery({
        question: trimmed,
        docId: selectedDoc ?? undefined,
        conversationId: conversationId ?? undefined,
      })
      setConversationId(response.conversation_id)
      const assistantMessage: Message = {
        role: 'assistant',
        content: response.answer,
        citations: response.citations,
      }
      setMessages((prev) => [...prev, assistantMessage])
    } catch (err: any) {
      const status = err?.response?.status
      const detail = err?.response?.data?.detail
      if (typeof detail === 'string' && detail) {
        setQueryError(detail)
      } else if (status && status >= 500) {
        setQueryError('Backend server error while processing your question.')
      } else {
        setQueryError(
          'Could not reach the IntelliGraph API server. Make sure the backend is running.'
        )
      }
    } finally {
      setSubmitting(false)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  useEffect(() => {
    if (typeof scrollRef.current?.scrollIntoView === 'function') {
      scrollRef.current.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }, [messages, submitting])

  return (
    <div className="chat-layout">
      <Sidebar
        selectedDoc={selectedDoc}
        onSelect={handleSelectDocument}
        documents={documents}
        isLoading={isLoading}
        error={docsError}
        onUpload={async (file) => {
          await uploadDocument(file)
        }}
        onResume={resumeDocumentIngestion}
        onReindex={reindexDocument}
        onDelete={async (docId) => {
          await deleteDocument(docId)
          if (selectedDoc === docId) handleNewChat()
        }}
        onNewChat={handleNewChat}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      {sidebarOpen && (
        <div
          className="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      <div className="chat-main">
        <header className="chat-header">
          <div className="chat-header-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open documents sidebar"
            >
              ☰
            </button>
            <div>
              <h1 className="chat-header-title">
                {selectedDocument
                  ? selectedDocument.original_filename
                  : 'IntelliGraph Chat'}
              </h1>
              <p className="chat-header-subtitle">
                {selectedDocument
                  ? `${selectedDocument.num_pages} pages · ${selectedDocument.status}`
                  : 'Ask questions across your knowledge graph and indexed documents'}
              </p>
            </div>
          </div>

          <div className="chat-header-actions">
            {(selectedDocument?.status === 'processing' ||
              selectedDocument?.status === 'paused') && (
              <span className="status-badge">
                {selectedDocument.status === 'paused' &&
                selectedDocument.processing_stage === 'paused_rate_limit'
                  ? 'Paused due to rate limits'
                  : selectedDocument.processing_stage?.replace(/_/g, ' ') ||
                    selectedDocument.status}
              </span>
            )}
            <button
              type="button"
              onClick={handleNewChat}
              className="btn-sm"
            >
              New chat
            </button>
          </div>
        </header>

        <div className="chat-messages">
          {messages.length === 0 && (
            <div className="chat-empty-state">
              <div className="chat-empty-icon" aria-hidden="true">
                <svg
                  width="28"
                  height="28"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <circle cx="12" cy="5" r="2.5" />
                  <circle cx="5.5" cy="17.5" r="2.5" />
                  <circle cx="18.5" cy="17.5" r="2.5" />
                  <path d="M10.6 7.1 6.9 15.4" />
                  <path d="M13.4 7.1 17.1 15.4" />
                  <path d="M8 17.5h8" />
                </svg>
              </div>
              <h2 className="chat-empty-title">Ask your knowledge graph</h2>
              <p className="chat-empty-description">
                {selectedDocument
                  ? `Asking within "${selectedDocument.original_filename}". Type a question below.`
                  : 'Select a document from the sidebar or ask a question directly below.'}
              </p>
            </div>
          )}

          {messages.map((msg, idx) => (
            <MessageBubble
              key={idx}
              role={msg.role}
              content={msg.content}
              citations={msg.citations}
              isUser={msg.role === 'user'}
            />
          ))}

          {submitting && (
            <div className="chat-thinking" role="status">
              <span className="auth-spinner" aria-hidden="true" />
              <span>Generating answer and sources...</span>
            </div>
          )}

          {queryError && (
            <div className="auth-error chat-error-banner" role="alert">
              <span>{queryError}</span>
            </div>
          )}

          <div ref={scrollRef} />
        </div>

        <MessageComposer
          value={input}
          onChange={setInput}
          onSend={handleSend}
          onKeyDown={handleKeyDown}
          disabled={submitting || historyLoading}
          placeholder="Ask a question about your documents..."
        />
      </div>
    </div>
  )
}
