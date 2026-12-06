import { useState, useEffect, useRef } from 'react'
import { useQuery, useMutation } from '@tanstack/react-query'
import { api, AnswerResponse, Citation, Message } from '@/lib/api'
import { useAuth } from '@/lib/auth'
import { MessageComposer } from '@/components/MessageComposer'
import { Sidebar } from '@/components/Sidebar'

export const ChatArea = ({
  selectedDoc,
  documents
}: {
  selectedDoc: number | null
  documents: Document[] | undefined
}) => {
  const { user } = useAuth()
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState<string>('')
  const [loading, setLoading] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)

  const { mutate: submitQuery } = useMutation<
    AnswerResponse,
    Error,
    { question: string; docId?: number }
  >(
    ['query'],
    async ({ question, docId }) => {
      if (!question.trim()) return
      const response = await api.submitQuery(question, docId)
      return response
    }
  )

  const handleSend = async () => {
    if (!input.trim() || submitting) return
    setSubmitting(true)
    try {
      const response = await submitQuery({ question: input, docId: selectedDoc })
      const newMessage: Message = { role: 'user', content: input }
      const assistantMessage: Message = {
        role: 'assistant',
        content: response.answer,
        citations: response.citations,
      }
      setMessages(prev => [...prev, newMessage, assistantMessage])
      setInput('')
    } catch (error) {
      console.error('Query failed:', error)
    } finally {
      setSubmitting(false)
      scrollRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  if (!documents) {
    return <p>Loading documents...</p>
  }

  return (
    <div className="flex flex-col h-screen">
      <Sidebar selectedDoc={selectedDoc} onSelect={onSelect} documents={documents} />
      <div className="flex-1 flex flex-col">
        <div className="flex items-center justify-between p-4 border-b border-border">
          <h2 className="text-lg font-medium">
            {selectedDoc
              ? documents?.find(d => d.id === selectedDoc)?.original_filename
              : 'Chat'}
            {selectedDoc &&
            (documents?.find(d => d.id === selectedDoc)?.status === 'processing' ||
              documents?.find(d => d.id === selectedDoc)?.status === 'paused') && (
              <span className="status-badge">
                {documents?.find(d => d.id === selectedDoc)?.status === 'paused' &&
                documents?.find(d => d.id === selectedDoc)?.processing_stage ===
                  'paused_rate_limit'
                  ? 'Paused due to rate limits'
                  : documents?.find(d => d.id === selectedDoc)?.processing_stage?.replace(
                      /_/g,
                      ' '
                    ) ||
                    'Processing'}
              </span>
            )}
          </h2>
          <button
            onClick={() => setSelectedDoc(null)}
            className="btn-sm reset-btn">
            New chat
          </button>
        </div>

        <div className="flex-1 p-4 overflow-y-auto">
          {messages.length === 0 && !selectedDoc && (
            <p className="text-center text-muted-foreground">
              Select a document from the sidebar to start asking questions
            </p>
          )}

          {messages.map((msg, idx) => (
            <MessageBubble
              key={idx}
              role={msg.role}
              content={msg.content}
              citations={msg.citations}
              isUser={msg.role === 'user'}
            />
          )}

          {loading && <p className="loading">Generating answer...</p>}

          {submitting && <p className="submitting">Sending question...</p>}
        </div>

        <MessageComposer
          onSend={handleSend}
          onKeyDown={handleKeyDown}
          disabled={loading || submitting}
          placeholder="Ask a question about your document..."
        />
      </div>
    </div>
  )
}