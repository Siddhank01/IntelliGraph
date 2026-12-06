import { useRef, useState } from 'react'
import { Document } from '@/types'

interface SidebarProps {
  selectedDoc: number | null
  onSelect: (docId: number | null) => void
  documents: Document[]
  isLoading?: boolean
  error?: string | null
  onUpload?: (file: File) => Promise<void>
  onResume?: (jobId: string) => Promise<void>
  onReindex?: (docId: number) => Promise<void>
  onDelete?: (docId: number) => Promise<void>
  onNewChat?: () => void
  isOpen?: boolean
  onClose?: () => void
}

export const Sidebar = ({
  selectedDoc,
  onSelect,
  documents,
  isLoading = false,
  error = null,
  onUpload,
  onResume,
  onReindex,
  onDelete,
  onNewChat,
  isOpen = false,
  onClose,
}: SidebarProps) => {
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState<string | null>(null)
  const [resumeError, setResumeError] = useState<string | null>(null)
  const [resumingJobId, setResumingJobId] = useState<string | null>(null)

  const resumeDocument = async (
    event: React.MouseEvent<HTMLButtonElement>,
    jobId: string
  ) => {
    event.stopPropagation()
    if (!onResume) return
    setResumingJobId(jobId)
    setResumeError(null)
    try {
      await onResume(jobId)
    } catch (err: any) {
      const detail = err?.response?.data?.detail
      setResumeError(
        typeof detail === 'string' && detail
          ? detail
          : 'Unable to resume document processing.'
      )
    } finally {
      setResumingJobId(null)
    }
  }

  const reindexDocument = async (
    event: React.MouseEvent<HTMLButtonElement>,
    docId: number
  ) => {
    event.stopPropagation()
    if (!onReindex) return
    const operationId = `reindex:${docId}`
    setResumingJobId(operationId)
    setResumeError(null)
    try {
      await onReindex(docId)
    } catch (err: any) {
      const detail = err?.response?.data?.detail
      setResumeError(
        typeof detail === 'string' && detail
          ? detail
          : 'Unable to re-embed this document.'
      )
    } finally {
      setResumingJobId(null)
    }
  }

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file || !onUpload) return
    setUploading(true)
    setUploadError(null)
    try {
      await onUpload(file)
    } catch (err: any) {
      const detail = err?.response?.data?.detail
      setUploadError(
        typeof detail === 'string' && detail
          ? detail
          : 'Failed to upload document.'
      )
    } finally {
      setUploading(false)
      if (fileInputRef.current) {
        fileInputRef.current.value = ''
      }
    }
  }

  return (
    <aside className={`sidebar ${isOpen ? 'open' : ''}`}>
      <div className="sidebar-header">
        <div className="sidebar-brand">
          <span className="sidebar-logo" aria-hidden="true">
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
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
          </span>
          <h2 className="sidebar-title">IntelliGraph</h2>
        </div>

        <div className="sidebar-header-actions">
          <button
            type="button"
            onClick={() => {
              onSelect(null)
              onNewChat?.()
              onClose?.()
            }}
            className="btn-sm"
          >
            New chat
          </button>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="sidebar-close-btn"
              aria-label="Close sidebar"
            >
              ✕
            </button>
          )}
        </div>
      </div>

      {onUpload && (
        <div className="sidebar-upload-box">
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.png,.jpg,.jpeg,.csv,.json,.xlsx,application/pdf"
            onChange={handleFileChange}
            hidden
          />
          <button
            type="button"
            className="upload-btn"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {uploading ? 'Uploading...' : '+ Upload document'}
          </button>
          {uploadError && <p className="sidebar-error">{uploadError}</p>}
        </div>
      )}

      <div className="sidebar-list">
        <div className="sidebar-section-label">Documents</div>

        {isLoading && (
          <p className="sidebar-empty">Loading documents...</p>
        )}

        {!isLoading && error && (
          <p className="sidebar-notice">{error}</p>
        )}

        {!isLoading && !error && documents.length === 0 && (
          <p className="sidebar-empty">
            No documents yet. Upload a supported document to get started.
          </p>
        )}

        {documents.map((doc) => {
          const isSelected = selectedDoc === doc.id
          const jobId = doc.job_id
          return (
            <div
              key={doc.id}
              onClick={() => {
                onSelect(doc.id)
                onClose?.()
              }}
              className={`doc-item ${isSelected ? 'selected' : ''}`}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault()
                  onSelect(doc.id)
                  onClose?.()
                }
              }}
            >
              <div className="doc-item-row">
                <span className="doc-pages-badge">
                  {doc.num_pages > 0
                    ? `${doc.num_pages}p`
                    : doc.file_type.toUpperCase()}
                </span>
                <span className="doc-name" title={doc.original_filename}>
                  {doc.original_filename}
                </span>
                {onDelete && (
                  <button
                    type="button"
                    className="doc-delete-btn"
                    title="Delete document"
                    aria-label={`Delete ${doc.original_filename}`}
                    onClick={(e) => {
                      e.stopPropagation()
                      onDelete(doc.id)
                    }}
                  >
                    ×
                  </button>
                )}
              </div>
              <div className="doc-meta">
                <span>
                  {doc.status === 'paused' && doc.processing_stage === 'paused_rate_limit'
                    ? 'Paused due to rate limits'
                    : doc.processing_stage?.replace(/_/g, ' ') || doc.status}
                </span>
                {doc.error_message && (
                  <span className="sidebar-notice">{doc.error_message}</span>
                )}
                {onResume &&
                  jobId &&
                  (doc.status === 'paused' ||
                    doc.status === 'processing' ||
                    doc.status === 'failed') && (
                    <button
                      type="button"
                      className="btn-sm"
                      disabled={resumingJobId === jobId}
                      onClick={(event) => resumeDocument(event, jobId)}
                    >
                      {resumingJobId === jobId
                        ? 'Resuming...'
                        : doc.status === 'failed'
                          ? 'Retry'
                          : 'Resume'}
                    </button>
                  )}
                {onReindex && doc.status === 'processed' && (
                  <button
                    type="button"
                    className="btn-sm"
                    disabled={resumingJobId === `reindex:${doc.id}`}
                    onClick={(event) => reindexDocument(event, doc.id)}
                  >
                    {resumingJobId === `reindex:${doc.id}` ? 'Re-embedding...' : 'Re-embed'}
                  </button>
                )}
              </div>
            </div>
          )
        })}
      </div>
      {resumeError && <p className="sidebar-error">{resumeError}</p>}

    </aside>
  )
}
