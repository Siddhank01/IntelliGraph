import { useState, useEffect, useCallback } from 'react'
import {
  listDocuments,
  deleteDocument as apiDeleteDocument,
  uploadDocument as apiUploadDocument,
  resumeIngestion as apiResumeIngestion,
  reindexDocument as apiReindexDocument,
} from '@/api/api'
import { Document } from '@/types'

export const useDocuments = () => {
  const [documents, setDocuments] = useState<Document[]>([])
  const [isLoading, setIsLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)

  const refreshDocuments = useCallback(async (silent = false) => {
    if (!silent) setIsLoading(true)
    setError(null)
    try {
      const data = await listDocuments()
      setDocuments(Array.isArray(data) ? data : [])
    } catch (err: any) {
      setDocuments([])
      const status = err?.response?.status
      if (status >= 500) {
        setError('Backend database unavailable while loading documents.')
      } else {
        setError('Unable to reach backend API to load documents.')
      }
    } finally {
      if (!silent) setIsLoading(false)
    }
  }, [])

  useEffect(() => {
    refreshDocuments()
  }, [refreshDocuments])

  const hasActiveIngestion = documents.some(
    (document) => document.status === 'uploaded' || document.status === 'processing'
  )

  useEffect(() => {
    if (!hasActiveIngestion) return
    const timer = window.setInterval(() => {
      refreshDocuments(true)
    }, 2000)
    return () => window.clearInterval(timer)
  }, [hasActiveIngestion, refreshDocuments])

  const deleteDocument = useCallback(
    async (docId: number) => {
      await apiDeleteDocument(docId)
      setDocuments((prev) => prev.filter((doc) => doc.id !== docId))
    },
    []
  )

  const uploadDocument = useCallback(
    async (file: File) => {
      const res = await apiUploadDocument(file)
      await refreshDocuments(true)
      return res.data
    },
    [refreshDocuments]
  )

  const resumeDocumentIngestion = useCallback(
    async (jobId: string) => {
      await apiResumeIngestion(jobId)
      await refreshDocuments(true)
    },
    [refreshDocuments]
  )

  const reindexDocument = useCallback(
    async (docId: number) => {
      await apiReindexDocument(docId)
      await refreshDocuments(true)
    },
    [refreshDocuments]
  )

  return {
    documents,
    isLoading,
    error,
    refreshDocuments,
    deleteDocument,
    uploadDocument,
    resumeDocumentIngestion,
    reindexDocument,
  }
}
