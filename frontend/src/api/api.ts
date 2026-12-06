import axios from 'axios'
import type {
  AnswerResponse,
  ConversationResponse,
  Document,
  JobStatus,
} from '@/types'

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

export const api = axios.create({
  baseURL: API_BASE_URL,
  withCredentials: true,
  timeout: 30000,
})

export const healthLive = async (): Promise<{ status: 'alive' }> => {
  return (await api.get('/health/live')).data
}

export const healthReady = async (): Promise<{ status: 'ready' }> => {
  return (await api.get('/health/ready')).data
}

export const listDocuments = async (): Promise<Document[]> => {
  return (await api.get('/v1/documents')).data
}

export const getDocument = async (docId: number): Promise<Document> => {
  return (await api.get(`/v1/documents/${docId}`)).data
}

export const deleteDocument = async (docId: number): Promise<void> => {
  await api.delete(`/v1/documents/${docId}`)
}

export const getIngestionStatus = async (jobId: string): Promise<JobStatus> => {
  return (await api.get(`/v1/ingestions/${jobId}`)).data
}

export const resumeIngestion = async (jobId: string): Promise<JobStatus> => {
  return (await api.post(`/v1/ingestions/${jobId}/resume`)).data
}

export const reindexDocument = async (docId: number): Promise<JobStatus> => {
  return (await api.post(`/v1/documents/${docId}/reindex`)).data
}

export const submitQuery = async (
  question: string,
  docId?: number,
  conversationId?: string
): Promise<AnswerResponse> => {
  return (
    await api.post('/v1/query', {
      question,
      docId,
      conversation_id: conversationId,
    })
  ).data
}

export const getConversation = async (
  conversationId: string
): Promise<ConversationResponse> => {
  return (await api.get(`/v1/conversations/${conversationId}`)).data
}

export const uploadDocument = async (file: File) => {
  const formData = new FormData()
  formData.append('file', file)
  return api.post('/v1/documents', formData, { timeout: 300000 })
}