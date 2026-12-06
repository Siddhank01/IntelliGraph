export interface HealthLive {
  status: 'alive'
}

export interface HealthReady {
  status: 'ready'
}

export interface Document {
  id: number
  original_filename: string
  storage_key: string
  file_type: string
  num_pages: number
  status: 'uploaded' | 'processing' | 'paused' | 'processed' | 'failed'
  processing_stage?: string | null
  job_id?: string | null
  error_message?: string | null
  ocr_status?: string | null
  created_at: string
}

export interface JobStatus {
  job_id: string
  status: 'pending' | 'processing' | 'paused' | 'completed' | 'failed'
  progress: number | null
  stage?: string | null
  error_message?: string
  document_id?: number | null
}

export interface Citation {
  document_id: number
  original_filename: string
  page_number: number | null
  chunk_index: number
  location_type: string
  location_label?: string | null
}

export interface AnswerResponse {
  answer: string
  citations: Citation[]
  conversation_id: string
}

export interface ConversationMessage {
  id: number
  role: 'user' | 'assistant'
  content: string
  document_id: number | null
  citations: Citation[]
  created_at: string
}

export interface ConversationResponse {
  id: string
  document_id: number | null
  created_at: string
  updated_at: string
  messages: ConversationMessage[]
}

export interface QueryRequest {
  question: string
}

export interface DocumentUploadResponse {
  document_id: number
  storage_key: string
  original_filename: string
  num_pages: number
  job_id: string
  status: string
}

export interface Message {
  role: 'user' | 'assistant'
  content: string
  citations?: Citation[]
}