import { useMutation } from '@tanstack/react-query'
import { api, AnswerResponse } from '@/lib/api'

export const useQuery = () => {
  const { mutate: submitQuery } = useMutation<
    AnswerResponse,
    Error,
    { question: string; docId?: number }
  >(
    ['query'],
    async ({ question, docId }) => api.submitQuery(question, docId)
  )
  return { mutate: submitQuery }
}