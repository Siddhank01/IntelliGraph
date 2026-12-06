import { useState, useCallback } from 'react'
import { submitQuery as apiSubmitQuery } from '@/api/api'
import { AnswerResponse } from '@/types'

export const useQuery = () => {
  const [isLoading, setIsLoading] = useState(false)

  const mutate = useCallback(
    async ({
      question,
      docId,
      conversationId,
    }: {
      question: string
      docId?: number
      conversationId?: string
    }): Promise<AnswerResponse> => {
      setIsLoading(true)
      try {
        return await apiSubmitQuery(question, docId, conversationId)
      } finally {
        setIsLoading(false)
      }
    },
    []
  )

  return { mutate, isLoading }
}
