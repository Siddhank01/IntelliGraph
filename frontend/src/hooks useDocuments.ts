import { useQuery, useMutation } from '@tanstack/react-query'
import { api, Document } from '@/lib/api'

export const useDocuments = () => {
  const { data: documents, isLoading } = useQuery(['documents'], () =>
    api.listDocuments()
  )

  const { mutate: deleteDocument } = useMutation<
    void,
    Error,
    number
  >(
    ['deleteDocument'],
    async (docId: number) => {
      await api.deleteDocument(docId)
    }
  )

  return { documents, isLoading, deleteDocument }
}