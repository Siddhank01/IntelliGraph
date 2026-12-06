import { useState, useEffect } from 'react'

export const useAuth = () => {
  const [authenticated, setAuthenticated] = useState<boolean>(false)
  const [user, setUser] = useState<any>(null)

  useEffect(() => {
    const checkAuth = async () => {
      try {
        const response = await fetch('/health/live', {
          credentials: 'include'
        })
        setAuthenticated(response.ok)
      } catch {
        setAuthenticated(false)
      }
    }
    checkAuth()
  }, [])

  return { authenticated, user }
}