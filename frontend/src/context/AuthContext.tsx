import React, { useCallback, useEffect, useState } from 'react'
import {
  apiClient,
  clearStoredTokens,
  getStoredAccessToken,
  setUnauthorizedHandler,
} from '../api/client'
import type { User } from '../types/api'
import { AuthContext } from './useAuth'

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null)
  const [isLoading, setIsLoading] = useState<boolean>(true)

  const handleUnauthorized = useCallback(() => {
    clearStoredTokens()
    setUser(null)
  }, [])

  useEffect(() => {
    setUnauthorizedHandler(handleUnauthorized)
  }, [handleUnauthorized])

  const refreshUser = useCallback(async () => {
    const token = getStoredAccessToken()
    if (!token) {
      setUser(null)
      setIsLoading(false)
      return
    }
    try {
      const profile = await apiClient.me()
      setUser(profile)
    } catch {
      clearStoredTokens()
      setUser(null)
    } finally {
      setIsLoading(false)
    }
  }, [])

  useEffect(() => {
    void refreshUser()
  }, [refreshUser])

  const login = useCallback(async (email: string, password: string): Promise<User> => {
    const res = await apiClient.login(email, password)
    setUser(res.user)
    return res.user
  }, [])

  const logout = useCallback(async (): Promise<void> => {
    try {
      await apiClient.logout()
    } finally {
      clearStoredTokens()
      setUser(null)
    }
  }, [])

  return (
    <AuthContext.Provider
      value={{
        user,
        isLoading,
        isAuthenticated: user !== null,
        login,
        logout,
        refreshUser,
      }}
    >
      {children}
    </AuthContext.Provider>
  )
}
