
import { useEffect, useState } from 'react'
import AdminLoginPage from './AdminLoginPage'
import AdminWorkspace from './AdminWorkspace'

const API_BASE = 'http://localhost:8000'

interface AdminAccount {
  admin_id: number
  username: string
  email: string
}

export default function AdminPortal() {
  const [admin, setAdmin] = useState<AdminAccount | null>(null)
  const [checkingSession, setCheckingSession] = useState(true)

  useEffect(() => {
    let cancelled = false

    async function checkAdminSession() {
      try {
        const response = await fetch(`${API_BASE}/admin/auth/me`, {
          credentials: 'include',
        })

        if (response.ok) {
          const result = await response.json()
          if (!cancelled) setAdmin(result.admin)
        }
      } catch {
        // API unavailable or no valid admin session; show login.
      } finally {
        if (!cancelled) setCheckingSession(false)
      }
    }

    void checkAdminSession()

    return () => {
      cancelled = true
    }
  }, [])

  async function handleLogin(
    username: string,
    password: string,
  ): Promise<void> {
    const response = await fetch(`${API_BASE}/admin/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({ username, password }),
    })

    const result = await response.json().catch(() => ({}))

    if (!response.ok) {
      throw new Error(result.detail || 'Admin login failed.')
    }

    const verifyResponse = await fetch(`${API_BASE}/admin/auth/me`, {
      credentials: 'include',
    })

    const verifyResult = await verifyResponse.json().catch(() => ({}))

    if (!verifyResponse.ok || !verifyResult.admin) {
      throw new Error('Admin login succeeded, but session verification failed.')
    }

    setAdmin(verifyResult.admin)
  }

  async function handleLogout(): Promise<void> {
    const response = await fetch(`${API_BASE}/admin/auth/logout`, {
      method: 'POST',
      credentials: 'include',
    })

    if (!response.ok) {
      throw new Error('Could not log out the administrator.')
    }

    setAdmin(null)
  }

  if (checkingSession) {
    return <main className="admin-login-page">Checking admin session...</main>
  }

  if (!admin) {
    return <AdminLoginPage onLogin={handleLogin} />
  }

  return (
    <AdminWorkspace
      adminUsername={admin.username}
      onLogout={handleLogout}
    />
  )
}
