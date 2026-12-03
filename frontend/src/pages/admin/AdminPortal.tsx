
import { useEffect, useState } from 'react'
import AdminLoginPage from './AdminLoginPage'
import AdminWorkspace from './AdminWorkspace'
import WorkspacePage from '../projects/WorkspacePage'
import { handleApiResponse } from '../../utils/apiError'
import { API_BASE } from '../../config/api'

interface AdminAccount {
  admin_id: number
  username: string
  email: string
}

interface SelectedUser {
  user_id: number
  username: string
  email: string
}

export default function AdminPortal() {
  const [admin, setAdmin] = useState<AdminAccount | null>(null)
  const [checkingSession, setCheckingSession] = useState(true)
  const [selectedUser, setSelectedUser] = useState<SelectedUser | null>(null)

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
        // API unavailable or no valid admin session.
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

    await handleApiResponse(response, 'Admin login failed.')

    const verifyResponse = await fetch(`${API_BASE}/admin/auth/me`, {
      credentials: 'include',
    })

    const verifyResult = await handleApiResponse<{ admin?: AdminAccount }>(
      verifyResponse,
      'Admin session verification failed.'
    )

    if (!verifyResult.admin) {
      throw new Error('Admin session verification failed.')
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

    setSelectedUser(null)
    setAdmin(null)
  }

  if (checkingSession) {
    return <main className="admin-login-page">Checking admin session...</main>
  }

  if (!admin) {
    return <AdminLoginPage onLogin={handleLogin} />
  }
  
  if (selectedUser) {
  return (
    <WorkspacePage
      userEmail={selectedUser.email}
      onLogout={async () => setSelectedUser(null)}
      adminMode={true}
      selectedUserId={selectedUser.user_id}
      onBack={() => setSelectedUser(null)}
    />
  )
}

  return (
    <AdminWorkspace
      adminUsername={admin.username}
      adminEmail={admin.email}
      onLogout={handleLogout}
      onOpenWorkspace={(user) => setSelectedUser(user)}
    />
  )
}
