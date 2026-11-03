import { useEffect, useState } from 'react'
import LoginPage from './pages/auth/LoginPage'
import RegisterPage from './pages/auth/RegisterPage'
import WorkspacePage from './pages/projects/WorkspacePage'
import './styles/Workspace.css'
import AdminPortal from './pages/admin/AdminPortal'

type AuthView = 'login' | 'register' | 'workspace'
const API_BASE = 'http://localhost:8000'

interface AuthUser {
  user_id: number
  username: string
  email: string
}

export default function App() {
  const [view, setView] = useState<AuthView>('login')
  const [userEmail, setUserEmail] = useState('')

  useEffect(() => {
    if (view !== 'workspace') return

    let closeSent = false

    const handlePageHide = () => {
      if (closeSent) return
      closeSent = true

      // Best effort only: browsers may not deliver requests during shutdown.
      // Same session is revoked server-side, including for other open tabs.
      void fetch(`${API_BASE}/auth/tab-close`, {
        method: 'POST',
        credentials: 'include',
        keepalive: true,
      }).catch(() => {
        // The request can fail while the browser is closing.
      })
    }

    window.addEventListener('pagehide', handlePageHide)

    return () => {
      window.removeEventListener('pagehide', handlePageHide)
    }
  }, [view])

  if (window.location.pathname.startsWith('/admin')) {
    return <AdminPortal />
  }

  async function handleLogin(
    identifier: string,
    password: string,
  ): Promise<void> {
    const response = await fetch(`${API_BASE}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({ identifier, password }),
    })

    const result = await response.json().catch(() => ({}))

    if (!response.ok) {
      throw new Error(result.detail || 'Invalid username/email or password.')
    }

    const meResponse = await fetch(`${API_BASE}/auth/me`, {
      method: 'GET',
      credentials: 'include',
    })
    const meResult = await meResponse.json().catch(() => ({}))

    if (!meResponse.ok || !meResult.user) {
      throw new Error('Login succeeded, but your session could not be verified.')
    }

    const user: AuthUser = meResult.user
    setUserEmail(user.email)
    setView('workspace')
  }

  async function handleRegister(
    username: string,
    email: string,
    password: string,
  ): Promise<void> {
    const response = await fetch(`${API_BASE}/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, email, password }),
    })

    const result = await response.json().catch(() => ({}))

    if (!response.ok) {
      throw new Error(result.detail || 'Registration failed.')
    }

    setUserEmail('')
    setView('login')
  }

  async function handleLogout(): Promise<void> {
    const response = await fetch(`${API_BASE}/auth/logout`, {
      method: 'POST',
      credentials: 'include',
    })

    if (!response.ok) {
      throw new Error('Logout failed. Please try again.')
    }

    setUserEmail('')
    setView('login')
  }

  if (view === 'workspace') {
    return (
      <WorkspacePage
        userEmail={userEmail}
        onLogout={async () => {
          try {
            await handleLogout()
          } catch (error) {
            console.error('Logout failed:', error)
            throw error
          }
        }}
      />
    )
  }

  if (view === 'register') {
    return (
      <RegisterPage
        onRegister={handleRegister}
        onLogin={() => setView('login')}
      />
    )
  }

  return (
    <LoginPage
      onLogin={handleLogin}
      onRegister={() => setView('register')}
    />
  )
}
