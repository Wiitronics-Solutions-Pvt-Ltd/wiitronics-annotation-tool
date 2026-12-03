import { useEffect, useState } from 'react'
import LoginPage from './pages/auth/LoginPage'
import ForgotPasswordPage from './pages/auth/ForgotPasswordPage'
import WorkspacePage from './pages/projects/WorkspacePage'
import LaunchPage from './pages/launch/LaunchPage'
import ModelTestingPage from './pages/model_test/ModelTestingPage'
import AdminPortal from './pages/admin/AdminPortal'
import { handleApiResponse } from './utils/apiError'
import './styles/Workspace.css'
import { API_BASE } from './config/api'
type AuthView = 'launch' | 'login' | 'forgot-password' | 'workspace' | 'model-test'


interface AuthUser {
  user_id: number
  username: string
  email: string
}

export default function App() {
  const [view, setView] = useState<AuthView>('launch')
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

    await handleApiResponse(response, 'Invalid username/email or password.')

    const meResponse = await fetch(`${API_BASE}/auth/me`, {
      method: 'GET',
      credentials: 'include',
    })
    const meResult = await handleApiResponse<{ user?: AuthUser }>(
      meResponse,
      'Login succeeded, but your session could not be verified.'
    )

    if (!meResult.user) {
      throw new Error('Login succeeded, but user account details could not be retrieved.')
    }

    const user: AuthUser = meResult.user
    setUserEmail(user.email)
    setView('workspace')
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
    setView('launch')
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

  if (view === 'model-test') {
    return <ModelTestingPage onBack={() => setView('launch')} />
  }

  if (view === 'forgot-password') {
    return (
      <ForgotPasswordPage
        onBackToLogin={() => setView('login')}
      />
    )
  }

  if (view === 'login') {
    return (
      <LoginPage
        onLogin={handleLogin}
        onForgotPassword={() => setView('forgot-password')}
        onBack={() => setView('launch')}
      />
    )
  }

  return (
    <LaunchPage
      onNavigate={(target) => {
        if (target === 'admin') {
          window.location.href = '/admin'
        } else {
          setView(target)
        }
      }}
    />
  )
}
