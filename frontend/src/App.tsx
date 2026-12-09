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

const VIEW_STORAGE_KEY = 'wiitronics-auth-view'

function getStoredView(): AuthView {
  try {
    const saved = sessionStorage.getItem(VIEW_STORAGE_KEY)
    if (
      saved === 'launch' ||
      saved === 'login' ||
      saved === 'forgot-password' ||
      saved === 'workspace' ||
      saved === 'model-test'
    ) {
      return saved
    }
  } catch (err) {
    console.warn('Could not read saved auth view:', err)
  }
  return 'launch'
}

function saveStoredView(view: AuthView): void {
  try {
    sessionStorage.setItem(VIEW_STORAGE_KEY, view)
  } catch (err) {
    console.warn('Could not save auth view:', err)
  }
}

export default function App() {
  const isAdminRoute = window.location.pathname.startsWith('/admin')
  const [view, setView] = useState<AuthView>(getStoredView)
  const [userEmail, setUserEmail] = useState('')
  const [checkingSession, setCheckingSession] = useState(!isAdminRoute)

  useEffect(() => {
    saveStoredView(view)
  }, [view])

  useEffect(() => {
    if (isAdminRoute) return
    let cancelled = false

    async function restoreUserSession() {
      try {
        const response = await fetch(`${API_BASE}/auth/me`, {
          method: 'GET',
          credentials: 'include',
        })
        if (response.ok) {
          const result = (await response.json()) as { user?: AuthUser }
          if (!cancelled && result.user) {
            setUserEmail(result.user.email)
            setView((current) =>
              current === 'model-test' ? 'model-test' : 'workspace',
            )
            return
          }
        }
        if (!cancelled) {
          setUserEmail('')
          setView((current) =>
            current === 'workspace' ? 'login' : current,
          )
        }
      } catch {
        if (!cancelled) {
          setUserEmail('')
          setView((current) =>
            current === 'workspace' ? 'login' : current,
          )
        }
      } finally {
        if (!cancelled) {
          setCheckingSession(false)
        }
      }
    }

    void restoreUserSession()

    return () => {
      cancelled = true
    }
  }, [isAdminRoute])

  if (isAdminRoute) {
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
      'Login succeeded, but your session could not be verified.',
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
    try {
      sessionStorage.removeItem('wiitronics-ws-page')
      sessionStorage.removeItem('wiitronics-ws-project-id')
    } catch (err) {
      console.warn('Could not clear workspace session state:', err)
    }
    setView('launch')
  }

  if (checkingSession) {
    return (
      <main
        style={{
          minHeight: '100vh',
          display: 'grid',
          placeItems: 'center',
          background: 'var(--bg-page)',
          color: 'var(--text-secondary)',
          fontSize: 14,
          fontWeight: 600,
        }}
      >
        Restoring workspace session...
      </main>
    )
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
    return <ForgotPasswordPage onBackToLogin={() => setView('login')} />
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
        } else if (target === 'login' && userEmail) {
          setView('workspace')
        } else {
          setView(target)
        }
      }}
    />
  )
}
