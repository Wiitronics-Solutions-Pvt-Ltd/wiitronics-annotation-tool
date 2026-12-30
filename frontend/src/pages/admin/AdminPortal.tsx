import { useEffect, useState } from 'react'
import AdminSidebar, { type AdminPageName } from '../../components/layout/AdminSidebar'
import { API_BASE } from '../../config/api'
import { handleApiResponse } from '../../utils/apiError'
import { useAppTheme } from '../../utils/theme'
import '../../styles/Workspace.css'
import AdminLoginPage from './AdminLoginPage'
import AdminProjectPage from './AdminProjectPage'
import AdminTrainingPage from './AdminTrainingPage'
import AdminWorkspace from './AdminWorkspace'
import WorkspacePage from '../projects/WorkspacePage'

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

const ADMIN_SELECTED_USER_KEY = 'wiitronics-admin-selected-user'
const ADMIN_VIEW_KEY = 'wiitronics-admin-view'
const ADMIN_SHARE_PROJECT_KEY = 'wiitronics-admin-share-project-id'

function getInitialAdminPage(): AdminPageName {
  try {
    const saved = sessionStorage.getItem(ADMIN_VIEW_KEY)
    if (
      saved === 'projects' ||
      saved === 'create-project' ||
      saved === 'dashboard' ||
      saved === 'training'
    ) {
      return saved
    }
  } catch (err) {
    console.warn('Could not read saved admin view:', err)
  }
  return 'dashboard'
}

export default function AdminPortal() {
  const [theme, , toggleTheme] = useAppTheme()
  const [admin, setAdmin] = useState<AdminAccount | null>(null)
  const [checkingSession, setCheckingSession] = useState(true)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [adminPage, setAdminPage] = useState<AdminPageName>(getInitialAdminPage)
  const [selectedUser, setSelectedUser] = useState<SelectedUser | null>(() => {
    try {
      const saved = sessionStorage.getItem(ADMIN_SELECTED_USER_KEY)
      if (!saved) return null
      const parsed = JSON.parse(saved) as SelectedUser
      return parsed && typeof parsed.user_id === 'number' ? parsed : null
    } catch {
      return null
    }
  })

  useEffect(() => {
    try {
      sessionStorage.setItem(ADMIN_VIEW_KEY, adminPage)
    } catch (err) {
      console.warn('Could not save admin view:', err)
    }
  }, [adminPage])

  useEffect(() => {
    try {
      if (selectedUser) {
        sessionStorage.setItem(ADMIN_SELECTED_USER_KEY, JSON.stringify(selectedUser))
      } else {
        sessionStorage.removeItem(ADMIN_SELECTED_USER_KEY)
      }
    } catch (err) {
      console.warn('Could not persist selected user:', err)
    }
  }, [selectedUser])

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
      } catch (err) {
        console.warn('Admin session check failed:', err)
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
      'Admin session verification failed.',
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

    try {
      sessionStorage.removeItem(ADMIN_SELECTED_USER_KEY)
      sessionStorage.removeItem(ADMIN_VIEW_KEY)
      sessionStorage.removeItem(ADMIN_SHARE_PROJECT_KEY)
    } catch (err) {
      console.warn('Could not clear admin session storage:', err)
    }
    setSelectedUser(null)
    setAdminPage('dashboard')
    setAdmin(null)
  }

  function handleSessionExpired() {
    setSelectedUser(null)
    setAdmin(null)
  }

  function handleSidebarNavigate(page: AdminPageName) {
    setSelectedUser(null)
    if (page !== 'projects') {
      try {
        sessionStorage.removeItem(ADMIN_SHARE_PROJECT_KEY)
      } catch (err) {
        console.warn('Could not clear share project selection:', err)
      }
    }
    setAdminPage(page)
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
        Restoring admin session...
      </main>
    )
  }

  if (!admin) {
    return <AdminLoginPage onLogin={handleLogin} />
  }

  return (
    <div className={`workspace-shell ${theme}`}>
      <AdminSidebar
        activePage={adminPage}
        onNavigate={handleSidebarNavigate}
        theme={theme}
        onToggleTheme={toggleTheme}
        adminUsername={admin.username}
        adminEmail={admin.email}
        onLogout={handleLogout}
        collapsed={sidebarCollapsed}
        onToggleCollapsed={() => setSidebarCollapsed((c) => !c)}
      />

      {selectedUser ? (
        <WorkspacePage
          key={selectedUser.user_id}
          userEmail={selectedUser.email}
          onLogout={async () => setSelectedUser(null)}
          adminMode={true}
          selectedUserId={selectedUser.user_id}
          onBack={() => setSelectedUser(null)}
          hideSidebar={true}
        />
      ) : (
        <div className="workspace-main">
          {adminPage === 'dashboard' ? (
            <AdminWorkspace
              onOpenWorkspace={(user) => setSelectedUser(user)}
              onOpenProjects={() => handleSidebarNavigate('projects')}
              onSessionExpired={handleSessionExpired}
            />
          ) : adminPage === 'training' ? (
            <AdminTrainingPage
              onBack={() => handleSidebarNavigate('dashboard')}
              onSessionExpired={handleSessionExpired}
            />
          ) : (
            <AdminProjectPage
              mode={adminPage === 'create-project' ? 'create' : 'list'}
              onModeChange={(nextMode) =>
                handleSidebarNavigate(nextMode === 'create' ? 'create-project' : 'projects')
              }
              onBack={() => handleSidebarNavigate('dashboard')}
              onSessionExpired={handleSessionExpired}
            />
          )}
        </div>
      )}
    </div>
  )
}
