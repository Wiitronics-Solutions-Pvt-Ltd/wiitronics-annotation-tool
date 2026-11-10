import { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  RefreshCw,
  ShieldCheck,
  Users,
  LogOut,
  Trash2,
  X,
  Check,
} from 'lucide-react'
import './Admin.css'
import AdminProjectPage from './AdminProjectPage'

const API_BASE = 'http://localhost:8000'

interface AdminUser {
  user_id: number
  username: string
  email: string
  created_at: string | null
  last_login: string | null
  is_active: boolean
  active: boolean
}

interface AdminStats {
  total_users: number
  enabled_users: number
  active_users: number
}

interface AdminWorkspaceProps {
  adminUsername: string
  adminEmail: string
  onLogout: () => Promise<void>
  onOpenWorkspace: (user: AdminUser) => void
}

function formatDate(value: string | null) {
  if (!value) return 'Never'

  const date = new Date(value.endsWith('Z') ? value : `${value}Z`)

  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString()
}

export default function AdminWorkspace({
  adminUsername,
  adminEmail,
  onLogout,
  onOpenWorkspace,
}: AdminWorkspaceProps) {
  const [users, setUsers] = useState<AdminUser[]>([])
  const [stats, setStats] = useState<AdminStats>({
    total_users: 0,
    enabled_users: 0,
    active_users: 0,
  })
  const [search, setSearch] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [logoutError, setLogoutError] = useState('')
  const [deleteError, setDeleteError] = useState('')
  const [deletingUserId, setDeletingUserId] = useState<number | null>(null)
  const [confirmDeleteUser, setConfirmDeleteUser] = useState<AdminUser | null>(null)
  const [showAdminProjects, setShowAdminProjects] = useState(false)

  const loadDashboard = useCallback(async () => {
    try {
      const [usersResponse, statsResponse] = await Promise.all([
        fetch(`${API_BASE}/admin/users`, {
          credentials: 'include',
        }),
        fetch(`${API_BASE}/admin/stats`, {
          credentials: 'include',
        }),
      ])

      if (usersResponse.status === 401 || statsResponse.status === 401) {
        throw new Error('Your admin session has expired. Please sign in again.')
      }

      if (!usersResponse.ok || !statsResponse.ok) {
        throw new Error('Unable to load admin dashboard data.')
      }

      const usersResult = await usersResponse.json()
      const statsResult = await statsResponse.json()

      setUsers(Array.isArray(usersResult.users) ? usersResult.users : [])
      setStats(statsResult)
      setError('')
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Unable to load dashboard.',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadDashboard()

    const intervalId = window.setInterval(() => {
      void loadDashboard()
    }, 10_000)

    return () => window.clearInterval(intervalId)
  }, [loadDashboard])

  const filteredUsers = users.filter((user) => {
    const query = search.trim().toLowerCase()
    return (
      user.username.toLowerCase().includes(query) ||
      user.email.toLowerCase().includes(query)
    )
  })

  async function handleLogout() {
    setLogoutError('')
    try {
      await onLogout()
    } catch (err) {
      setLogoutError(
        err instanceof Error ? err.message : 'Unable to log out.',
      )
    }
  }

  async function deleteUser(user: AdminUser) {
    setDeleteError('')
    setDeletingUserId(user.user_id)

    try {
      // This route must be implemented and admin-protected in the backend.
      const response = await fetch(
        `${API_BASE}/admin/users/${user.user_id}`,
        {
          method: 'DELETE',
          credentials: 'include',
        },
      )
      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(
          result.detail ||
            (response.status === 405
              ? 'The backend does not allow DELETE /admin/users/{user_id} yet.'
              : 'Unable to delete this user.'),
        )
      }

      setUsers((current) =>
        current.filter((item) => item.user_id !== user.user_id),
      )
      setConfirmDeleteUser(null)
      await loadDashboard()
    } catch (err) {
      setDeleteError(
        err instanceof Error ? err.message : 'Unable to delete this user.',
      )
    } finally {
      setDeletingUserId(null)
    }
  }

  if (showAdminProjects) {
    return (
      <AdminProjectPage onBack={() => setShowAdminProjects(false)} />
    )
  }

  return (
    <main className="admin-workspace-page">
      <header className="admin-topbar">
        <div className="admin-topbar-brand">
          <ShieldCheck size={30} />
          <div>
            WIITRONICS
            <small>ADMINISTRATION PORTAL</small>
          </div>
        </div>

        <div className="admin-topbar-actions">
          <span>{adminUsername}</span>
          <button
            type="button"
            onClick={() => void loadDashboard()}
            title="Refresh data"
          >
            <RefreshCw size={16} />
          </button>
          <button type="button" onClick={() => void handleLogout()}>
            <LogOut size={16} /> Logout
          </button>
        </div>
      </header>

      <section className="admin-content">
        <div className="admin-page-heading">
          <div>
            <h1>Admin dashboard</h1>
            <p>Monitor registered users and current session activity.</p>
          </div>
          <div className="admin-page-heading-actions">
            <button
              type="button"
              className="primary-button"
              style={{ backgroundColor: "#17365d", color: "#ffffff", border: "1px solid #17365d" }}
              onClick={() => setShowAdminProjects(true)}
            >
              Manage Admin Projects
            </button>
            <span className="admin-status active">
              <span className="admin-status-dot" />
              Auto-refresh every 10 seconds
            </span>
          </div>
        </div>

        <div className="admin-stats-grid">
          <article className="admin-stat-card">
            <Users size={22} />
            <span>Total registered users</span>
            <strong>{stats.total_users}</strong>
          </article>

          <article className="admin-stat-card">
            <ShieldCheck size={22} />
            <span>Enabled accounts</span>
            <strong>{stats.enabled_users}</strong>
          </article>

          <article className="admin-stat-card">
            <Activity size={22} />
            <span>Users with active sessions</span>
            <strong>{stats.active_users}</strong>
          </article>
        </div>

        <section className="admin-user-panel">
          <div className="admin-user-panel-header">
            <h2>Registered users</h2>
            <input
              className="admin-search"
              type="search"
              placeholder="Search username or email..."
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          </div>

          {logoutError && (
            <p className="admin-feedback" role="alert">{logoutError}</p>
          )}
          {error && (
            <p className="admin-feedback" role="alert">{error}</p>
          )}
          {deleteError && (
            <p className="admin-feedback" role="alert">{deleteError}</p>
          )}

          {confirmDeleteUser && (
            <section className="admin-delete-confirm" aria-live="polite">
              <div>
                <strong>Delete user “{confirmDeleteUser.username}”?</strong>
                <p>
                  This permanently removes this user account and may remove
                  related database records. This cannot be undone.
                </p>
              </div>
              <div className="admin-delete-confirm-actions">
                <button
                  type="button"
                  className="admin-cancel-delete"
                  onClick={() => {
                    setConfirmDeleteUser(null)
                    setDeleteError('')
                  }}
                  disabled={deletingUserId !== null}
                >
                  <X size={16} /> Cancel
                </button>
                <button
                  type="button"
                  className="admin-confirm-delete"
                  onClick={() => void deleteUser(confirmDeleteUser)}
                  disabled={deletingUserId !== null}
                >
                  <Check size={16} />
                  {deletingUserId === confirmDeleteUser.user_id
                    ? 'Deleting...'
                    : 'Confirm delete'}
                </button>
              </div>
            </section>
          )}

          {loading ? (
            <p className="admin-feedback">Loading users...</p>
          ) : (
            <div className="admin-table-scroll">
              <table className="admin-users-table">
                <thead>
                  <tr>
                    <th>User</th>
                    <th>Email</th>
                    <th>Registered</th>
                    <th>Last login</th>
                    <th>Account</th>
                    <th>Session status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredUsers.map((user) => (
                    <tr key={user.user_id}>
                      <td>
                        <span className="admin-user-name">
                          {user.username}
                        </span>
                        <br />
                        <small>ID: {user.user_id}</small>
                      </td>
                      <td>{user.email}</td>
                      <td>{formatDate(user.created_at)}</td>
                      <td>{formatDate(user.last_login)}</td>
                      <td>
                        <span
                          className={`admin-status ${
                            user.is_active ? 'active' : 'inactive'
                          }`}
                        >
                          {user.is_active ? 'Enabled' : 'Disabled'}
                        </span>
                      </td>
                      <td>
                        <span
                          className={`admin-status ${
                            user.active ? 'active' : 'inactive'
                          }`}
                        >
                          <span className="admin-status-dot" />
                          {user.active ? 'Active' : 'Inactive'}
                        </span>
                      </td>
                      <td className="admin-user-actions">
                        <button
                          type="button"
                          className="admin-open-workspace-button"
                          onClick={() => onOpenWorkspace(user)}
                        >
                          Open Workspace
                        </button>

                        <button
                          type="button"
                          className="admin-delete-user-button"
                          onClick={() => {
                            setDeleteError('')
                            setConfirmDeleteUser(user)
                          }}
                          disabled={deletingUserId !== null}
                          aria-label={`Delete user ${user.username}`}
                        >
                          <Trash2 size={15} />
                          Delete
                        </button>
                      </td>
                    </tr>
                  ))}

                  {filteredUsers.length === 0 && (
                    <tr>
                      <td colSpan={7}>
                        {error
                          ? 'User data is currently unavailable.'
                          : 'No matching users found.'}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </section>
    </main>
  )
}
