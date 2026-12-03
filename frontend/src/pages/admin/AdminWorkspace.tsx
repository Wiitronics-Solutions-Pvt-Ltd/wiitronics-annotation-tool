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
  Plus,
  Eye,
  EyeOff,
  Lock,
  Mail,
  User,
} from 'lucide-react'
import './Admin.css'
import AdminProjectPage from './AdminProjectPage'
import { formatApiErrorMessage } from '../../utils/apiError'
import { API_BASE } from '../../config/api'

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

  // Create User Modal State
  const [showCreateModal, setShowCreateModal] = useState(false)
  const [createUsername, setCreateUsername] = useState('')
  const [createEmail, setCreateEmail] = useState('')
  const [createPassword, setCreatePassword] = useState('')
  const [createConfirmPassword, setCreateConfirmPassword] = useState('')
  const [createShowPassword, setCreateShowPassword] = useState(false)
  const [createSubmitting, setCreateSubmitting] = useState(false)
  const [createError, setCreateError] = useState('')
  const [createSuccess, setCreateSuccess] = useState('')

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
      setError(formatApiErrorMessage(err, 'Unable to load dashboard.'))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadDashboard()

    const interval = window.setInterval(() => {
      void loadDashboard()
    }, 10000)

    return () => {
      window.clearInterval(interval)
    }
  }, [loadDashboard])

  async function handleLogoutClick() {
    setLogoutError('')

    try {
      await onLogout()
    } catch (err) {
      setLogoutError(formatApiErrorMessage(err, 'Could not log out.'))
    }
  }

  async function deleteUser(user: AdminUser) {
    setDeleteError('')
    setDeletingUserId(user.user_id)

    try {
      const response = await fetch(`${API_BASE}/admin/users/${user.user_id}`, {
        method: 'DELETE',
        credentials: 'include',
      })

      if (response.status === 401) {
        throw new Error('Your admin session has expired. Please sign in again.')
      }

      if (!response.ok) {
        const result = await response.json().catch(() => ({}))
        throw new Error(result.detail || 'Could not delete user account.')
      }

      setConfirmDeleteUser(null)
      await loadDashboard()
    } catch (err) {
      setDeleteError(formatApiErrorMessage(err, 'Could not delete user account.'))
    } finally {
      setDeletingUserId(null)
    }
  }

  // Handle Admin User Creation
  async function handleCreateUser(e: React.FormEvent) {
    e.preventDefault()
    setCreateError('')
    setCreateSuccess('')

    if (!createUsername.trim() || !createEmail.trim() || !createPassword) {
      setCreateError('All fields are required.')
      return
    }

    if (createPassword.length < 8) {
      setCreateError('Password must be at least 8 characters long.')
      return
    }

    if (createPassword !== createConfirmPassword) {
      setCreateError('Passwords do not match.')
      return
    }

    setCreateSubmitting(true)

    try {
      const res = await fetch(`${API_BASE}/admin/users`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'include',
        body: JSON.stringify({
          username: createUsername.trim(),
          email: createEmail.trim().toLowerCase(),
          password: createPassword,
        }),
      })

      const data = await res.json().catch(() => ({}))

      if (!res.ok) {
        throw new Error(data.detail || 'Could not create user account.')
      }

      setCreateSuccess(`Account for “${createUsername.trim()}” created successfully!`)
      setShowCreateModal(false)
      setCreateUsername('')
      setCreateEmail('')
      setCreatePassword('')
      setCreateConfirmPassword('')
      await loadDashboard()
    } catch (err) {
      setCreateError(formatApiErrorMessage(err, 'Failed to create user account.'))
    } finally {
      setCreateSubmitting(false)
    }
  }

  const filteredUsers = users.filter((user) => {
    const term = search.trim().toLowerCase()
    if (!term) return true

    return (
      user.username.toLowerCase().includes(term) ||
      user.email.toLowerCase().includes(term)
    )
  })

  if (showAdminProjects) {
    return (
      <AdminProjectPage
        onBack={() => setShowAdminProjects(false)}
      />
    )
  }

  return (
    <main className="admin-workspace-page">
      <header className="admin-topbar">
        <div className="admin-brand">
          <span className="admin-symbol">
            <ShieldCheck size={20} />
          </span>
          <div>
            <strong>WIITRONICS</strong>
            <span>ADMINISTRATION PORTAL</span>
          </div>
        </div>

        <div className="admin-topbar-actions">
          <span className="admin-identity" title={adminEmail}>{adminUsername}</span>

          <button
            type="button"
            className="admin-icon-button"
            onClick={() => void loadDashboard()}
            title="Refresh dashboard"
          >
            <RefreshCw size={18} />
          </button>

          <button
            type="button"
            className="admin-logout-button"
            onClick={() => void handleLogoutClick()}
          >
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

          <div style={{ display: 'flex', gap: '10px', alignItems: 'center' }}>
            <button
              type="button"
              className="admin-manage-projects-btn"
              onClick={() => setShowAdminProjects(true)}
            >
              Manage Admin Projects
            </button>

            <span className="admin-pill">
              <span className="admin-status-dot" /> Auto-refresh every 10 seconds
            </span>
          </div>
        </div>

        {createSuccess && (
          <div className="admin-success-banner" role="status">
            <span>✓ {createSuccess}</span>
            <button
              type="button"
              onClick={() => setCreateSuccess('')}
              className="admin-banner-close"
              title="Dismiss"
            >
              ✕
            </button>
          </div>
        )}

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
            <div className="admin-user-panel-title-wrap">
              <h2>Registered users</h2>
              <button
                type="button"
                className="admin-add-user-btn"
                onClick={() => {
                  setShowCreateModal(true)
                  setCreateError('')
                }}
                title="Create a new user account"
              >
                <Plus size={16} />
                <span>Create Account</span>
              </button>
            </div>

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

      {/* CREATE USER MODAL */}
      {showCreateModal && (
        <div
          className="admin-modal-overlay"
          onClick={() => !createSubmitting && setShowCreateModal(false)}
        >
          <div
            className="admin-modal-card"
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-modal="true"
            aria-labelledby="modal-title"
          >
            <div className="admin-modal-header">
              <div>
                <h3 id="modal-title">Create User Account</h3>
                <p>Register a new annotator account in the workspace database.</p>
              </div>
              <button
                type="button"
                className="admin-modal-close"
                onClick={() => !createSubmitting && setShowCreateModal(false)}
                disabled={createSubmitting}
                aria-label="Close dialog"
              >
                <X size={20} />
              </button>
            </div>

            <form className="admin-modal-form" onSubmit={handleCreateUser}>
              <div className="admin-modal-field">
                <label htmlFor="modal-username">Username</label>
                <div className="admin-modal-input-wrap">
                  <User size={16} />
                  <input
                    id="modal-username"
                    type="text"
                    placeholder="e.g. alex_kumar"
                    value={createUsername}
                    onChange={(e) => setCreateUsername(e.target.value)}
                    required
                    autoFocus
                  />
                </div>
              </div>

              <div className="admin-modal-field">
                <label htmlFor="modal-email">Email address</label>
                <div className="admin-modal-input-wrap">
                  <Mail size={16} />
                  <input
                    id="modal-email"
                    type="email"
                    placeholder="alex@company.com"
                    value={createEmail}
                    onChange={(e) => setCreateEmail(e.target.value)}
                    required
                  />
                </div>
              </div>

              <div className="admin-modal-field">
                <label htmlFor="modal-password">Password</label>
                <div className="admin-modal-input-wrap">
                  <Lock size={16} />
                  <input
                    id="modal-password"
                    type={createShowPassword ? 'text' : 'password'}
                    placeholder="At least 8 characters"
                    value={createPassword}
                    onChange={(e) => setCreatePassword(e.target.value)}
                    required
                  />
                  <button
                    type="button"
                    className="admin-password-toggle"
                    onClick={() => setCreateShowPassword((v) => !v)}
                    aria-label={createShowPassword ? 'Hide password' : 'Show password'}
                  >
                    {createShowPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>

              <div className="admin-modal-field">
                <label htmlFor="modal-confirm-password">Confirm password</label>
                <div className="admin-modal-input-wrap">
                  <Lock size={16} />
                  <input
                    id="modal-confirm-password"
                    type={createShowPassword ? 'text' : 'password'}
                    placeholder="Re-enter password"
                    value={createConfirmPassword}
                    onChange={(e) => setCreateConfirmPassword(e.target.value)}
                    required
                  />
                </div>
              </div>

              {createError && <p className="admin-modal-error">{createError}</p>}

              <div className="admin-modal-actions">
                <button
                  type="button"
                  className="admin-modal-cancel"
                  onClick={() => setShowCreateModal(false)}
                  disabled={createSubmitting}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="admin-modal-submit"
                  disabled={createSubmitting}
                >
                  {createSubmitting ? 'Creating Account...' : 'Create Account'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </main>
  )
}
