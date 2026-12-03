
import { useState, type FormEvent } from 'react'
import { ShieldCheck, Eye, EyeOff, LockKeyhole, UserRound } from 'lucide-react'
import { formatApiErrorMessage } from '../../utils/apiError'
import './Admin.css'

interface AdminLoginPageProps {
  onLogin: (username: string, password: string) => Promise<void>
}

export default function AdminLoginPage({ onLogin }: AdminLoginPageProps) {
  const [username, setUsername] = useState('wiitronics')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    setLoading(true)

    try {
      await onLogin(username.trim(), password)
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Admin login failed.'))
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="admin-login-page">
      <section className="admin-login-card">
        <div className="admin-logo">
          <ShieldCheck size={32} />
        </div>

        <p className="admin-eyebrow">WIITRONICS · ADMINISTRATION</p>
        <h1>Admin sign in</h1>
        <p className="admin-subtitle">
          Sign in to manage users and monitor workspace activity.
        </p>

        <form className="admin-login-form" onSubmit={handleSubmit}>
          <label htmlFor="admin-username">Admin username</label>
          <div className="admin-input-wrap">
            <UserRound size={18} />
            <input
              id="admin-username"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              autoComplete="username"
              required
            />
          </div>

          <label htmlFor="admin-password">Password</label>
          <div className="admin-input-wrap">
            <LockKeyhole size={18} />
            <input
              id="admin-password"
              type={showPassword ? 'text' : 'password'}
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete="current-password"
              required
            />
            <button
              type="button"
              className="admin-password-toggle"
              onClick={() => setShowPassword((current) => !current)}
              aria-label={showPassword ? 'Hide password' : 'Show password'}
            >
              {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
            </button>
          </div>

          {error && <p className="admin-error" role="alert">{error}</p>}

          <button className="admin-primary-button" disabled={loading}>
            {loading ? 'Signing in…' : 'Sign in securely'}
          </button>
        </form>

        <p className="admin-security-note">
          <LockKeyhole size={14} />
          Restricted to authorized administrators
        </p>
      </section>
    </main>
  )
}
