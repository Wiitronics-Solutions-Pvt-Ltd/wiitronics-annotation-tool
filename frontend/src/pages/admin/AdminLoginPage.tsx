import { useState, type FormEvent } from 'react'
import { ArrowLeft, ArrowRight, Eye, EyeOff, LockKeyhole, Moon, Sun, UserRound } from 'lucide-react'
import { WiitronicsLogo } from '../../components/common/WiitronicsLogo'
import { formatApiErrorMessage } from '../../utils/apiError'
import { useAppTheme } from '../../utils/theme'
import '../auth/AuthPage.css'

interface AdminLoginPageProps {
  onLogin: (username: string, password: string) => Promise<void>
}

export default function AdminLoginPage({ onLogin }: AdminLoginPageProps) {
  const [username, setUsername] = useState('wiitronics')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [theme, , toggleTheme] = useAppTheme()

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
    <main className="auth-page">
      <header className="auth-topbar">
        <a href="/" style={{ textDecoration: 'none' }} title="Home">
          <WiitronicsLogo size="md" />
        </a>
        <button
          type="button"
          className="auth-theme-btn"
          onClick={toggleTheme}
          aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
        >
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          <span>{theme === 'dark' ? 'Light mode' : 'Dark mode'}</span>
        </button>
      </header>

      <div className="auth-main">
        <section className="auth-card">
          <a href="/" className="auth-back-btn" style={{ textDecoration: 'none' }}>
            <ArrowLeft size={15} /> Back to Portal
          </a>

          <div className="auth-heading">
            <h1>Admin sign in</h1>
            <p>Access the Wiitronics administration workspace</p>
          </div>

          <form className="auth-form" onSubmit={handleSubmit}>
            <div className="form-field">
              <label htmlFor="admin-username">Username</label>
              <div className="input-wrap">
                <UserRound size={17} aria-hidden="true" />
                <input
                  id="admin-username"
                  value={username}
                  onChange={(event) => setUsername(event.target.value)}
                  autoComplete="username"
                  required
                />
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="admin-password">Password</label>
              <div className="input-wrap">
                <LockKeyhole size={17} aria-hidden="true" />
                <input
                  id="admin-password"
                  type={showPassword ? 'text' : 'password'}
                  placeholder="Enter admin password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  autoComplete="current-password"
                  required
                />
                <button
                  type="button"
                  className="password-toggle"
                  onClick={() => setShowPassword((current) => !current)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
                </button>
              </div>
            </div>

            {error && <p className="form-error" role="alert">{error}</p>}

            <button className="auth-submit" type="submit" disabled={loading}>
              {loading ? 'Signing in...' : 'Sign in'} <ArrowRight size={17} />
            </button>
          </form>
        </section>
      </div>
    </main>
  )
}
