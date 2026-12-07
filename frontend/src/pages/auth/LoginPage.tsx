import { useState, type FormEvent } from 'react'
import { ArrowLeft, ArrowRight, Eye, EyeOff, LockKeyhole, Mail, Moon, Sun } from 'lucide-react'
import { WiitronicsLogo } from '../../components/common/WiitronicsLogo'
import { formatApiErrorMessage } from '../../utils/apiError'
import { useAppTheme } from '../../utils/theme'
import './AuthPage.css'

type LoginPageProps = {
  onLogin: (email: string, password: string) => void
  onForgotPassword?: () => void
  onBack?: () => void
}

export default function LoginPage({ onLogin, onForgotPassword, onBack }: LoginPageProps) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [error, setError] = useState('')
  const [theme, , toggleTheme] = useAppTheme()

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')

    if (!email.trim() || !password) {
      setError('Please enter your email and password.')
      return
    }

    try {
      await onLogin(email.trim(), password)
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Login failed. Please try again.'))
    }
  }

  return (
    <main className="auth-page">
      <header className="auth-topbar">
        <a
          href="/"
          onClick={(event) => {
            if (!onBack) return
            event.preventDefault()
            onBack()
          }}
          style={{ textDecoration: 'none' }}
          title="Home"
        >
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
          {onBack && (
            <button type="button" className="auth-back-btn" onClick={onBack}>
              <ArrowLeft size={15} /> Back to Portal
            </button>
          )}

          <div className="auth-heading">
            <h2>Sign in</h2>
            <p>Access your Wiitronics annotation workspace</p>
          </div>

          <form className="auth-form" onSubmit={handleSubmit}>
            <div className="form-field">
              <label htmlFor="login-email">Email address</label>
              <div className="input-wrap">
                <Mail size={17} aria-hidden="true" />
                <input
                  id="login-email"
                  type="email"
                  placeholder="you@company.com"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  autoComplete="email"
                  required
                />
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="login-password">Password</label>
              <div className="input-wrap">
                <LockKeyhole size={17} aria-hidden="true" />
                <input
                  id="login-password"
                  type={showPassword ? 'text' : 'password'}
                  placeholder="Enter your password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  autoComplete="current-password"
                  required
                />
                <button
                  className="password-toggle"
                  type="button"
                  onClick={() => setShowPassword((visible) => !visible)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
                </button>
              </div>
            </div>

            {error && <p className="form-error" role="alert">{error}</p>}

            <button className="auth-submit" type="submit">
              Sign in <ArrowRight size={17} />
            </button>
          </form>

          {onForgotPassword && (
            <p className="auth-switch">
              Forgot password?{' '}
              <button type="button" onClick={onForgotPassword}>Reset password</button>
            </p>
          )}
        </section>
      </div>
    </main>
  )
}
