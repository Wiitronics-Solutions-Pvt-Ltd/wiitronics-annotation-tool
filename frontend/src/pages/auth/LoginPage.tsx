import { useState, type FormEvent } from 'react'
import { ArrowLeft, ArrowRight, Eye, EyeOff, LockKeyhole, Mail, ShieldCheck } from 'lucide-react'
import { formatApiErrorMessage } from '../../utils/apiError'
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

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')

    if (!email.trim() || !password) {
      setError('Please enter your username/email and password.')
      return
    }

    try {
      await onLogin(email.trim(), password)
    } catch (error) {
      setError(formatApiErrorMessage(error, 'Login failed. Please try again.'))
    }
  }

  return (
    <main className="auth-page">
      <section className="auth-brand-panel">
        <a
          className="auth-brand"
          href="/"
          onClick={(event) => {
            event.preventDefault()
            onBack?.()
          }}
          title={onBack ? 'Return to Launch Page' : undefined}
          style={{ cursor: onBack ? 'pointer' : 'default' }}
        >
          <span className="brand-symbol">W</span>
          <span>WIITRONICS</span>
        </a>

        <div className="brand-content">
          <span className="eyebrow">IMAGE ANNOTATION WORKSPACE</span>
          <h1>Turn visual data into meaningful intelligence.</h1>
          <p>
            A collaborative workspace to organize datasets, annotate images,
            and manage your computer vision projects.
          </p>

          <div className="brand-feature">
            <span className="feature-icon"><ShieldCheck size={20} /></span>
            <div>
              <strong>Your work, organized</strong>
              <span>Keep your projects and annotations in one workspace.</span>
            </div>
          </div>

          <div className="brand-feature">
            <span className="feature-icon"><LockKeyhole size={20} /></span>
            <div>
              <strong>Built for collaboration</strong>
              <span>Designed for teams working with image datasets.</span>
            </div>
          </div>
        </div>

        <p className="brand-copyright">© {new Date().getFullYear()} Wiitronics Solutions</p>
      </section>

      <section className="auth-form-panel">
        <div className="auth-form-container">
          {onBack && (
            <button
              type="button"
              onClick={onBack}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '6px',
                background: 'transparent',
                border: 'none',
                color: 'var(--accent, #635bdb)',
                fontSize: '13px',
                fontWeight: 600,
                cursor: 'pointer',
                marginBottom: '18px',
                padding: 0,
              }}
            >
              <ArrowLeft size={16} /> Back to Launch Portal
            </button>
          )}

          <div className="mobile-brand">
            <span className="brand-symbol">W</span>
            <span>WIITRONICS</span>
          </div>

          <div className="auth-heading">
            <span className="eyebrow">WELCOME BACK</span>
            <h2>Sign in to your workspace</h2>
            <p>Enter your credentials to continue to your projects.</p>
          </div>

          <form className="auth-form" onSubmit={handleSubmit}>
            <div className="form-field">
              <label htmlFor="login-email">Email address</label>
              <div className="input-wrap">
                <Mail size={18} aria-hidden="true" />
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
              <div className="field-label-row">
                <label htmlFor="login-password">Password</label>
              </div>
              <div className="input-wrap">
                <LockKeyhole size={18} aria-hidden="true" />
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
                  {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
            </div>

            {error && <p className="form-error" role="alert">{error}</p>}

            <button className="auth-submit" type="submit">
              Sign in <ArrowRight size={18} />
            </button>
          </form>

          {onForgotPassword && (
            <p className="auth-switch">
              Forgot or need to change password?{' '}
              <button type="button" onClick={onForgotPassword}>Change password</button>
            </p>
          )}

          <div className="auth-security">
            <LockKeyhole size={15} />
            <span>Your workspace is designed for secure access.</span>
          </div>
        </div>
      </section>
    </main>
  )
}
