
import { useState, type FormEvent } from 'react'
import {
  ArrowRight,
  Eye,
  EyeOff,
  LockKeyhole,
  Mail,
  UserRound,
} from 'lucide-react'
import './AuthPage.css'

interface RegisterPageProps {
  onRegister: (
    username: string,
    email: string,
    password: string,
  ) => Promise<void>
  onLogin: () => void
}

export default function RegisterPage({
  onRegister,
  onLogin,
}: RegisterPageProps) {
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [error, setError] = useState('')
  const [isSubmitting, setIsSubmitting] = useState(false)

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')

    const username = name.trim()

    if (!/^[a-zA-Z0-9_.-]{3,50}$/.test(username)) {
      setError(
        'Username must be 3–50 characters and contain only letters, numbers, _, . or -.',
      )
      return
    }

    if (!email.trim()) {
      setError('Please enter your email address.')
      return
    }

    if (password.length < 8 || password.length > 128) {
      setError('Your password must contain 8–128 characters.')
      return
    }

    if (password !== confirmPassword) {
      setError('Your passwords do not match.')
      return
    }

    setIsSubmitting(true)

    try {
      await onRegister(username, email.trim(), password)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Registration failed. Please try again.',
      )
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <main className="auth-page">
      <section className="auth-brand-panel">
        <a
          className="auth-brand"
          href="/"
          onClick={(event) => event.preventDefault()}
        >
          <span className="brand-symbol">W</span>
          <span>WIITRONICS</span>
        </a>

        <div className="brand-content">
          <span className="eyebrow">YOUR WORKSPACE STARTS HERE</span>
          <h1>Build, organize, and annotate with confidence.</h1>
          <p>
            Create your workspace account and bring your image annotation
            projects together in one place.
          </p>

          <div className="brand-highlight">
            <span className="highlight-dot" />
            <span>One workspace for your annotation journey.</span>
          </div>
        </div>

        <p className="brand-copyright">
          © {new Date().getFullYear()} Wiitronics
        </p>
      </section>

      <section className="auth-form-panel">
        <div className="auth-form-container">
          <div className="mobile-brand">
            <span className="brand-symbol">W</span>
            <span>WIITRONICS</span>
          </div>

          <div className="auth-heading">
            <span className="eyebrow">GET STARTED</span>
            <h2>Create your account</h2>
            <p>Fill in your details to join the annotation workspace.</p>
          </div>

          <form className="auth-form" onSubmit={handleSubmit}>
            <div className="form-field">
              <label htmlFor="register-name">Username</label>
              <div className="input-wrap">
                <UserRound size={18} aria-hidden="true" />
                <input
                  id="register-name"
                  type="text"
                  placeholder="Choose a username"
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  autoComplete="username"
                  minLength={3}
                  maxLength={50}
                  pattern="[a-zA-Z0-9_.-]{3,50}"
                  title="Use 3–50 letters, numbers, underscores, periods, or hyphens."
                  required
                />
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="register-email">Email address</label>
              <div className="input-wrap">
                <Mail size={18} aria-hidden="true" />
                <input
                  id="register-email"
                  type="email"
                  placeholder="you@company.com"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  autoComplete="email"
                  maxLength={254}
                  required
                />
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="register-password">Password</label>
              <div className="input-wrap">
                <LockKeyhole size={18} aria-hidden="true" />
                <input
                  id="register-password"
                  type={showPassword ? 'text' : 'password'}
                  placeholder="At least 8 characters"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  autoComplete="new-password"
                  minLength={8}
                  maxLength={128}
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

            <div className="form-field">
              <label htmlFor="register-confirm-password">
                Confirm password
              </label>
              <div className="input-wrap">
                <LockKeyhole size={18} aria-hidden="true" />
                <input
                  id="register-confirm-password"
                  type="password"
                  placeholder="Re-enter your password"
                  value={confirmPassword}
                  onChange={(event) => setConfirmPassword(event.target.value)}
                  autoComplete="new-password"
                  minLength={8}
                  maxLength={128}
                  required
                />
              </div>
            </div>

            {error && (
              <p className="form-error" role="alert">
                {error}
              </p>
            )}

            <button
              className="auth-submit"
              type="submit"
              disabled={isSubmitting}
            >
              {isSubmitting ? 'Creating account...' : 'Create account'}
              {!isSubmitting && <ArrowRight size={18} />}
            </button>
          </form>

          <p className="auth-switch">
            Already have an account?{' '}
            <button type="button" onClick={onLogin}>
              Sign in
            </button>
          </p>

          <p className="register-note">
            New accounts are assigned the annotator role by the application.
          </p>
        </div>
      </section>
    </main>
  )
}
