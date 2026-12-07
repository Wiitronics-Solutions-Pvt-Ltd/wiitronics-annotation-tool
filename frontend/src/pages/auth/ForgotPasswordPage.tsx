import { useState, type FormEvent } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  LockKeyhole,
  Mail,
  Moon,
  Sun,
} from 'lucide-react'
import { WiitronicsLogo } from '../../components/common/WiitronicsLogo'
import { formatApiErrorMessage, handleApiResponse } from '../../utils/apiError'
import { API_BASE } from '../../config/api'
import { useAppTheme } from '../../utils/theme'
import './AuthPage.css'

interface ForgotPasswordPageProps {
  onBackToLogin: () => void
}

type Step = 'email' | 'otp' | 'new-password' | 'success'

export default function ForgotPasswordPage({ onBackToLogin }: ForgotPasswordPageProps) {
  const [step, setStep] = useState<Step>('email')
  const [email, setEmail] = useState('')
  const [otp, setOtp] = useState('')
  const [resetToken, setResetToken] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [infoMessage, setInfoMessage] = useState('')
  const [theme, , toggleTheme] = useAppTheme()

  async function sendOtpRequest() {
    setError('')
    setInfoMessage('')

    if (!email.trim()) {
      setError('Please enter your registered email address.')
      return
    }

    setLoading(true)
    try {
      const res = await fetch(`${API_BASE}/auth/forgot-password/send-otp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: email.trim().toLowerCase() }),
      })
      await handleApiResponse(res, 'Could not send verification code.')
      setInfoMessage(`Verification code sent to ${email.trim()}.`)
      setStep('otp')
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Failed to send OTP. Please try again.'))
    } finally {
      setLoading(false)
    }
  }

  async function handleSendOtp(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    await sendOtpRequest()
  }

  async function handleVerifyOtp(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')

    const cleanOtp = otp.trim()
    if (cleanOtp.length !== 6) {
      setError('Please enter the 6-digit verification code.')
      return
    }

    setLoading(true)
    try {
      const res = await fetch(`${API_BASE}/auth/forgot-password/verify-otp`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email: email.trim().toLowerCase(),
          otp_code: cleanOtp,
        }),
      })
      const data = await handleApiResponse<{ reset_token: string }>(
        res,
        'Invalid or expired verification code.',
      )
      setResetToken(data.reset_token)
      setStep('new-password')
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Verification failed.'))
    } finally {
      setLoading(false)
    }
  }

  async function handleResetPassword(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')

    if (newPassword.length < 8) {
      setError('Password must be at least 8 characters long.')
      return
    }

    if (newPassword !== confirmPassword) {
      setError('Passwords do not match.')
      return
    }

    setLoading(true)
    try {
      const res = await fetch(`${API_BASE}/auth/forgot-password/reset`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email: email.trim().toLowerCase(),
          reset_token: resetToken,
          new_password: newPassword,
        }),
      })
      await handleApiResponse(res, 'Failed to update password.')
      setStep('success')
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Failed to reset password.'))
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="auth-page">
      <header className="auth-topbar">
        <WiitronicsLogo size="md" />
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
          <button type="button" className="auth-back-btn" onClick={onBackToLogin}>
            <ArrowLeft size={15} /> Back to Sign In
          </button>

          {step === 'email' && (
            <>
              <div className="auth-heading">
                <h2>Reset password</h2>
                <p>Enter your registered email address to receive an OTP</p>
              </div>

              <form className="auth-form" onSubmit={handleSendOtp}>
                <div className="form-field">
                  <label htmlFor="reset-email">Email address</label>
                  <div className="input-wrap">
                    <Mail size={17} aria-hidden="true" />
                    <input
                      id="reset-email"
                      type="email"
                      placeholder="you@company.com"
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      autoComplete="email"
                      required
                      autoFocus
                    />
                  </div>
                </div>

                {error && <p className="form-error" role="alert">{error}</p>}

                <button className="auth-submit" type="submit" disabled={loading}>
                  {loading ? 'Sending Code...' : 'Send Code'} <ArrowRight size={17} />
                </button>
              </form>
            </>
          )}

          {step === 'otp' && (
            <>
              <div className="auth-heading">
                <h2>Verify code</h2>
                <p>Enter the 6-digit OTP sent to {email}</p>
              </div>

              {infoMessage && <p className="form-info">{infoMessage}</p>}

              <form className="auth-form" onSubmit={handleVerifyOtp}>
                <div className="form-field">
                  <label htmlFor="reset-otp">Verification code</label>
                  <div className="input-wrap">
                    <KeyRound size={17} aria-hidden="true" />
                    <input
                      id="reset-otp"
                      type="text"
                      maxLength={6}
                      placeholder="123456"
                      value={otp}
                      onChange={(e) => setOtp(e.target.value.replace(/\D/g, ''))}
                      style={{ letterSpacing: '4px', fontSize: '17px', fontWeight: 700 }}
                      required
                      autoFocus
                    />
                  </div>
                </div>

                {error && <p className="form-error" role="alert">{error}</p>}

                <button className="auth-submit" type="submit" disabled={loading}>
                  {loading ? 'Verifying...' : 'Verify Code'} <ArrowRight size={17} />
                </button>

                <p className="auth-switch">
                  Didn&apos;t receive a code?{' '}
                  <button type="button" onClick={() => void sendOtpRequest()} disabled={loading}>
                    Resend OTP
                  </button>
                </p>
              </form>
            </>
          )}

          {step === 'new-password' && (
            <>
              <div className="auth-heading">
                <h2>Create new password</h2>
                <p>Use at least 8 characters</p>
              </div>

              <form className="auth-form" onSubmit={handleResetPassword}>
                <div className="form-field">
                  <label htmlFor="new-password">New password</label>
                  <div className="input-wrap">
                    <LockKeyhole size={17} aria-hidden="true" />
                    <input
                      id="new-password"
                      type={showPassword ? 'text' : 'password'}
                      placeholder="At least 8 characters"
                      value={newPassword}
                      onChange={(e) => setNewPassword(e.target.value)}
                      required
                      autoFocus
                    />
                    <button
                      className="password-toggle"
                      type="button"
                      onClick={() => setShowPassword((v) => !v)}
                      aria-label={showPassword ? 'Hide password' : 'Show password'}
                    >
                      {showPassword ? <EyeOff size={17} /> : <Eye size={17} />}
                    </button>
                  </div>
                </div>

                <div className="form-field">
                  <label htmlFor="confirm-password">Confirm password</label>
                  <div className="input-wrap">
                    <LockKeyhole size={17} aria-hidden="true" />
                    <input
                      id="confirm-password"
                      type={showPassword ? 'text' : 'password'}
                      placeholder="Re-enter password"
                      value={confirmPassword}
                      onChange={(e) => setConfirmPassword(e.target.value)}
                      required
                    />
                  </div>
                </div>

                {error && <p className="form-error" role="alert">{error}</p>}

                <button className="auth-submit" type="submit" disabled={loading}>
                  {loading ? 'Updating...' : 'Update Password'} <ArrowRight size={17} />
                </button>
              </form>
            </>
          )}

          {step === 'success' && (
            <div style={{ textAlign: 'center', padding: '12px 0' }}>
              <div
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  width: 56,
                  height: 56,
                  borderRadius: '50%',
                  background: 'var(--brand-soft)',
                  color: 'var(--brand-cyan)',
                  marginBottom: 14,
                }}
              >
                <CheckCircle2 size={30} />
              </div>

              <h2 style={{ fontSize: 22, fontWeight: 800, marginBottom: 8 }}>Password updated</h2>
              <p style={{ color: 'var(--text-secondary)', fontSize: 13.5, marginBottom: 22 }}>
                Sign in using your new password.
              </p>

              <button type="button" className="auth-submit" onClick={onBackToLogin}>
                Sign in <ArrowRight size={17} />
              </button>
            </div>
          )}

          {step !== 'success' && (
            <p className="auth-switch">
              Remembered your password?{' '}
              <button type="button" onClick={onBackToLogin}>Sign in</button>
            </p>
          )}
        </section>
      </div>
    </main>
  )
}
