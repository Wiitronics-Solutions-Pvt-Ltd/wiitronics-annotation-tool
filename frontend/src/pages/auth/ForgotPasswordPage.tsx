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
  ShieldCheck,
} from 'lucide-react'
import { formatApiErrorMessage, handleApiResponse } from '../../utils/apiError'
import { API_BASE } from '../../config/api'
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

  // Step 1: Send OTP to Email
  async function handleSendOtp(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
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

      setInfoMessage(`A 6-digit verification code has been sent to ${email.trim()}.`)
      setStep('otp')
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Failed to send OTP. Please try again.'))
    } finally {
      setLoading(false)
    }
  }

  // Step 2: Verify OTP
  async function handleVerifyOtp(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')

    const cleanOtp = otp.trim()
    if (cleanOtp.length !== 6) {
      setError('Please enter the full 6-digit verification code.')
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
        'Invalid or expired verification code.'
      )

      setResetToken(data.reset_token)
      setStep('new-password')
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Verification failed.'))
    } finally {
      setLoading(false)
    }
  }

  // Step 3: Reset Password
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
      {/* BRAND PANEL */}
      <section className="auth-brand-panel">
        <div className="auth-brand">
          <span className="brand-symbol">W</span>
          <span>WIITRONICS</span>
        </div>

        <div className="brand-content">
          <span className="eyebrow">PASSWORD SECURITY & RECOVERY</span>
          <h1>Protecting your workspace and datasets.</h1>
          <p>
            Easily reset your credentials using email-verified one-time passwords
            (OTP). Only authorized annotators and team members have access.
          </p>

          <div className="brand-feature">
            <span className="feature-icon"><KeyRound size={20} /></span>
            <div>
              <strong>Secure OTP Verification</strong>
              <span>Time-sensitive 6-digit codes delivered directly to your email.</span>
            </div>
          </div>

          <div className="brand-feature">
            <span className="feature-icon"><ShieldCheck size={20} /></span>
            <div>
              <strong>Instant Revocation</strong>
              <span>Active sessions are safely terminated upon password updates.</span>
            </div>
          </div>
        </div>

        <p className="brand-copyright">© {new Date().getFullYear()} Wiitronics Solutions</p>
      </section>

      {/* FORM PANEL */}
      <section className="auth-form-panel">
        <div className="auth-form-container">
          <button
            type="button"
            onClick={onBackToLogin}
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
            <ArrowLeft size={16} /> Back to Sign In
          </button>

          <div className="mobile-brand">
            <span className="brand-symbol">W</span>
            <span>WIITRONICS</span>
          </div>

          {/* STEP 1: ENTER EMAIL */}
          {step === 'email' && (
            <>
              <div className="auth-heading">
                <span className="eyebrow">PASSWORD RECOVERY</span>
                <h2>Reset your password</h2>
                <p>Enter the email address registered with your workspace account.</p>
              </div>

              <form className="auth-form" onSubmit={handleSendOtp}>
                <div className="form-field">
                  <label htmlFor="reset-email">Email address</label>
                  <div className="input-wrap">
                    <Mail size={18} aria-hidden="true" />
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
                  {loading ? 'Sending Code...' : 'Send Verification Code'} <ArrowRight size={18} />
                </button>
              </form>
            </>
          )}

          {/* STEP 2: ENTER OTP */}
          {step === 'otp' && (
            <>
              <div className="auth-heading">
                <span className="eyebrow">STEP 2 OF 3</span>
                <h2>Enter verification code</h2>
                <p>
                  We sent a 6-digit OTP to <strong>{email}</strong>. It expires in 10 minutes.
                </p>
              </div>

              {infoMessage && (
                <div style={{
                  padding: '10px 14px',
                  background: '#f0fdf4',
                  border: '1px solid #bbf7d0',
                  borderRadius: '8px',
                  color: '#15803d',
                  fontSize: '12px',
                  marginBottom: '16px',
                }}>
                  {infoMessage}
                </div>
              )}

              <form className="auth-form" onSubmit={handleVerifyOtp}>
                <div className="form-field">
                  <label htmlFor="reset-otp">6-Digit Verification Code</label>
                  <div className="input-wrap">
                    <KeyRound size={18} aria-hidden="true" />
                    <input
                      id="reset-otp"
                      type="text"
                      maxLength={6}
                      placeholder="e.g. 123456"
                      value={otp}
                      onChange={(e) => setOtp(e.target.value.replace(/\D/g, ''))}
                      style={{ letterSpacing: '4px', fontSize: '18px', fontWeight: 700 }}
                      required
                      autoFocus
                    />
                  </div>
                </div>

                {error && <p className="form-error" role="alert">{error}</p>}

                <button className="auth-submit" type="submit" disabled={loading}>
                  {loading ? 'Verifying Code...' : 'Verify Code'} <ArrowRight size={18} />
                </button>

                <p style={{ textAlign: 'center', fontSize: '12px', color: '#64748b', marginTop: '12px' }}>
                  Didn't receive code?{' '}
                  <button
                    type="button"
                    onClick={(e) => void handleSendOtp(e as any)}
                    style={{ background: 'none', border: 'none', color: '#635bdb', fontWeight: 600, cursor: 'pointer' }}
                  >
                    Resend OTP
                  </button>
                </p>
              </form>
            </>
          )}

          {/* STEP 3: SET NEW PASSWORD */}
          {step === 'new-password' && (
            <>
              <div className="auth-heading">
                <span className="eyebrow">STEP 3 OF 3</span>
                <h2>Create new password</h2>
                <p>Choose a strong password with at least 8 characters.</p>
              </div>

              <form className="auth-form" onSubmit={handleResetPassword}>
                <div className="form-field">
                  <label htmlFor="new-password">New password</label>
                  <div className="input-wrap">
                    <LockKeyhole size={18} aria-hidden="true" />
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
                      onClick={() => setShowPassword(v => !v)}
                      aria-label={showPassword ? 'Hide password' : 'Show password'}
                    >
                      {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                    </button>
                  </div>
                </div>

                <div className="form-field">
                  <label htmlFor="confirm-password">Confirm new password</label>
                  <div className="input-wrap">
                    <LockKeyhole size={18} aria-hidden="true" />
                    <input
                      id="confirm-password"
                      type={showPassword ? 'text' : 'password'}
                      placeholder="Re-enter your new password"
                      value={confirmPassword}
                      onChange={(e) => setConfirmPassword(e.target.value)}
                      required
                    />
                  </div>
                </div>

                {error && <p className="form-error" role="alert">{error}</p>}

                <button className="auth-submit" type="submit" disabled={loading}>
                  {loading ? 'Updating Password...' : 'Save & Update Password'} <ArrowRight size={18} />
                </button>
              </form>
            </>
          )}

          {/* STEP 4: SUCCESS */}
          {step === 'success' && (
            <div style={{ textAlign: 'center', padding: '16px 0' }}>
              <div style={{
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                width: '64px',
                height: '64px',
                borderRadius: '50%',
                background: '#ecfdf5',
                color: '#10b981',
                marginBottom: '16px',
              }}>
                <CheckCircle2 size={36} />
              </div>

              <h2 style={{ fontSize: '22px', fontWeight: 700, margin: '0 0 8px', color: '#1e293b' }}>
                Password Updated!
              </h2>

              <p style={{ color: '#64748b', fontSize: '13px', lineHeight: 1.5, marginBottom: '24px' }}>
                Your password has been changed successfully. You can now sign in with your new credentials.
              </p>

              <button
                type="button"
                className="auth-submit"
                onClick={onBackToLogin}
                style={{ width: '100%' }}
              >
                Sign In Now <ArrowRight size={18} />
              </button>
            </div>
          )}

          {step !== 'success' && (
            <p className="auth-switch" style={{ marginTop: '20px' }}>
              Remembered your password?{' '}
              <button type="button" onClick={onBackToLogin}>Sign in</button>
            </p>
          )}
        </div>
      </section>
    </main>
  )
}
