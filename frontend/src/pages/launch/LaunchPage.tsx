import {
  ArrowRight,
  CheckCircle2,
  Cpu,
  PencilRuler,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import './LaunchPage.css'

interface LaunchPageProps {
  onNavigate: (view: 'login' | 'model-test' | 'admin') => void
}

export default function LaunchPage({ onNavigate }: LaunchPageProps) {
  return (
    <div className="launch-container">
      {/* BACKGROUND GLOW ACCENTS */}
      <div className="launch-glow launch-glow-1" />
      <div className="launch-glow launch-glow-2" />

      {/* HEADER */}
      <header className="launch-header">
        <div className="launch-logo">
          <div className="launch-logo-badge">W</div>
          <div>
            <strong>WIITRONICS</strong>
            <span>Computer Vision & Annotation Suite</span>
          </div>
        </div>

        <div className="launch-header-actions">
          <span className="launch-status-pill">
            <span className="launch-dot" />
            System Online · YOLO Ready
          </span>
          <button
            type="button"
            className="launch-signin-btn"
            onClick={() => onNavigate('login')}
          >
            Sign In
          </button>
        </div>
      </header>

      {/* HERO SECTION */}
      <section className="launch-hero">
        <div className="launch-hero-pill">
          <Sparkles size={14} className="launch-sparkle-icon" />
          <span>Intelligent Dataset Annotation & Model Verification</span>
        </div>

        <h1 className="launch-hero-title">
          Turn Raw Visual Data Into <br />
          <span className="launch-gradient-text">Production-Ready AI Models</span>
        </h1>

        <p className="launch-hero-desc">
          Choose a module below to annotate high-precision computer vision datasets,
          batch test custom YOLO weights on images and ZIP archives, or govern annotations.
        </p>
      </section>

      {/* 3 CORE CONTAINERS / MODULES */}
      <section className="launch-grid">
        {/* CONTAINER 1: Annotation Workspace */}
        <div
          className="launch-card launch-card-primary"
          onClick={() => onNavigate('login')}
          role="button"
          tabIndex={0}
          onKeyDown={e => e.key === 'Enter' && onNavigate('login')}
        >
          <div className="launch-card-badge">Module 01 · Workspace</div>

          <div className="launch-card-icon-wrap icon-blue">
            <PencilRuler size={26} />
          </div>

          <h2 className="launch-card-title">Annotation Studio</h2>
          <p className="launch-card-desc">
            Sign in to label images with bounding boxes, polygons, and freehand tools.
            Equipped with AI number-plate auto-detect and Google Drive syncing.
          </p>

          <ul className="launch-card-features">
            <li>
              <CheckCircle2 size={15} />
              <span>Rectangle, Polygon, and Freehand tools</span>
            </li>
            <li>
              <CheckCircle2 size={15} />
              <span>Integrated AI Auto-Plate Assistant</span>
            </li>
            <li>
              <CheckCircle2 size={15} />
              <span>Instant YOLO format label exports</span>
            </li>
          </ul>

          <div className="launch-card-footer">
            <button
              type="button"
              className="launch-card-btn btn-blue"
              onClick={e => {
                e.stopPropagation()
                onNavigate('login')
              }}
            >
              <span>Launch Studio</span>
              <ArrowRight size={16} />
            </button>
          </div>
        </div>

        {/* CONTAINER 2: Model Testing / Raw Model Check */}
        <div
          className="launch-card launch-card-featured"
          onClick={() => onNavigate('model-test')}
          role="button"
          tabIndex={0}
          onKeyDown={e => e.key === 'Enter' && onNavigate('model-test')}
        >
          <div className="launch-card-badge badge-green">Module 02 · Testing</div>

          <div className="launch-card-icon-wrap icon-green">
            <Cpu size={26} />
          </div>

          <h2 className="launch-card-title">Raw Model Testing</h2>
          <p className="launch-card-desc">
            Upload custom <code>best.pt</code> weights and run batch inference across
            multiple images, folders, or ZIP archives with instant label exports.
          </p>

          <ul className="launch-card-features">
            <li>
              <CheckCircle2 size={15} />
              <span>Custom <code>best.pt</code> or default system model</span>
            </li>
            <li>
              <CheckCircle2 size={15} />
              <span>Multi-image, ZIP archive, & folder uploads</span>
            </li>
            <li>
              <CheckCircle2 size={15} />
              <span>Download labels only or images + labels</span>
            </li>
          </ul>

          <div className="launch-card-footer">
            <button
              type="button"
              className="launch-card-btn btn-green"
              onClick={e => {
                e.stopPropagation()
                onNavigate('model-test')
              }}
            >
              <span>Test Models Now</span>
              <ArrowRight size={16} />
            </button>
          </div>
        </div>

        {/* CONTAINER 3: Admin Review & Governance */}
        <div
          className="launch-card"
          onClick={() => onNavigate('admin')}
          role="button"
          tabIndex={0}
          onKeyDown={e => e.key === 'Enter' && onNavigate('admin')}
        >
          <div className="launch-card-badge">Module 03 · Governance</div>

          <div className="launch-card-icon-wrap icon-purple">
            <ShieldCheck size={26} />
          </div>

          <h2 className="launch-card-title">Admin Review Portal</h2>
          <p className="launch-card-desc">
            Inspect team annotation submissions, approve quality checks, and export
            audited datasets for computer vision training pipelines.
          </p>

          <ul className="launch-card-features">
            <li>
              <CheckCircle2 size={15} />
              <span>Review user and team assignments</span>
            </li>
            <li>
              <CheckCircle2 size={15} />
              <span>In-place annotation editing and approval</span>
            </li>
            <li>
              <CheckCircle2 size={15} />
              <span>Dataset analytics and completion progress</span>
            </li>
          </ul>

          <div className="launch-card-footer">
            <button
              type="button"
              className="launch-card-btn btn-purple"
              onClick={e => {
                e.stopPropagation()
                onNavigate('admin')
              }}
            >
              <span>Admin Access</span>
              <ArrowRight size={16} />
            </button>
          </div>
        </div>
      </section>

      {/* FOOTER */}
      <footer className="launch-footer">
        <div>
          <b>Wiitronics Annotation Platform</b> · Empowering Computer Vision Teams
        </div>
        <span>© {new Date().getFullYear()} Wiitronics Solutions. All rights reserved.</span>
      </footer>
    </div>
  )
}
