import { ArrowRight, Cpu, FolderKanban, Moon, ShieldCheck, Sun } from 'lucide-react'
import { WiitronicsLogo } from '../../components/common/WiitronicsLogo'
import { useAppTheme } from '../../utils/theme'
import './LaunchPage.css'

interface LaunchPageProps {
  onNavigate: (target: 'login' | 'model-test' | 'admin') => void
}

export default function LaunchPage({ onNavigate }: LaunchPageProps) {
  const [theme, , toggleTheme] = useAppTheme()

  return (
    <div className="launch-page">
      <header className="launch-header">
        <WiitronicsLogo size="md" />
        <button
          type="button"
          className="launch-theme-btn"
          onClick={toggleTheme}
          aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
        >
          {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          <span>{theme === 'dark' ? 'Light mode' : 'Dark mode'}</span>
        </button>
      </header>

      <main className="launch-main">
        <div className="launch-brand-heading">
          <WiitronicsLogo size="lg" />
          <h1 className="launch-brand-title">ANNOTATION TOOL</h1>
        </div>

        <section className="launch-grid" aria-label="Portals">
          <button
            type="button"
            className="launch-card"
            onClick={() => onNavigate('login')}
          >
            <div className="launch-card-icon">
              <FolderKanban size={24} />
            </div>
            <div className="launch-card-body">
              <h2 className="launch-card-title">User Annotation Portal</h2>
              <p className="launch-card-desc">
                Label image datasets with bounding boxes, polygons, and AI assist.
              </p>
            </div>
            <span className="launch-card-arrow" aria-hidden="true">
              <ArrowRight size={18} />
            </span>
          </button>

          <button
            type="button"
            className="launch-card"
            onClick={() => onNavigate('admin')}
          >
            <div className="launch-card-icon">
              <ShieldCheck size={24} />
            </div>
            <div className="launch-card-body">
              <h2 className="launch-card-title">Admin Portal</h2>
              <p className="launch-card-desc">
                Manage user accounts, project datasets, and annotator assignments.
              </p>
            </div>
            <span className="launch-card-arrow" aria-hidden="true">
              <ArrowRight size={18} />
            </span>
          </button>

          <button
            type="button"
            className="launch-card"
            onClick={() => onNavigate('model-test')}
          >
            <div className="launch-card-icon">
              <Cpu size={24} />
            </div>
            <div className="launch-card-body">
              <h2 className="launch-card-title">Testing Model</h2>
              <p className="launch-card-desc">
                Inspect, convert, test, and compare computer vision models.
              </p>
            </div>
            <span className="launch-card-arrow" aria-hidden="true">
              <ArrowRight size={18} />
            </span>
          </button>
        </section>
      </main>
    </div>
  )
}

export { LaunchPage }
