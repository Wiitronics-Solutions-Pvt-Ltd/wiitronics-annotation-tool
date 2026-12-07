import {
  Activity,
  ChevronLeft,
  ChevronRight,
  FolderKanban,
  Home,
  Image,
  LogOut,
  Settings,
  Users,
} from 'lucide-react'
import { WiitronicsLogo } from '../common/WiitronicsLogo'
import ThemeToggle from './ThemeToggle'

export type WorkspacePageName =
  | 'home'
  | 'projects'
  | 'assets'
  | 'settings'

type AppSidebarProps = {
  activePage: WorkspacePageName
  onNavigate: (page: WorkspacePageName) => void
  theme: 'light' | 'dark'
  onToggleTheme: () => void
  userEmail: string
  onLogout: () => void
  collapsed: boolean
  onToggleCollapsed: () => void
  adminMode?: boolean
}

const navigation = [
  { id: 'home', label: 'Overview', icon: Home },
  { id: 'projects', label: 'Projects', icon: FolderKanban },
  { id: 'assets', label: 'Asset Library', icon: Image },
  { id: 'settings', label: 'Settings', icon: Settings },
] as const

export default function AppSidebar({
  activePage,
  onNavigate,
  theme,
  onToggleTheme,
  userEmail,
  onLogout,
  collapsed,
  onToggleCollapsed,
  adminMode = false,
}: AppSidebarProps) {
  const initials = userEmail
    .split('@')[0]
    .slice(0, 2)
    .toUpperCase()

  const visibleNavigation = navigation.filter(({ id }) =>
    adminMode ? id === 'projects' : true,
  )

  return (
    <aside className={`app-sidebar ${collapsed ? 'sidebar-collapsed' : ''}`}>
      <div className="sidebar-brand">
        {!collapsed ? (
          <WiitronicsLogo size="sm" subtitle="Annotation Studio" />
        ) : (
          <div className="brand-mark" aria-label="Wiitronics">
            <span style={{ fontWeight: 900, fontSize: 13, letterSpacing: '0.02em' }}>WII</span>
          </div>
        )}

        <button
          className="sidebar-collapse"
          type="button"
          onClick={onToggleCollapsed}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <ChevronRight size={17} /> : <ChevronLeft size={17} />}
        </button>
      </div>

      {!collapsed && (
        <div className="sidebar-section-label">
          {adminMode ? 'ADMIN REVIEW' : 'WORKSPACE'}
        </div>
      )}

      <nav className="sidebar-nav" aria-label="Workspace navigation">
        {visibleNavigation.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            className={`sidebar-nav-item ${activePage === id ? 'active' : ''}`}
            onClick={() => onNavigate(id)}
            title={collapsed ? label : undefined}
          >
            <Icon size={19} />
            {!collapsed && <span>{label}</span>}
            {id === 'projects' && !collapsed && (
              <span className="nav-item-arrow">›</span>
            )}
          </button>
        ))}
      </nav>

      {!adminMode && !collapsed && (
        <div className="sidebar-team-card">
          <div className="team-card-icon">
            <Users size={18} />
          </div>
          <div>
            <strong>Team workspace</strong>
            <span>Collaborate on datasets</span>
          </div>
        </div>
      )}

      <div className="sidebar-bottom">
        {!collapsed && (
          <div className="sidebar-status">
            <span className="status-dot" />
            <span>{adminMode ? 'Read-only review' : 'Workspace ready'}</span>
            <Activity size={15} />
          </div>
        )}

        <ThemeToggle theme={theme} onToggle={onToggleTheme} />

        <div className="sidebar-user">
          <div className="user-avatar">{initials || 'U'}</div>
          {!collapsed && (
            <div className="sidebar-user-info">
              <strong>{userEmail.split('@')[0]}</strong>
              <span>{userEmail}</span>
            </div>
          )}
          <button
            className="logout-button"
            type="button"
            onClick={onLogout}
            aria-label="Log out"
            title="Log out"
          >
            <LogOut size={17} />
          </button>
        </div>
      </div>
    </aside>
  )
}
