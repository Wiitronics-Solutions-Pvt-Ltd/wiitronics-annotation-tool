import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FolderKanban,
  FolderPlus,
  LayoutDashboard,
  LogOut,
} from 'lucide-react'
import { WiitronicsLogo } from '../common/WiitronicsLogo'
import ThemeToggle from './ThemeToggle'

export type AdminPageName = 'dashboard' | 'projects' | 'create-project' | 'training'

type AdminSidebarProps = {
  activePage: AdminPageName
  onNavigate: (page: AdminPageName) => void
  theme: 'light' | 'dark'
  onToggleTheme: () => void
  adminUsername: string
  adminEmail: string
  onLogout: () => void | Promise<void>
  collapsed: boolean
  onToggleCollapsed: () => void
}

const adminNavigation = [
  { id: 'dashboard', label: 'Admin Dashboard', icon: LayoutDashboard },
  { id: 'projects', label: 'Manage Projects', icon: FolderKanban },
  { id: 'create-project', label: 'Create Project', icon: FolderPlus },
  { id: 'training', label: 'Training', icon: Cpu },
] as const

export default function AdminSidebar({
  activePage,
  onNavigate,
  theme,
  onToggleTheme,
  adminUsername,
  adminEmail,
  onLogout,
  collapsed,
  onToggleCollapsed,
}: AdminSidebarProps) {
  const initials = (adminUsername || adminEmail || 'AD')
    .slice(0, 2)
    .toUpperCase()

  return (
    <aside className={`app-sidebar ${collapsed ? 'sidebar-collapsed' : ''}`}>
      <div className="sidebar-brand">
        {!collapsed ? (
          <WiitronicsLogo size="sm" subtitle="Admin Portal" />
        ) : (
          <div className="brand-mark" aria-label="Wiitronics Admin">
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
        <div className="sidebar-section-label">ADMINISTRATION</div>
      )}

      <nav className="sidebar-nav" aria-label="Admin navigation">
        {adminNavigation.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            className={`sidebar-nav-item ${activePage === id ? 'active' : ''}`}
            onClick={() => onNavigate(id)}
            title={collapsed ? label : undefined}
          >
            <Icon size={19} />
            {!collapsed && <span>{label}</span>}
          </button>
        ))}
      </nav>

      <div className="sidebar-bottom">
        {!collapsed && (
          <div className="sidebar-status">
            <span className="status-dot" />
            <span>Admin active</span>
            <Activity size={15} />
          </div>
        )}

        <ThemeToggle theme={theme} onToggle={onToggleTheme} />

        <div className="sidebar-user">
          <div className="user-avatar">{initials}</div>
          {!collapsed && (
            <div className="sidebar-user-info">
              <strong>{adminUsername}</strong>
              <span>{adminEmail || 'Administrator'}</span>
            </div>
          )}
          <button
            className="logout-button"
            type="button"
            onClick={() => void onLogout()}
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
