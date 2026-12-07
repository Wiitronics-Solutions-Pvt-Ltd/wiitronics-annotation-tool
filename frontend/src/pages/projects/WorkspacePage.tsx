import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  ArrowUpRight,
  Clock3,
  FolderKanban,
  Image as ImageIcon,
  Plus,
  RefreshCw,
  Search,
  Target,
  Upload,
} from 'lucide-react'
import AppSidebar, {
  type WorkspacePageName,
} from '../../components/layout/AppSidebar'
import ProjectsPage from './ProjectsPage'
import { formatApiErrorMessage } from '../../utils/apiError'
import { useAppTheme } from '../../utils/theme'
import AnnotationTool from '../annotation/AnnotationTool'
import '../../styles/Workspace.css'
import { API_BASE } from '../../config/api'
type WorkspacePageProps = {
  userEmail: string
  onLogout: () => void | Promise<void>
  adminMode?: boolean
  adminManagementMode?: boolean
  selectedUserId?: number
  onBack?: () => void
  hideSidebar?: boolean
}
type ApiProject = {
  project_id: number
  project_code: string
  project_name: string
  project_type: string
  created_at: string | null
  status: string
  dataset_id?: number | null
  dataset_name?: string | null
  file_count?: number | null
  storage_bytes?: number | null
  dataset_status?: string | null
  dataset_table_status?: string | null
}
function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const index = Math.min(
    Math.floor(Math.log(bytes) / Math.log(1024)),
    units.length - 1,
  )
  return `${(bytes / 1024 ** index).toFixed(
    index === 0 ? 0 : 1,
  )} ${units[index]}`
}
function getProjectTypeLabel(projectType: string): string {
  return projectType.replaceAll('_', ' ')
}
type LibraryImage = {
  drive_file_id: string
  filename: string
  mime_type: string
  size: number
  project_id: number
  project_name: string
}
function AssetLibraryPage() {
  const [images, setImages] = useState<LibraryImage[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [search, setSearch] = useState('')
  const [projectFilter, setProjectFilter] = useState('all')
  const loadImages = useCallback(async (silent = false) => {
    if (!silent) {
      setLoading(true)
      setError('')
    }
    try {
      const response = await fetch(`${API_BASE}/projects/assets`, {
        credentials: 'include',
      })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(
          result.detail || 'Could not load Asset Library.',
        )
      }
      setImages(Array.isArray(result.images) ? result.images : [])
      if (silent) setError('')
    } catch (err) {
      if (!silent) {
        setError(
          err instanceof Error
            ? err.message
            : 'Could not load Asset Library.',
        )
      }
    } finally {
      if (!silent) {
        setLoading(false)
      }
    }
  }, [])
  useEffect(() => {
    void loadImages(false)

    const interval = window.setInterval(() => {
      void loadImages(true)
    }, 10000)

    const onVisibility = () => {
      if (document.visibilityState === 'visible') {
        void loadImages(true)
      }
    }
    document.addEventListener('visibilitychange', onVisibility)

    return () => {
      window.clearInterval(interval)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [loadImages])
  const projects = Array.from(
    new Map(
      images.map((image) => [
        image.project_id,
        {
          id: image.project_id,
          name: image.project_name,
        },
      ]),
    ).values(),
  )
  const filteredImages = images.filter((image) => {
    const matchesSearch = image.filename
      .toLowerCase()
      .includes(search.trim().toLowerCase())
    const matchesProject =
      projectFilter === 'all' ||
      String(image.project_id) === projectFilter
    return matchesSearch && matchesProject
  })
  
  return (
    <section className="dashboard-page asset-library-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">DATA MANAGEMENT</div>
          <h1>Asset Library</h1>
          <p>
  Browse images assigned to you by the administrator.
</p>
        </div>
        <button
          type="button"
          className="secondary-button"
          onClick={() => void loadImages()}
          disabled={loading}
        >
          <RefreshCw size={16} />
          Refresh
        </button>
      </div>
      <div className="asset-library-toolbar">
        <label className="asset-search">
          <Search size={18} />
          <input
            type="search"
            placeholder="Search image filename..."
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </label>
        <select
          aria-label="Filter images by project"
          value={projectFilter}
          onChange={(event) => setProjectFilter(event.target.value)}
        >
          <option value="all">All projects</option>
          {projects.map((project) => (
            <option key={project.id} value={String(project.id)}>
              {project.name}
            </option>
          ))}
        </select>
      </div>
      <p className="asset-library-count">
        {filteredImages.length} image
        {filteredImages.length === 1 ? '' : 's'}
      </p>
      {error && (
        <div className="project-upload-error" role="alert">
          {error}
          <button
            className="text-button"
            type="button"
            onClick={() => void loadImages()}
          >
            Retry
          </button>
        </div>
      )}
      {loading ? (
        <div className="dashboard-empty">
          Loading your images...
        </div>
      ) : filteredImages.length === 0 ? (
        <div className="dashboard-empty">
          <div className="empty-state-icon">
            <ImageIcon size={25} />
          </div>
          <h3>
            {images.length === 0
              ? 'No images in Asset Library'
              : 'No matching images'}
          </h3>
          <p>
            {images.length === 0
              ? 'Upload a dataset to one of your projects to see its images here.'
              : 'Try another filename or project filter.'}
          </p>
        </div>
      ) : (
        <div className="asset-image-grid">
          {filteredImages.map((image) => (
            <article
              className="asset-image-card"
              key={image.drive_file_id}
            >
              <div className="asset-image-preview">
                <img
                  src={`${API_BASE}/projects/assets/${encodeURIComponent(
                    image.drive_file_id,
                  )}/preview`}
                  alt={image.filename}
                  loading="lazy"
                />
              </div>
              <div className="asset-image-details">
                <strong title={image.filename}>
                  {image.filename}
                </strong>
                <span title={image.project_name}>
                  {image.project_name}
                </span>
                <small>
                  {image.size > 0
                    ? `${(image.size / 1024).toFixed(1)} KB`
                    : 'Image'}
                </small>
              </div>
              
            </article>
          ))}
        </div>
      )}
    </section>
  )
}
export default function WorkspacePage({
  userEmail,
  onLogout,
  adminMode = false,
  adminManagementMode = false,
  selectedUserId,
  onBack,
  hideSidebar = false,
}: WorkspacePageProps) {
  const storageSuffix = adminMode && selectedUserId != null
    ? `admin-user-${selectedUserId}`
    : adminManagementMode
      ? 'admin-mgmt'
      : 'user'
  const pageKey = `wiitronics-ws-page:${storageSuffix}`
  const projectKey = `wiitronics-ws-project-id:${storageSuffix}`

  const [activePage, setActivePage] = useState<WorkspacePageName>(() => {
    if (adminMode || adminManagementMode) return 'projects'
    try {
      const saved = sessionStorage.getItem(pageKey)
      if (saved === 'home' || saved === 'projects' || saved === 'assets' || saved === 'settings') {
        return saved
      }
    } catch {
      // Ignore storage errors.
    }
    return 'home'
  })
  const [theme, setTheme, toggleTheme] = useAppTheme()
  const [collapsed, setCollapsed] = useState(false)
  const [projects, setProjects] = useState<ApiProject[]>([])
  const [loadingProjects, setLoadingProjects] = useState(true)
  const [projectError, setProjectError] = useState('')
  const [selectedProjectId, setSelectedProjectId] = useState<number | null>(() => {
    try {
      const saved = sessionStorage.getItem(projectKey)
      if (saved) {
        const parsed = Number(saved)
        return Number.isFinite(parsed) && parsed > 0 ? parsed : null
      }
    } catch {
      // Ignore storage errors.
    }
    return null
  })
  // False shows the project listing. True shows the existing creation form.
  const [showProjectCreator, setShowProjectCreator] = useState(false)
  const [projectActionError, setProjectActionError] = useState('')
  const [actionProjectId, setActionProjectId] = useState<number | null>(null)
  const [replaceTargetProjectId] = useState<number | null>(null)
  const imageInputRef = useRef<HTMLInputElement>(null)
  const zipInputRef = useRef<HTMLInputElement>(null)
  const folderInputRef = useRef<HTMLInputElement>(null)
  const [, setReplaceModeProjectId] = useState<number | null>(null)
const [datasetUploadMode] = useState<'replace' | 'add-on'>('replace')
  useEffect(() => {
    try {
      sessionStorage.setItem(pageKey, activePage)
    } catch {
      // Ignore storage errors.
    }
  }, [activePage, pageKey])

  useEffect(() => {
    try {
      if (selectedProjectId !== null) {
        sessionStorage.setItem(projectKey, String(selectedProjectId))
      } else {
        sessionStorage.removeItem(projectKey)
      }
    } catch {
      // Ignore storage errors.
    }
  }, [selectedProjectId, projectKey])

  const loadProjects = useCallback(async (silent = false) => {
    try {
      if (adminMode && selectedUserId == null) {
        throw new Error('No user is selected for admin review.')
      }
      const endpoint = adminMode
        ? `${API_BASE}/admin/users/${selectedUserId}/projects`
        : adminManagementMode
          ? `${API_BASE}/admin/projects/`
          : `${API_BASE}/admin/assigned-projects`
const response = await fetch(endpoint, {
  credentials: 'include',
})
      if (response.status === 401) {
        throw new Error(
          'Your session has expired. Please sign in again.',
        )
      }
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(
          result.detail || 'Could not load your projects.',
        )
      }
      setProjects(
        Array.isArray(result.projects) ? result.projects : [],
      )
      setProjectError('')
    } catch (error) {
      if (!silent) {
        setProjectError(
          error instanceof Error
            ? error.message
            : 'Could not load your projects.',
        )
      }
    } finally {
      if (!silent) {
        setLoadingProjects(false)
      }
    }
 }, [adminMode, adminManagementMode, selectedUserId])
  useEffect(() => {
    void loadProjects(false)

    const interval = window.setInterval(() => {
      void loadProjects(true)
    }, 10000)

    const onVisibility = () => {
      if (document.visibilityState === 'visible') {
        void loadProjects(true)
      }
    }
    document.addEventListener('visibilitychange', onVisibility)

    return () => {
      window.clearInterval(interval)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [loadProjects])
  // Only projects with a successfully uploaded dataset and at least
  // one uploaded file are displayed in the project listing.
  const projectsWithDatasets = projects.filter((project) => {
    const datasetIsReady =
      project.dataset_status === 'ready' ||
      project.dataset_table_status === 'ready'
    return datasetIsReady && (project.file_count ?? 0) > 0
  })
  const totalImages = projectsWithDatasets.reduce(
    (total, project) => total + (project.file_count ?? 0),
    0,
  )
  const totalStorage = projectsWithDatasets.reduce(
    (total, project) => total + (project.storage_bytes ?? 0),
    0,
  )
  const totalProjectTypes = new Set(
    projectsWithDatasets.map((project) => project.project_type),
  ).size
  const visibleProjects = (adminMode || adminManagementMode) ? projects : projectsWithDatasets
  const firstName = userEmail.split('@')[0] || 'Annotator'
  const selectedProject = projects.find(
    (project) => project.project_id === selectedProjectId,
  )
  function openProject(projectId: number) {
    setSelectedProjectId(projectId)
  }
  // @ts-ignore
  async function deleteProject(project: ApiProject) {
    if (adminMode || adminManagementMode) return
    setActionProjectId(project.project_id)
    setProjectActionError('')
    try {
      const response = await fetch(`${API_BASE}/projects/${project.project_id}`, {
        method: 'DELETE',
        credentials: 'include',
      })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(result.detail || 'Could not delete project.')
      }
      if (result.drive_cleanup_warning) {
        setProjectActionError(
          result.message || 'Project was removed, but Google Drive cleanup needs attention.',
        )
      }
      if (selectedProjectId === project.project_id) {
        setSelectedProjectId(null)
      }
      await loadProjects()
    } catch (error) {
      setProjectActionError(
        formatApiErrorMessage(error, 'Could not delete project.'),
      )
    } finally {
      setActionProjectId(null)
    }
  }
 async function uploadDataset(
    project: ApiProject,
    selectedFiles: FileList | null,
    uploadType: 'single_file' | 'multiple_files' | 'zip' | 'folder',
    mode: 'replace' | 'add-on',
  ) {
    if (adminMode || adminManagementMode) return
    if (!selectedFiles || selectedFiles.length === 0) return
    const files = Array.from(selectedFiles)
    const allowedImage = /\.(jpg|jpeg|png|webp|bmp|tif|tiff)$/i
    if (uploadType === 'zip') {
      if (files.length !== 1 || !files[0].name.toLowerCase().endsWith('.zip')) {
        setProjectActionError('Choose exactly one ZIP archive.')
        return
      }
    } else if (files.some((file) => !allowedImage.test(file.name))) {
      setProjectActionError('Only supported image files are accepted.')
      return
    }
    setActionProjectId(project.project_id)
    setProjectActionError('')
    try {
      const formData = new FormData()
      formData.append(
        'upload_type',
        uploadType === 'folder'
          ? 'folder'
          : uploadType === 'zip'
            ? 'zip'
            : files.length === 1
              ? 'single_file'
              : 'multiple_files',
      )
      files.forEach((file) => {
        // Folder uploads retain relative subfolder paths for the backend.
        const relativeName =
          uploadType === 'folder' && file.webkitRelativePath
            ? file.webkitRelativePath
            : file.name
        formData.append('files', file, relativeName)
      })
      const endpoint = mode === 'add-on' ? 'add-on' : 'replace-dataset'
      const response = await fetch(
        `${API_BASE}/projects/${project.project_id}/${endpoint}`,
        {
          method: 'POST',
          credentials: 'include',
          body: formData,
        },
      )
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(
          result.detail ||
            (mode === 'add-on'
              ? 'Could not add images to the dataset.'
              : 'Could not replace dataset.'),
        )
      }
      setProjectActionError(
        result.message ||
          (mode === 'add-on'
            ? 'Images added successfully.'
            : 'Dataset replaced successfully.'),
      )
setReplaceModeProjectId(null)
await loadProjects()
    } catch (error) {
      setProjectActionError(
        error instanceof Error ? error.message : 'Could not upload dataset.',
      )
    } finally {
      setActionProjectId(null)
      setReplaceModeProjectId(null)
      if (imageInputRef.current) imageInputRef.current.value = ''
      if (zipInputRef.current) zipInputRef.current.value = ''
      if (folderInputRef.current) folderInputRef.current.value = ''
    }
  }
  function backToProjects() {
    setSelectedProjectId(null)
    setActivePage('projects')
    setShowProjectCreator(false)
    void loadProjects()
  }
  function navigateToPage(page: WorkspacePageName) {
  if ((adminMode || adminManagementMode) && page !== 'projects') return
  setSelectedProjectId(null)
  setShowProjectCreator(false)
  setActivePage(page)
  if (page === 'projects' || page === 'home') {
    void loadProjects()
  }
}
  const content = (
    <>
      {!hideSidebar && (
        <AppSidebar
          activePage={activePage}
          onNavigate={navigateToPage}
          theme={theme}
          adminMode={adminMode || adminManagementMode}
          onToggleTheme={toggleTheme}
          userEmail={userEmail}
          onLogout={onLogout}
          collapsed={collapsed}
          onToggleCollapsed={() =>
            setCollapsed((current) => !current)
          }
        />
      )}
      <main className="workspace-main">
        <header className="workspace-topbar">
          <div className="breadcrumb">
            <span>Workspace</span>
            <span className="breadcrumb-separator">/</span>
            <strong>
              {selectedProject
                ? selectedProject.project_name
                : activePage === 'home'
                  ? 'Overview'
                  : activePage === 'projects'
                    ? showProjectCreator
                      ? 'Create Project'
                      : 'Projects'
                    : activePage === 'assets'
                      ? 'Asset Library'
                      : 'Settings'}
            </strong>
          </div>
          <div className="topbar-right">
            {(adminMode || adminManagementMode) && onBack && (
              <button type="button" className="secondary-button" onClick={onBack}>
                {adminMode ? '← Back to users' : '← Back to admin dashboard'}
              </button>
            )}
            <span className="topbar-status">
              <span className="status-dot" />
              Connected workspace
            </span>
            <div className="topbar-avatar">
              {firstName.slice(0, 2).toUpperCase()}
            </div>
          </div>
        </header>
        {selectedProjectId !== null ? (
        <AnnotationTool
  projectId={selectedProjectId}
  projectName={selectedProject?.project_name}
  theme={theme}
  onBack={backToProjects}
  readOnly={adminMode}
  adminUserId={selectedUserId}
  isAdmin={Boolean(adminMode || adminManagementMode || typeof selectedUserId === 'number')}
  projectSource={
    adminManagementMode || adminMode
      ? 'personal'
      : 'admin_assigned'
  }
/>
        ) : activePage === 'home' && !adminMode ? (
          <div className="dashboard-page">
            <section className="welcome-banner">
              <div className="welcome-copy">
                <h1>Workspace overview — {firstName}</h1>
                <p>
                  Create projects, manage image datasets, and continue your annotations.
                </p>
                <button
                  className="primary-button welcome-button"
                  type="button"
                  onClick={() => navigateToPage('projects')}
                >
                  Open projects <ArrowRight size={17} />
                </button>
              </div>
            </section>
            {projectError && (
              <div className="project-upload-error" role="alert">
                {projectError}
                <button
                  className="text-button"
                  type="button"
                  onClick={() => void loadProjects()}
                >
                  Retry
                </button>
              </div>
            )}
            <section
              className="stats-grid"
              aria-label="Workspace statistics"
            >
              <article className="stat-card">
                <div className="stat-card-heading">
                  <span className="stat-icon stat-icon-violet">
                    <FolderKanban size={20} />
                  </span>
                  <span className="stat-caption">Your workspace</span>
                </div>
                <div className="stat-number">
                  {loadingProjects
                    ? '—'
                    : projectsWithDatasets.length}
                </div>
                <div className="stat-bottom">
                  <span>Projects with datasets</span>
                  <button
                    type="button"
                    onClick={() => navigateToPage('projects')}
                    aria-label="View all projects"
                  >
                    <ArrowUpRight size={17} />
                  </button>
                </div>
              </article>
              <article className="stat-card">
                <div className="stat-card-heading">
                  <span className="stat-icon stat-icon-blue">
                    <ImageIcon size={20} />
                  </span>
                  <span className="stat-caption">Dataset overview</span>
                </div>
                <div className="stat-number">
                  {loadingProjects ? '—' : totalImages}
                </div>
                <div className="stat-bottom">
                  <span>Uploaded files</span>
                  <button
                    type="button"
                    onClick={() => navigateToPage('assets')}
                    aria-label="View asset library"
                  >
                    <ArrowUpRight size={17} />
                  </button>
                </div>
              </article>
              <article className="stat-card">
                <div className="stat-card-heading">
                  <span className="stat-icon stat-icon-teal">
                    <Target size={20} />
                  </span>
                  <span className="stat-caption">Project types</span>
                </div>
                <div className="stat-number">
                  {loadingProjects ? '—' : totalProjectTypes}
                </div>
                <div className="stat-bottom">
                  <span>Types in use</span>
                  <span className="stat-neutral">
                    Across uploaded datasets
                  </span>
                </div>
              </article>
              <article className="stat-card">
                <div className="stat-card-heading">
                  <span className="stat-icon stat-icon-orange">
                    <Clock3 size={20} />
                  </span>
                  <span className="stat-caption">Dataset storage</span>
                </div>
                <div className="stat-number">
                  {loadingProjects ? '—' : formatBytes(totalStorage)}
                </div>
                <div className="stat-bottom">
                  <span>Recorded storage</span>
                  <span className="stat-neutral">
                    Uploaded datasets
                  </span>
                </div>
              </article>
            </section>
            <section className="dashboard-section">
              <div className="section-heading">
                <div>
                  <h2>Recent projects</h2>
                  <span>Your latest annotation work</span>
                </div>
                <button
                  className="text-button"
                  type="button"
                  onClick={() => navigateToPage('projects')}
                >
                  View all <ArrowRight size={16} />
                </button>
              </div>
              {loadingProjects ? (
                <div className="dashboard-empty">
                  Loading your projects...
                </div>
              ) : visibleProjects.length === 0 ? (
                <div className="dashboard-empty">
                  <div className="empty-state-icon">
                    <FolderKanban size={25} />
                  </div>
                  <div>
                    <h3>No uploaded datasets yet</h3>
                    <p>
                      Create a project and upload a dataset to begin.
                    </p>
                  </div>
                  <button
                    className="primary-button"
                    type="button"
                    onClick={() => navigateToPage('projects')}
                  >
                    <Plus size={17} /> View projects
                  </button>
                </div>
              ) : (
                <div className="recent-project-list">
                  {projectsWithDatasets.slice(0, 3).map((project) => (
                    <button
                      type="button"
                      className="recent-project-row"
                      key={project.project_id}
                      onClick={() => openProject(project.project_id)}
                    >
                      <span className="project-icon stat-icon-violet">
                        <FolderKanban size={20} />
                      </span>
                      <span className="recent-project-name">
                        <strong>{project.project_name}</strong>
                        <small>
                          {getProjectTypeLabel(project.project_type)}
                        </small>
                      </span>
                      <span className="recent-project-images">
                        {project.file_count ?? 0} images
                      </span>
                      <ArrowUpRight size={18} />
                    </button>
                  ))}
                </div>
              )}
            </section>
            <section className="quick-actions-section">
              <div className="section-heading">
                <div>
                  <h2>Quick actions</h2>
                  <span>Choose where to begin</span>
                </div>
              </div>
              <div className="quick-actions-grid">
                <button
                  type="button"
                  className="quick-action-card"
                  onClick={() => navigateToPage('projects')}
                >
                  <span className="quick-action-icon stat-icon-violet">
                    <Plus size={21} />
                  </span>
                  <strong>View and create projects</strong>
                  <span>
                    Browse your uploaded datasets or create a project.
                  </span>
                  <ArrowUpRight
                    size={17}
                    className="quick-action-arrow"
                  />
                </button>
                <button
                  type="button"
                  className="quick-action-card"
                  onClick={() => navigateToPage('assets')}
                >
                  <span className="quick-action-icon stat-icon-blue">
                    <Upload size={21} />
                  </span>
                  <strong>Explore asset library</strong>
                  <span>Review your registered datasets.</span>
                  <ArrowUpRight
                    size={17}
                    className="quick-action-arrow"
                  />
                </button>
              </div>
            </section>
            <footer className="workspace-footer">
              <span>Wiitronics Annotation Studio</span>
              <span>Projects loaded from the server</span>
            </footer>
          </div>
        ) : (activePage === 'projects' || adminMode) ? (
         showProjectCreator && adminManagementMode ? (
            <section className="dashboard-page">
              <div className="page-heading">
                <div>
                  <div className="eyebrow">PROJECT MANAGEMENT</div>
                  <h1>Create a project</h1>
                  <p>
                    Set up your project and upload its dataset.
                  </p>
                </div>
                <button
                  className="secondary-button"
                  type="button"
                  onClick={() => {
                    setShowProjectCreator(false)
                    void loadProjects()
                  }}
                >
                  ← Back to all projects
                </button>
              </div>
              <ProjectsPage
                apiEndpoint={adminManagementMode ? '/admin/projects/' : '/projects/'}
                showOpenProjectButton={!adminManagementMode}
                onProjectCreated={() => {
                  setShowProjectCreator(false)
                  void loadProjects()
                }}
                onOpenProject={(projectId) => {
                  setShowProjectCreator(false)
                  setSelectedProjectId(projectId)
                  void loadProjects()
                }}
              />
            </section>
          ) : (
            <section className="dashboard-page">
              <div className="page-heading">
                <div>
                  <div className="eyebrow">{adminMode ? 'ADMIN REVIEW' : adminManagementMode ? 'ADMIN PROJECT MANAGEMENT' : 'YOUR ANNOTATION WORKSPACE'}</div>
                  <h1>{adminMode ? 'User Projects' : adminManagementMode ? 'Admin Projects' : 'All Projects'}</h1>
                  <p>
                    {adminMode
                      ? "Review this user's projects and saved annotations. This view is read-only."
                      : adminManagementMode
                        ? 'Projects created and owned by the administrator.'
                        : 'Browse your projects that have successfully uploaded datasets.'}
                  </p>
                </div>
                {adminManagementMode && (
                  <button
                  className="primary-button"
                  type="button"
                  onClick={() => setShowProjectCreator(true)}
                >
                  <Plus size={17} /> Create Project
                </button>
                )}
              </div>
              <input
                ref={imageInputRef}
                type="file"
                accept=".jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff"
                multiple
                hidden
                onChange={(event) => {
                  const project = projects.find((item) => item.project_id === replaceTargetProjectId)
                  if (project) {
                    const count = event.currentTarget.files?.length ?? 0
                    void uploadDataset(project, event.currentTarget.files, count === 1 ? 'single_file' : 'multiple_files', datasetUploadMode)
                  }
                  event.currentTarget.value = ''
                }}
              />
              <input
                ref={zipInputRef}
                type="file"
                accept=".zip,application/zip"
                hidden
                onChange={(event) => {
                  const project = projects.find((item) => item.project_id === replaceTargetProjectId)
                  if (project) void uploadDataset(project, event.currentTarget.files, 'zip', datasetUploadMode)
                  event.currentTarget.value = ''
                }}
              />
              <input
                ref={folderInputRef}
                type="file"
                accept=".jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff"
                multiple
                hidden
                {...({ webkitdirectory: '', directory: '' } as any)}
                onChange={(event) => {
                  const project = projects.find((item) => item.project_id === replaceTargetProjectId)
                  if (project) void uploadDataset(project, event.currentTarget.files, 'folder', datasetUploadMode)
                  event.currentTarget.value = ''
                }}
              />
              {projectActionError && (
                <div className="project-upload-error" role="alert">
                  {projectActionError}
                </div>
              )}
              {projectError && (
                <div className="project-upload-error" role="alert">
                  {projectError}
                  <button
                    className="text-button"
                    type="button"
                    onClick={() => void loadProjects()}
                  >
                    Retry
                  </button>
                </div>
              )}
              {loadingProjects ? (
                <div className="dashboard-empty">
                  Loading your projects...
                </div>
              ) : visibleProjects.length === 0 ? (
                <div className="dashboard-empty">
                  <div className="empty-state-icon">
                    <FolderKanban size={25} />
                  </div>
                  <h3>No uploaded datasets yet</h3>
                  <p>
                    Projects appear here after their dataset uploads
                    successfully.
                  </p>
                  {adminManagementMode && (
                    <button
                    className="primary-button"
                    type="button"
                    onClick={() => setShowProjectCreator(true)}
                  >
                    <Plus size={17} /> Create Project
                  </button>
                  )}
                </div>
              ) : (
                <div className="recent-project-list">
                  {visibleProjects.map((project) => (
                    <div
                      className="recent-project-row project-management-row"
                      key={project.project_id}
                    >
                      <span className="project-icon stat-icon-violet">
                        <FolderKanban size={22} />
                      </span>
                      <span className="recent-project-name">
                        <strong>{project.project_name}</strong>
                        <small>
                          {getProjectTypeLabel(project.project_type)}
                        </small>
                        <small>
                          Dataset: {project.dataset_name || project.project_name}
                        </small>
                        <small>
                          Project ID: {project.project_id}
                        </small>
                      </span>
                      <span className="recent-project-images">
                        {project.file_count ?? 0} images
                      </span>
                      <span className="recent-project-images">
                        {formatBytes(project.storage_bytes ?? 0)}
                      </span>
                      <ArrowUpRight size={18} />
                      <div className="project-management-actions">
                        {!adminManagementMode && (
                          <button
                            type="button"
                            className="secondary-button"
                            disabled={actionProjectId !== null}
                            onClick={() => openProject(project.project_id)}
                          >
                            <ArrowUpRight size={15} /> Open
                          </button>
                        )}

                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          )
        ) : activePage === 'assets' && !adminMode ? (
          <AssetLibraryPage />
        ) : !adminMode ? (
          <section className="settings-page">
            <div className="page-heading">
              <div>
                <div className="eyebrow">WORKSPACE PREFERENCES</div>
                <h1>Settings</h1>
                <p>
                  Manage your workspace display and account information.
                </p>
              </div>
            </div>
            <section className="settings-card">
              <div>
                <h3>Appearance</h3>
                <p>Choose the theme you prefer for your workspace.</p>
              </div>
              <div className="settings-theme-options">
                <button
                  type="button"
                  className={`theme-choice ${
                    theme === 'light' ? 'selected' : ''
                  }`}
                  onClick={() => setTheme('light')}
                >
                  <span className="theme-preview light-preview" />
                  Light
                </button>
                <button
                  type="button"
                  className={`theme-choice ${
                    theme === 'dark' ? 'selected' : ''
                  }`}
                  onClick={() => setTheme('dark')}
                >
                  <span className="theme-preview dark-preview" />
                  Dark
                </button>
              </div>
            </section>
            <section className="settings-card">
              <div>
                <h3>Account</h3>
                <p>Your current signed-in email address.</p>
              </div>
              <div className="settings-account-email">
                {userEmail}
              </div>
            </section>
            <section className="settings-card">
              <div>
                <h3>Session</h3>
                <p>End your current session.</p>
              </div>
              <button
                type="button"
                className="secondary-button"
                onClick={() => void onLogout()}
              >
                Log out
              </button>
            </section>
          </section>
        ) : (
          <section className="dashboard-page">
            <h1>Projects</h1>
            <p>Select a project to view its images.</p>
          </section>
        )}
      </main>
    </>
  )

  if (hideSidebar) {
    return content
  }

  return <div className={`workspace-shell ${theme}`}>{content}</div>
}
