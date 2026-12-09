import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ArrowLeft, FolderKanban, RefreshCw, Plus, Upload, Trash2,
  Image as ImageIcon, Share2, Moon, Sun,
} from 'lucide-react'

import ProjectsPage from '../projects/ProjectsPage'
import AdminShareWorkPage from './AdminShareWorkPage'
import { formatApiErrorMessage } from '../../utils/apiError'
import { useAppTheme } from '../../utils/theme'
import '../../styles/AdminProjectPage.css'
import { API_BASE } from '../../config/api'

type AdminProject = {
  project_id: number
  project_code: string
  project_name: string
  project_type: string
  created_at: string | null
  status: string
  file_count?: number
  storage_bytes?: number
  dataset_status?: string
  dataset_table_status?: string
}

type Props = {
  onBack: () => void
  onSessionExpired?: () => void
  mode?: 'list' | 'create'
  onModeChange?: (mode: 'list' | 'create') => void
}

const ADMIN_SHARE_PROJECT_KEY = 'wiitronics-admin-share-project-id'

export default function AdminProjectPage({
  onBack,
  onSessionExpired,
  mode,
  onModeChange,
}: Props) {
  const [theme, , toggleTheme] = useAppTheme()
  const [projects, setProjects] = useState<AdminProject[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [localCreating, setLocalCreating] = useState(mode === 'create')
  const creating = mode !== undefined ? mode === 'create' : localCreating
  const setCreating = (next: boolean) => {
    setLocalCreating(next)
    onModeChange?.(next ? 'create' : 'list')
  }
  const [actionId, setActionId] = useState<number | null>(null)

  const [uploadMode, setUploadMode] = useState<'replace' | 'add-on'>('replace')
  const [replaceSubMode, setReplaceSubMode] = useState<'all' | 'selective'>('all')
  const [uploadTarget, setUploadTarget] = useState<AdminProject | null>(null)
  const [uploadType, setUploadType] = useState<
    'multiple_files' | 'zip' | 'folder' | 'single_file'
  >('multiple_files')
  const [projectImages, setProjectImages] = useState<Array<{
    image_id: number
    drive_file_id: string
    filename: string
    sequence_no: number
  }>>([])
  const [loadingImages, setLoadingImages] = useState(false)
  const [selectedImageIds, setSelectedImageIds] = useState<Set<number>>(new Set())
  const [selectiveFiles, setSelectiveFiles] = useState<File[]>([])
  const [successMessage, setSuccessMessage] = useState('')

  const fileRef = useRef<HTMLInputElement>(null)
  const selectiveFileRef = useRef<HTMLInputElement>(null)

  // Share Work navigation state
  const [selectedProjectId, setSelectedProjectId] = useState<number | null>(() => {
    try {
      const saved = sessionStorage.getItem(ADMIN_SHARE_PROJECT_KEY)
      if (!saved) return null
      const parsed = Number(saved)
      return Number.isFinite(parsed) && parsed > 0 ? parsed : null
    } catch {
      return null
    }
  })

  useEffect(() => {
    try {
      if (selectedProjectId !== null) {
        sessionStorage.setItem(ADMIN_SHARE_PROJECT_KEY, String(selectedProjectId))
      } else {
        sessionStorage.removeItem(ADMIN_SHARE_PROJECT_KEY)
      }
    } catch (err) {
      console.warn('Could not update share project selection:', err)
    }
  }, [selectedProjectId])

  const loadProjects = useCallback(async (silent = false) => {
    if (!silent) {
      setLoading(true)
      setError('')
    }

    try {
      const response = await fetch(`${API_BASE}/admin/projects/`, {
        credentials: 'include',
      })

      if (response.status === 401) {
        onSessionExpired?.()
      }

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not load admin projects.')
      }

      setProjects(Array.isArray(result.projects) ? result.projects : [])
      if (silent) setError('')
    } catch (err) {
      if (!silent) {
        setError(formatApiErrorMessage(err, 'Could not load admin projects.'))
      }
    } finally {
      if (!silent) {
        setLoading(false)
      }
    }
  }, [onSessionExpired])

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

  async function handleUpload(files: FileList | null) {
    if (!uploadTarget || !files?.length) return

    setActionId(uploadTarget.project_id)
    setError('')

    try {
      const body = new FormData()

      const actualType =
        uploadType === 'folder'
          ? 'folder'
          : uploadType === 'zip'
            ? 'zip'
            : files.length === 1
              ? 'single_file'
              : 'multiple_files'

      body.append('upload_type', actualType)

      Array.from(files).forEach(file => {
        const relative =
          uploadType === 'folder' &&
          (file as File & { webkitRelativePath?: string }).webkitRelativePath
            ? (file as File & { webkitRelativePath?: string }).webkitRelativePath!
            : file.name

        body.append('files', file, relative)
      })

      const endpoint = uploadMode === 'add-on' ? 'add-on' : 'replace-dataset'

      const response = await fetch(
        `${API_BASE}/admin/projects/${uploadTarget.project_id}/${endpoint}`,
        {
          method: 'POST',
          credentials: 'include',
          body,
        }
      )

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Dataset operation failed.')
      }

      setUploadTarget(null)
      await loadProjects()
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Dataset operation failed.'))
    } finally {
      setActionId(null)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const fetchProjectImages = useCallback(async (projectId: number) => {
    setLoadingImages(true)
    setError('')
    setSelectedImageIds(new Set())
    setSelectiveFiles([])
    try {
      const response = await fetch(`${API_BASE}/admin/projects/${projectId}/images`, {
        credentials: 'include',
      })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(result.detail || 'Could not load project images.')
      }
      setProjectImages(Array.isArray(result.images) ? result.images : [])
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Could not load project images.'))
    } finally {
      setLoadingImages(false)
    }
  }, [])

  function toggleImageSelection(imageId: number) {
    setSelectedImageIds(prev => {
      const next = new Set(prev)
      if (next.has(imageId)) {
        next.delete(imageId)
      } else {
        next.add(imageId)
      }
      return next
    })
  }

  function selectAllImages() {
    setSelectedImageIds(new Set(projectImages.map(img => img.image_id)))
  }

  function deselectAllImages() {
    setSelectedImageIds(new Set())
  }

  async function handleReplaceSelective() {
    if (!uploadTarget || !selectiveFiles.length || selectedImageIds.size === 0) return

    setActionId(uploadTarget.project_id)
    setError('')
    setSuccessMessage('')

    try {
      const body = new FormData()
      body.append('selected_image_ids', JSON.stringify(Array.from(selectedImageIds)))

      const actualType =
        uploadType === 'folder'
          ? 'folder'
          : uploadType === 'zip'
            ? 'zip'
            : selectiveFiles.length === 1
              ? 'single_file'
              : 'multiple_files'

      body.append('upload_type', actualType)

      Array.from(selectiveFiles).forEach(file => {
        const relative =
          uploadType === 'folder' &&
          (file as File & { webkitRelativePath?: string }).webkitRelativePath
            ? (file as File & { webkitRelativePath?: string }).webkitRelativePath!
            : file.name

        body.append('files', file, relative)
      })

      const response = await fetch(
        `${API_BASE}/admin/projects/${uploadTarget.project_id}/replace-selective`,
        {
          method: 'POST',
          credentials: 'include',
          body,
        }
      )

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Selective dataset replacement failed.')
      }

      setSuccessMessage(result.message || 'Selected images replaced successfully.')
      setUploadTarget(null)
      setSelectedImageIds(new Set())
      setSelectiveFiles([])
      if (selectiveFileRef.current) selectiveFileRef.current.value = ''
      await loadProjects()
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Selective dataset replacement failed.'))
    } finally {
      setActionId(null)
    }
  }

  async function deleteProject(project: AdminProject) {
    if (!window.confirm(`Delete "${project.project_name}" and its dataset?`)) return

    setActionId(project.project_id)
    setError('')

    try {
      const response = await fetch(
        `${API_BASE}/admin/projects/${project.project_id}`,
        {
          method: 'DELETE',
          credentials: 'include',
        }
      )

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not delete project.')
      }

      await loadProjects()
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Could not delete project.'))
    } finally {
      setActionId(null)
    }
  }

  // If a project ID is selected, display its Share Work page.
  if (selectedProjectId !== null) {
    return (
      <AdminShareWorkPage
        projectId={selectedProjectId}
        onBack={() => {
          setSelectedProjectId(null)
          void loadProjects(false)
        }}
        onSessionExpired={onSessionExpired}
      />
    )
  }

  if (creating) {
    return (
      <section className="dashboard-page">
        <div className="page-heading">
          <div>
            <div className="eyebrow">ADMIN PROJECTS</div>
            <h1>Create Project</h1>
          </div>

          <button
            className="secondary-button"
            type="button"
            onClick={() => {
              setCreating(false)
              void loadProjects()
            }}
          >
            <ArrowLeft size={16} /> Back to projects
          </button>
        </div>

        <ProjectsPage
          apiEndpoint="/admin/projects/"
          showOpenProjectButton={false}
          onOpenProject={() => undefined}
          onProjectCreated={() => {
            setCreating(false)
            void loadProjects()
          }}
        />
      </section>
    )
  }

  return (
    <section className="dashboard-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">ADMIN DATA MANAGEMENT</div>
          <h1>Admin Projects</h1>
          <p>Create and manage datasets owned by the admin workspace.</p>
        </div>

        <div className="page-heading-actions">
          <button className="secondary-button" type="button" onClick={toggleTheme}>
            {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
            <span>{theme === 'dark' ? 'Light mode' : 'Dark mode'}</span>
          </button>

          <button className="secondary-button" type="button" onClick={onBack}>
            <ArrowLeft size={16} /> Admin dashboard
          </button>

          <button
            className="secondary-button"
            type="button"
            onClick={() => void loadProjects()}
            disabled={loading}
          >
            <RefreshCw size={16} /> Refresh
          </button>

          <button
            className="primary-button"
            type="button"
            onClick={() => setCreating(true)}
          >
            <Plus size={17} /> Create Project
          </button>
        </div>
      </div>

      {error && (
        <div className="project-upload-error" role="alert">
          {error}
        </div>
      )}

      {successMessage && (
        <div
          role="status"
          style={{
            padding: '12px 16px',
            background: 'rgba(16, 185, 129, 0.15)',
            border: '1px solid #10b981',
            borderRadius: 8,
            color: '#10b981',
            marginBottom: 20,
            fontWeight: 600,
            fontSize: 14,
          }}
        >
          ✓ {successMessage}
        </div>
      )}

      {uploadTarget && (
        <div className="project-upload-panel">
          <div className="section-heading">
            <div>
              <h2>
                {uploadMode === 'add-on' ? 'Add images' : 'Replace dataset'}
                {' — '}
                {uploadTarget.project_name}
              </h2>
            </div>

            <button
              className="text-button"
              type="button"
              onClick={() => {
                setUploadTarget(null)
                setSelectedImageIds(new Set())
                setSelectiveFiles([])
              }}
            >
              Cancel
            </button>
          </div>

          {uploadMode === 'replace' && (
            <div style={{ display: 'flex', gap: 10, marginBottom: 16 }}>
              <button
                type="button"
                className={`secondary-button ${replaceSubMode === 'all' ? 'active-tab' : ''}`}
                style={{
                  flex: 1,
                  padding: '9px 16px',
                  fontWeight: 650,
                  fontSize: 13,
                  background: replaceSubMode === 'all' ? 'var(--admin-primary)' : 'var(--admin-hover)',
                  color: replaceSubMode === 'all' ? (theme === 'dark' ? 'var(--color-slate-900, oklch(20.8% 0.042 265.755))' : '#fff') : 'inherit',
                  border: replaceSubMode === 'all' ? '1px solid var(--admin-primary)' : '1px solid var(--admin-border)',
                  borderRadius: 8,
                  cursor: 'pointer',
                  transition: 'all 0.2s ease',
                }}
                onClick={() => setReplaceSubMode('all')}
              >
                Replace All Dataset
              </button>
              <button
                type="button"
                className={`secondary-button ${replaceSubMode === 'selective' ? 'active-tab' : ''}`}
                style={{
                  flex: 1,
                  padding: '9px 16px',
                  fontWeight: 650,
                  fontSize: 13,
                  background: replaceSubMode === 'selective' ? 'var(--admin-primary)' : 'var(--admin-hover)',
                  color: replaceSubMode === 'selective' ? (theme === 'dark' ? 'var(--color-slate-900, oklch(20.8% 0.042 265.755))' : '#fff') : 'inherit',
                  border: replaceSubMode === 'selective' ? '1px solid var(--admin-primary)' : '1px solid var(--admin-border)',
                  borderRadius: 8,
                  cursor: 'pointer',
                  transition: 'all 0.2s ease',
                }}
                onClick={() => {
                  setReplaceSubMode('selective')
                  void fetchProjectImages(uploadTarget.project_id)
                }}
              >
                Replace Selective Images
              </button>
            </div>
          )}

          {uploadMode === 'replace' && replaceSubMode === 'selective' ? (
            <div className="selective-replace-container" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
                <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--admin-muted)' }}>
                  {loadingImages ? 'Loading project images...' : `${selectedImageIds.size} of ${projectImages.length} images selected`}
                </span>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    type="button"
                    className="secondary-button"
                    style={{ padding: '5px 12px', fontSize: 12 }}
                    disabled={loadingImages || projectImages.length === 0}
                    onClick={selectAllImages}
                  >
                    Select All
                  </button>
                  <button
                    type="button"
                    className="secondary-button"
                    style={{ padding: '5px 12px', fontSize: 12 }}
                    disabled={loadingImages || selectedImageIds.size === 0}
                    onClick={deselectAllImages}
                  >
                    Deselect All
                  </button>
                </div>
              </div>

              {loadingImages ? (
                <div style={{ padding: 32, textAlign: 'center', color: 'var(--admin-muted)' }}>
                  Loading project images...
                </div>
              ) : projectImages.length === 0 ? (
                <div style={{ padding: 32, textAlign: 'center', color: 'var(--admin-muted)' }}>
                  No images found in this project.
                </div>
              ) : (
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fill, minmax(130px, 1fr))',
                    gap: 12,
                    maxHeight: 380,
                    overflowY: 'auto',
                    padding: 12,
                    border: '1px solid var(--admin-border, #334155)',
                    borderRadius: 8,
                    background: 'rgba(0,0,0,0.15)',
                  }}
                >
                  {projectImages.map(img => {
                    const isSelected = selectedImageIds.has(img.image_id)
                    return (
                      <div
                        key={img.image_id}
                        onClick={() => toggleImageSelection(img.image_id)}
                        style={{
                          position: 'relative',
                          borderRadius: 8,
                          overflow: 'hidden',
                          border: isSelected ? '2px solid var(--admin-primary)' : '1px solid var(--admin-border)',
                          background: isSelected ? 'var(--brand-soft, rgba(6, 182, 212, 0.14))' : 'var(--admin-card)',
                          cursor: 'pointer',
                          display: 'flex',
                          flexDirection: 'column',
                          transition: 'all 0.15s ease',
                        }}
                      >
                        {/* Checkbox at top left */}
                        <input
                          type="checkbox"
                          checked={isSelected}
                          onChange={(e) => {
                            e.stopPropagation()
                            toggleImageSelection(img.image_id)
                          }}
                          style={{
                            position: 'absolute',
                            top: 8,
                            left: 8,
                            width: 20,
                            height: 20,
                            cursor: 'pointer',
                            accentColor: 'var(--admin-primary)',
                            zIndex: 10,
                          }}
                        />

                        {/* Sequence number at top right */}
                        <span
                          style={{
                            position: 'absolute',
                            top: 8,
                            right: 8,
                            fontSize: 10,
                            fontWeight: 700,
                            padding: '2px 6px',
                            background: 'rgba(0,0,0,0.65)',
                            color: '#fff',
                            borderRadius: 4,
                            zIndex: 5,
                          }}
                        >
                          #{img.sequence_no}
                        </span>

                        <img
                          src={`${API_BASE}/admin/projects/${uploadTarget.project_id}/images/${img.drive_file_id}/content`}
                          alt={img.filename}
                          loading="lazy"
                          style={{
                            width: '100%',
                            height: 100,
                            objectFit: 'cover',
                            background: '#0f172a',
                          }}
                          onError={(e) => {
                            (e.currentTarget as HTMLElement).style.display = 'none'
                          }}
                        />

                        <div
                          style={{
                            padding: '6px 8px',
                            fontSize: 11,
                            color: 'var(--admin-text, #edf1f7)',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                          title={img.filename}
                        >
                          {img.filename}
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}

              {/* Replacement file selection */}
              <div style={{ borderTop: '1px solid var(--admin-border, #334155)', paddingTop: 14 }}>
                <h3 style={{ fontSize: 14, fontWeight: 650, marginBottom: 10, color: 'var(--admin-text)' }}>
                  Upload replacement images:
                </h3>
                <div className="replace-dataset-options">
                  <label>
                    Upload type
                    <select
                      value={uploadType}
                      onChange={e =>
                        setUploadType(e.target.value as typeof uploadType)
                      }
                    >
                      <option value="multiple_files">Multiple files</option>
                      <option value="single_file">Single file</option>
                      <option value="zip">ZIP archive</option>
                      <option value="folder">Folder</option>
                    </select>
                  </label>

                  <input
                    ref={selectiveFileRef}
                    type="file"
                    multiple={uploadType !== 'single_file' && uploadType !== 'zip'}
                    accept={uploadType === 'zip' ? '.zip' : 'image/*'}
                    {...(
                      uploadType === 'folder'
                        ? { webkitdirectory: '', directory: '' } as any
                        : {}
                    )}
                    onChange={e => {
                      setSelectiveFiles(Array.from(e.currentTarget.files ?? []))
                    }}
                  />
                </div>

                <div style={{ marginTop: 12, display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
                  <span style={{ fontSize: 13, color: 'var(--admin-muted)' }}>
                    {selectedImageIds.size === 0
                      ? 'Select at least 1 image above to replace.'
                      : selectiveFiles.length === 0
                        ? `${selectedImageIds.size} image(s) selected. Choose replacement files.`
                        : `${selectedImageIds.size} image(s) will be replaced with ${selectiveFiles.length} file(s).`}
                  </span>

                  <button
                    type="button"
                    className="primary-button"
                    disabled={
                      selectedImageIds.size === 0 ||
                      selectiveFiles.length === 0 ||
                      actionId !== null
                    }
                    onClick={() => void handleReplaceSelective()}
                    style={{
                      padding: '8px 18px',
                      fontWeight: 650,
                      cursor: selectedImageIds.size === 0 || selectiveFiles.length === 0 || actionId !== null ? 'not-allowed' : 'pointer',
                    }}
                  >
                    {actionId === uploadTarget.project_id
                      ? 'Replacing images...'
                      : `Replace ${selectedImageIds.size} Selected Image${selectedImageIds.size === 1 ? '' : 's'}`}
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="replace-dataset-options">
              <label>
                Upload type
                <select
                  value={uploadType}
                  onChange={e =>
                    setUploadType(e.target.value as typeof uploadType)
                  }
                >
                  <option value="multiple_files">Multiple files</option>
                  <option value="single_file">Single file</option>
                  <option value="zip">ZIP archive</option>
                  <option value="folder">Folder</option>
                </select>
              </label>

              <input
                ref={fileRef}
                type="file"
                multiple={uploadType !== 'single_file' && uploadType !== 'zip'}
                accept={uploadType === 'zip' ? '.zip' : 'image/*'}
                {...(
                  uploadType === 'folder'
                    ? { webkitdirectory: '', directory: '' } as any
                    : {}
                )}
                onChange={e => void handleUpload(e.currentTarget.files)}
              />
            </div>
          )}
        </div>
      )}

      {loading ? (
        <div className="dashboard-empty">Loading admin projects...</div>
      ) : projects.length === 0 ? (
        <div className="dashboard-empty">
          <div className="empty-state-icon">
            <FolderKanban size={25} />
          </div>
          <h3>No admin projects yet</h3>
          <p>Create a project and upload its dataset.</p>
          <button
            className="primary-button"
            type="button"
            onClick={() => setCreating(true)}
          >
            <Plus size={17} /> Create Project
          </button>
        </div>
      ) : (
        <div className="project-grid">
          {projects.map(project => (
            <article className="project-card" key={project.project_id}>
              <div className="project-card-header">
                <span className="project-icon">
                  <FolderKanban size={20} />
                </span>
                <span className="project-status">{project.status}</span>
              </div>

              <h3>{project.project_name}</h3>
              <p>
                {project.project_code} · {project.project_type.replaceAll('_', ' ')}
              </p>

              <div className="project-card-meta">
                <span>
                  <ImageIcon size={15} /> {project.file_count ?? 0} images
                </span>
                <span>
                  {project.dataset_table_status ?? project.dataset_status ?? '—'}
                </span>
              </div>

              <div className="project-card-actions">
                <button
                  type="button"
                  className="secondary-button share-work-button"
                  disabled={actionId !== null}
                  onClick={() => setSelectedProjectId(project.project_id)}
                >
                  <Share2 size={15} /> Share Work
                </button>

                <button
                  type="button"
                  className="secondary-button"
                  disabled={actionId !== null}
                  onClick={() => {
                    setUploadTarget(project)
                    setUploadMode('add-on')
                    setUploadType('multiple_files')
                  }}
                >
                  <Plus size={15} /> Add On
                </button>

                <button
                  type="button"
                  className="secondary-button"
                  disabled={actionId !== null}
                  onClick={() => {
                    setUploadTarget(project)
                    setUploadMode('replace')
                    setReplaceSubMode('all')
                    setUploadType('multiple_files')
                    setSelectedImageIds(new Set())
                    setSelectiveFiles([])
                    setError('')
                    setSuccessMessage('')
                  }}
                >
                  <Upload size={15} /> Replace
                </button>

                <button
                  type="button"
                  className="danger-button"
                  disabled={actionId !== null}
                  onClick={() => void deleteProject(project)}
                >
                  <Trash2 size={15} />
                  {actionId === project.project_id ? 'Working...' : 'Delete'}
                </button>
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  )
}