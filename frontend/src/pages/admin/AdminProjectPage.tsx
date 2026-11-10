import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ArrowLeft, FolderKanban, RefreshCw, Plus, Upload, Trash2,
  Image as ImageIcon, Share2,
} from 'lucide-react'

import ProjectsPage from '../projects/ProjectsPage'
import AdminShareWorkPage from './AdminShareWorkPage'
import '../../styles/AdminProjectPage.css'

const API_BASE = 'http://localhost:8000'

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
}

export default function AdminProjectPage({ onBack }: Props) {
  const [projects, setProjects] = useState<AdminProject[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [creating, setCreating] = useState(false)
  const [actionId, setActionId] = useState<number | null>(null)

  const [uploadMode, setUploadMode] = useState<'replace' | 'add-on'>('replace')
  const [uploadTarget, setUploadTarget] = useState<AdminProject | null>(null)
  const [uploadType, setUploadType] = useState<
    'multiple_files' | 'zip' | 'folder' | 'single_file'
  >('multiple_files')

  const fileRef = useRef<HTMLInputElement>(null)

  // Share Work navigation state
  const [selectedProjectId, setSelectedProjectId] = useState<number | null>(null)

  const loadProjects = useCallback(async () => {
    setLoading(true)
    setError('')

    try {
      const response = await fetch(`${API_BASE}/admin/projects/`, {
        credentials: 'include',
      })

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(result.detail || 'Could not load admin projects.')
      }

      setProjects(Array.isArray(result.projects) ? result.projects : [])
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load admin projects.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void loadProjects()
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
      setError(err instanceof Error ? err.message : 'Dataset operation failed.')
    } finally {
      setActionId(null)
      if (fileRef.current) fileRef.current.value = ''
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
      setError(err instanceof Error ? err.message : 'Could not delete project.')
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
          void loadProjects()
        }}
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
              onClick={() => setUploadTarget(null)}
            >
              Cancel
            </button>
          </div>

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
                    setUploadType('multiple_files')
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