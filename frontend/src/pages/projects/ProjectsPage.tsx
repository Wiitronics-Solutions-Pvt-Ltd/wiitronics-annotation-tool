import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
} from 'react'
import {
  FolderPlus,
  UploadCloud,
  ArrowRight,
  Image as ImageIcon,
  Plus,
} from 'lucide-react'
import { formatApiErrorMessage, handleApiResponse } from '../../utils/apiError'
import './ProjectUpload.css'
import { API_BASE } from '../../config/api'

type ProjectType =
  | 'object_detection'
  | 'classification'
  | 'segmentation'
  | string

type UploadType =
  | 'zip'
  | 'folder'
  | 'single_file'
  | 'multiple_files'

interface CreatedProject {
  project_id: number
  project_code: string
  dataset_code: string
  dataset_folder_name: string
  file_count: number
  status: string
}

interface ProjectsPageProps {
  onOpenProject: (projectId: number) => void
  apiEndpoint?: string
  showOpenProjectButton?: boolean
  onProjectCreated?: (project: CreatedProject) => void
}

export default function ProjectsPage({
  onOpenProject,
  apiEndpoint = '/projects/',
  showOpenProjectButton = true,
  onProjectCreated,
}: ProjectsPageProps) {
  const [projectName, setProjectName] = useState('')
  const [projectTypeList, setProjectTypeList] = useState<string[]>([
    'object_detection',
    'classification',
    'segmentation',
  ])
  const [projectType, setProjectType] =
    useState<ProjectType>('object_detection')
  const [showAddType, setShowAddType] = useState(false)
  const [newTypeName, setNewTypeName] = useState('')
  const [classList, setClassList] = useState<string[]>([
    'plates',
    'characters',
    'gloves',
    'helmet',
  ])
  const [className, setClassName] = useState<string>('plates')
  const [showAddClass, setShowAddClass] = useState(false)
  const [newClassName, setNewClassName] = useState('')

  const [classIndices, setClassIndices] = useState<Array<{
    class_id: number
    class_name: string
    class_index: number
  }>>([
    { class_id: 0, class_name: 'plates', class_index: 0 },
  ])
  const [showAddClassIndex, setShowAddClassIndex] = useState(false)
  const [newIndexClassName, setNewIndexClassName] = useState('')

  function handleAddClassIndex() {
    const clean = newIndexClassName.trim().toLowerCase().replace(/\s+/g, '_')
    if (!clean) return
    setClassIndices(prev => {
      const nextIdx = prev.length
      return [...prev, { class_id: nextIdx, class_name: clean, class_index: nextIdx }]
    })
    setShowAddClassIndex(false)
    setNewIndexClassName('')
  }

  function handleRemoveClassIndex(removeIdx: number) {
    setClassIndices(prev => {
      const filtered = prev.filter((_, idx) => idx !== removeIdx)
      if (filtered.length === 0) {
        return [{ class_id: 0, class_name: className, class_index: 0 }]
      }
      return filtered.map((item, idx) => ({
        ...item,
        class_id: idx,
        class_index: idx,
      }))
    })
  }
  const [uploadType, setUploadType] =
    useState<UploadType>('multiple_files')
  const [files, setFiles] = useState<File[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [created, setCreated] =
    useState<CreatedProject | null>(null)

  const fileInput = useRef<HTMLInputElement>(null)

  // Chromium-based browsers support selecting an entire folder
  // through the webkitdirectory attribute.
  useEffect(() => {
    const input = fileInput.current
    if (!input) return

    if (uploadType === 'folder') {
      input.setAttribute('webkitdirectory', '')
      input.setAttribute('directory', '')
    } else {
      input.removeAttribute('webkitdirectory')
      input.removeAttribute('directory')
    }
  }, [uploadType])

  function handleFiles(event: ChangeEvent<HTMLInputElement>) {
    setFiles(Array.from(event.target.files ?? []))
    setError('')
    setSuccess('')
    setCreated(null)
  }

  function changeUploadType(value: UploadType) {
    setUploadType(value)
    setFiles([])
    setError('')
    setSuccess('')
    setCreated(null)

    if (fileInput.current) {
      fileInput.current.value = ''
    }
  }

  async function handleSubmit(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault()
    setError('')
    setSuccess('')
    setCreated(null)

    const trimmedProjectName = projectName.trim()

    if (!trimmedProjectName) {
      setError('Please enter a project name.')
      return
    }

    if (!files.length) {
      setError('Please select a ZIP, folder, or image file.')
      return
    }

    if (uploadType === 'zip') {
      if (
        files.length !== 1 ||
        !files[0].name.toLowerCase().endsWith('.zip')
      ) {
        setError('Please select exactly one ZIP file.')
        return
      }
    }

    if (uploadType === 'single_file' && files.length !== 1) {
      setError('Please select exactly one image.')
      return
    }

    setBusy(true)

    try {
      const body = new FormData()
      body.append('project_name', trimmedProjectName)
      body.append('project_type', projectType)
      body.append('class_name', className)
      body.append('upload_type', uploadType)
      body.append('project_classes', JSON.stringify(classIndices))

      // No dataset_name is sent. The backend derives it from
      // the project name.
      for (const file of files) {
        const relativePath =
          'webkitRelativePath' in file &&
          typeof file.webkitRelativePath === 'string' &&
          file.webkitRelativePath
            ? file.webkitRelativePath
            : file.name

        body.append('files', file, relativePath)
      }

      const response = await fetch(`${API_BASE}${apiEndpoint}`, {
        method: 'POST',
        credentials: 'include',
        body,
      })

      const project = await handleApiResponse<CreatedProject>(
        response,
        'Project creation or upload failed.'
      )

      setCreated(project)
      setSuccess(
        'Project created and dataset uploaded successfully.',
      )

      if (onProjectCreated) {
        // Automatically transition back to projects list after brief delay or immediately
        setTimeout(() => {
          onProjectCreated(project)
        }, 500)
      }
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Project upload failed.'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="project-upload-page">
      <header className="project-upload-heading">
        <span className="project-upload-eyebrow">
          ANNOTATION WORKSPACE
        </span>
        <h1>Create a project</h1>
        <p>
          Set up your project, upload its dataset, and prepare
          for annotation.
        </p>
      </header>

      <form
        className="project-upload-card"
        onSubmit={handleSubmit}
      >
        <section className="project-upload-section">
          <h2>
            <FolderPlus size={20} /> Project details
          </h2>

          <label htmlFor="project-name">Project name</label>
          <input
            id="project-name"
            value={projectName}
            onChange={(event) =>
              setProjectName(event.target.value)
            }
            placeholder="e.g. Road Plate Annotation"
            maxLength={150}
            required
          />

          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <label htmlFor="project-type" style={{ margin: 0 }}>Project type</label>
            <button
              type="button"
              onClick={() => {
                setShowAddType(v => !v)
                setNewTypeName('')
              }}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                padding: '4px 9px',
                fontSize: 12,
                fontWeight: 600,
                color: 'var(--primary, #007d96)',
                background: 'var(--primary-soft, rgba(6, 182, 212, 0.12))',
                border: '1px solid rgba(6, 182, 212, 0.35)',
                borderRadius: 6,
                cursor: 'pointer',
              }}
              title="Add a new custom project type"
            >
              <Plus size={14} /> Add type
            </button>
          </div>

          {showAddType && (
            <div style={{ display: 'flex', gap: 6, marginBottom: 12, background: '#f8fafc', padding: 8, borderRadius: 8, border: '1px solid #cbd5e1' }}>
              <input
                type="text"
                placeholder="e.g. pose_estimation, ocr"
                value={newTypeName}
                onChange={e => setNewTypeName(e.target.value)}
                style={{ flex: 1, padding: '7px 10px', fontSize: 13, borderRadius: 6, border: '1px solid #cbd5e1', background: '#fff', color: '#1e293b' }}
                autoFocus
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault()
                    const clean = newTypeName.trim().toLowerCase().replace(/\s+/g, '_')
                    if (!clean) return
                    if (!projectTypeList.includes(clean)) {
                      setProjectTypeList(prev => [...prev, clean])
                    }
                    setProjectType(clean)
                    setShowAddType(false)
                    setNewTypeName('')
                  }
                }}
              />
              <button
                type="button"
                onClick={() => {
                  const clean = newTypeName.trim().toLowerCase().replace(/\s+/g, '_')
                  if (!clean) return
                  if (!projectTypeList.includes(clean)) {
                    setProjectTypeList(prev => [...prev, clean])
                  }
                  setProjectType(clean)
                  setShowAddType(false)
                  setNewTypeName('')
                }}
                style={{ padding: '7px 14px', fontSize: 12, fontWeight: 650, color: '#fff', background: 'var(--primary, #0086a3)', border: 'none', borderRadius: 6, cursor: 'pointer' }}
              >
                Save
              </button>
              <button
                type="button"
                onClick={() => { setShowAddType(false); setNewTypeName(''); }}
                style={{ padding: '7px 10px', fontSize: 12, color: '#64748b', background: '#f1f5f9', border: '1px solid #cbd5e1', borderRadius: 6, cursor: 'pointer' }}
              >
                Cancel
              </button>
            </div>
          )}

          <select
            id="project-type"
            value={projectType}
            onChange={(event) =>
              setProjectType(
                event.target.value,
              )
            }
          >
            {projectTypeList.map(item => (
              <option key={item} value={item}>
                {item.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}
              </option>
            ))}
          </select>
        </section>

        <section className="project-upload-section">
          <h2>
            <ImageIcon size={20} /> Annotation details
          </h2>

          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 }}>
            <label htmlFor="annotation-class" style={{ margin: 0 }}>
              Annotation class
            </label>
            <button
              type="button"
              onClick={() => {
                setShowAddClass(v => !v)
                setNewClassName('')
              }}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                padding: '4px 9px',
                fontSize: 12,
                fontWeight: 600,
                color: 'var(--primary, #007d96)',
                background: 'var(--primary-soft, rgba(6, 182, 212, 0.12))',
                border: '1px solid rgba(6, 182, 212, 0.35)',
                borderRadius: 6,
                cursor: 'pointer',
              }}
              title="Add a new custom annotation class"
            >
              <Plus size={14} /> Add class
            </button>
          </div>

          {showAddClass && (
            <div style={{ display: 'flex', gap: 6, marginBottom: 12, background: '#f8fafc', padding: 8, borderRadius: 8, border: '1px solid #cbd5e1' }}>
              <input
                type="text"
                placeholder="e.g. vehicle, number_plate"
                value={newClassName}
                onChange={e => setNewClassName(e.target.value)}
                style={{ flex: 1, padding: '7px 10px', fontSize: 13, borderRadius: 6, border: '1px solid #cbd5e1', background: '#fff', color: '#1e293b' }}
                autoFocus
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault()
                    const clean = newClassName.trim().toLowerCase().replace(/\s+/g, '_')
                    if (!clean) return
                    if (!classList.includes(clean)) {
                      setClassList(prev => [...prev, clean])
                    }
                    setClassName(clean)
                    setShowAddClass(false)
                    setNewClassName('')
                  }
                }}
              />
              <button
                type="button"
                onClick={() => {
                  const clean = newClassName.trim().toLowerCase().replace(/\s+/g, '_')
                  if (!clean) return
                  if (!classList.includes(clean)) {
                    setClassList(prev => [...prev, clean])
                  }
                  setClassName(clean)
                  setShowAddClass(false)
                  setNewClassName('')
                }}
                style={{ padding: '7px 14px', fontSize: 12, fontWeight: 650, color: '#fff', background: 'var(--primary, #0086a3)', border: 'none', borderRadius: 6, cursor: 'pointer' }}
              >
                Save
              </button>
              <button
                type="button"
                onClick={() => { setShowAddClass(false); setNewClassName(''); }}
                style={{ padding: '7px 10px', fontSize: 12, color: '#64748b', background: '#f1f5f9', border: '1px solid #cbd5e1', borderRadius: 6, cursor: 'pointer' }}
              >
                Cancel
              </button>
            </div>
          )}

          <select
            id="annotation-class"
            value={className}
            onChange={(event) => {
              const val = event.target.value
              setClassName(val)
              setClassIndices(prev => {
                if (prev.length === 1 && (prev[0].class_name === className || prev[0].class_name === 'plates')) {
                  return [{ class_id: 0, class_name: val, class_index: 0 }]
                }
                return prev
              })
            }}
          >
            {classList.map(item => (
              <option key={item} value={item}>
                {item.charAt(0).toUpperCase() + item.slice(1).replace(/_/g, ' ')}
              </option>
            ))}
          </select>

          {/* Project Classes / Indices for Annotations */}
          <div style={{ marginTop: 22, paddingTop: 16, borderTop: '1px dashed #cbd5e1' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
              <div>
                <label style={{ margin: 0, fontWeight: 700, fontSize: 13.5, color: '#1e293b' }}>
                  Project classes (class index & label)
                </label>
                <div style={{ fontSize: 12, color: '#64748b', marginTop: 2 }}>
                  Assigns class IDs (0, 1, 2...)
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  setShowAddClassIndex(v => !v)
                  setNewIndexClassName('')
                }}
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 4,
                  padding: '4px 10px',
                  fontSize: 12,
                  fontWeight: 600,
                  color: 'var(--primary, #007d96)',
                  background: 'var(--primary-soft, rgba(6, 182, 212, 0.12))',
                  border: '1px solid rgba(6, 182, 212, 0.35)',
                  borderRadius: 6,
                  cursor: 'pointer',
                }}
                title="Add a new class index"
              >
                <Plus size={14} /> Add class index
              </button>
            </div>

            {showAddClassIndex && (
              <div style={{ display: 'flex', gap: 6, marginBottom: 12, background: '#f8fafc', padding: 8, borderRadius: 8, border: '1px solid #cbd5e1' }}>
                <span style={{ display: 'flex', alignItems: 'center', padding: '0 10px', fontSize: 12, fontWeight: 700, color: 'var(--primary, #007d96)', background: 'var(--primary-soft, rgba(6, 182, 212, 0.14))', borderRadius: 6 }}>
                  Index {classIndices.length}
                </span>
                <input
                  type="text"
                  placeholder="e.g. characters, others, IND"
                  value={newIndexClassName}
                  onChange={e => setNewIndexClassName(e.target.value)}
                  style={{ flex: 1, padding: '7px 10px', fontSize: 13, borderRadius: 6, border: '1px solid #cbd5e1', background: '#fff', color: '#1e293b' }}
                  autoFocus
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault()
                      handleAddClassIndex()
                    }
                  }}
                />
                <button
                  type="button"
                  onClick={handleAddClassIndex}
                  style={{ padding: '7px 14px', fontSize: 12, fontWeight: 650, color: '#fff', background: 'var(--primary, #0086a3)', border: 'none', borderRadius: 6, cursor: 'pointer' }}
                >
                  Save
                </button>
                <button
                  type="button"
                  onClick={() => { setShowAddClassIndex(false); setNewIndexClassName(''); }}
                  style={{ padding: '7px 10px', fontSize: 12, color: '#64748b', background: '#f1f5f9', border: '1px solid #cbd5e1', borderRadius: 6, cursor: 'pointer' }}
                >
                  Cancel
                </button>
              </div>
            )}

            <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 8 }}>
              {classIndices.map((item, idx) => (
                <div
                  key={idx}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '8px 12px',
                    borderRadius: 8,
                    background: '#f8fafc',
                    border: '1px solid #e2e8f0',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <span
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        width: 26,
                        height: 26,
                        borderRadius: 6,
                        background: 'var(--primary-soft, rgba(6, 182, 212, 0.14))',
                        color: 'var(--primary, #007d96)',
                        fontWeight: 700,
                        fontSize: 12.5,
                      }}
                    >
                      {item.class_index}
                    </span>
                    <span style={{ fontSize: 13.5, fontWeight: 600, color: '#1e293b' }}>
                      {item.class_name}
                    </span>
                  </div>

                  {classIndices.length > 1 && (
                    <button
                      type="button"
                      onClick={() => handleRemoveClassIndex(idx)}
                      style={{
                        padding: '3px 8px',
                        fontSize: 12,
                        fontWeight: 700,
                        color: '#ef4444',
                        background: '#fee2e2',
                        border: 'none',
                        borderRadius: 4,
                        cursor: 'pointer',
                      }}
                      title="Remove class index"
                    >
                      ✕
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>
        </section>

        <section className="project-upload-section">
          <h2>
            <UploadCloud size={20} /> Upload dataset
          </h2>

          <label htmlFor="upload-type">
            How do you want to upload?
          </label>
          <select
            id="upload-type"
            value={uploadType}
            onChange={(event) =>
              changeUploadType(
                event.target.value as UploadType,
              )
            }
          >
            <option value="multiple_files">
              Multiple image files
            </option>
            <option value="single_file">
              One image file
            </option>
            <option value="zip">ZIP archive</option>
            <option value="folder">Folder of images</option>
          </select>

          <input
            ref={fileInput}
            className="project-file-input"
            type="file"
            accept={
              uploadType === 'zip'
                ? '.zip,application/zip'
                : uploadType === 'folder'
                  ? '.jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff'
                  : '.jpg,.jpeg,.png,.webp,.bmp,.tif,.tiff'
            }
            multiple={
              uploadType === 'folder' ||
              uploadType === 'multiple_files'
            }
            onChange={handleFiles}
            required
          />

          <p className="project-file-hint">
            {files.length
              ? `${files.length} file(s) selected`
              : 'Choose your dataset. Files will be uploaded to the configured Google Drive location.'}
          </p>

          {files.length > 0 && (
            <ul className="project-file-list">
              {files.slice(0, 5).map((file, index) => (
                <li key={`${file.name}-${index}`}>
                  {file.name} —{' '}
                  {(file.size / 1024).toFixed(1)} KB
                </li>
              ))}
              {files.length > 5 && (
                <li>And {files.length - 5} more files</li>
              )}
            </ul>
          )}
        </section>

        {error && (
          <p className="project-upload-error" role="alert">
            {error}
          </p>
        )}

        {success && (
          <p
            className="project-upload-success"
            role="status"
          >
            {success}
          </p>
        )}

        <button
          className="project-upload-submit"
          type="submit"
          disabled={busy}
        >
          {busy
            ? 'Creating project and uploading…'
            : 'Create project and upload dataset'}
          {!busy && <ArrowRight size={18} />}
        </button>
      </form>

      {created && (
        <section className="project-upload-result">
          <h2>Project ready for annotation</h2>
          <p>Project ID: {created.project_code}</p>
          <p>Database ID: {created.project_id}</p>
          <p>Dataset: {created.dataset_code}</p>
          <p>Files uploaded: {created.file_count}</p>
          <p>Drive folder: {created.dataset_folder_name}</p>

          {showOpenProjectButton && (
            <button
              className="project-upload-submit"
              type="button"
              onClick={() => onOpenProject(created.project_id)}
            >
              Open annotation environment{' '}
              <ArrowRight size={18} />
            </button>
          )}
        </section>
      )}
    </main>
  )
}