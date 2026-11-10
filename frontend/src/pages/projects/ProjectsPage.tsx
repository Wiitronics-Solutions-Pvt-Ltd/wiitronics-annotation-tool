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
} from 'lucide-react'
import './ProjectUpload.css'

const API_BASE = 'http://localhost:8000'

type ProjectType =
  | 'object_detection'
  | 'classification'
  | 'segmentation'

type UploadType =
  | 'zip'
  | 'folder'
  | 'single_file'
  | 'multiple_files'

type AnnotationClass =
  | 'plates'
  | 'characters'
  | 'gloves'
  | 'helmet'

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
}

export default function ProjectsPage({
  onOpenProject,
  apiEndpoint = '/projects/',
  showOpenProjectButton = true,
}: ProjectsPageProps) {
  const [projectName, setProjectName] = useState('')
  const [projectType, setProjectType] =
    useState<ProjectType>('object_detection')
  const [className, setClassName] =
    useState<AnnotationClass>('plates')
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

      const result = await response.json().catch(() => ({}))

      if (!response.ok) {
        const detail =
          typeof result.detail === 'string'
            ? result.detail
            : 'Project creation or upload failed.'

        throw new Error(detail)
      }

      const project = result as CreatedProject

      setCreated(project)
      setSuccess(
        'Project created and dataset uploaded successfully.',
      )
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Project upload failed. Check the backend terminal.',
      )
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

          <label htmlFor="project-type">Project type</label>
          <select
            id="project-type"
            value={projectType}
            onChange={(event) =>
              setProjectType(
                event.target.value as ProjectType,
              )
            }
          >
            <option value="object_detection">
              Object detection
            </option>
            <option value="classification">
              Image classification
            </option>
            <option value="segmentation">
              Image segmentation
            </option>
          </select>
        </section>

        <section className="project-upload-section">
          <h2>
            <ImageIcon size={20} /> Annotation details
          </h2>

          <label htmlFor="annotation-class">
            Annotation class
          </label>
          <select
            id="annotation-class"
            value={className}
            onChange={(event) =>
              setClassName(
                event.target.value as AnnotationClass,
              )
            }
          >
            <option value="plates">Plates</option>
            <option value="characters">Characters</option>
            <option value="gloves">Gloves</option>
            <option value="helmet">Helmet</option>
          </select>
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