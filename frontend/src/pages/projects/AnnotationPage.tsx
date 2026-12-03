
import { useEffect, useState } from 'react'
import { ArrowLeft, Image as ImageIcon, Tags } from 'lucide-react'
import './ProjectUpload.css'
import { API_BASE } from '../../config/api'

interface AnnotationPageProps {
  projectId: number
  onBack: () => void
}

interface ProjectInfo {
  project_id: number
  project_name: string
  project_type: string
  status: string
}

export default function AnnotationPage({
  projectId,
  onBack,
}: AnnotationPageProps) {
  const [project, setProject] = useState<ProjectInfo | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false

    async function loadProject() {
      try {
        const response = await fetch(`${API_BASE}/projects/${projectId}`, {
          credentials: 'include',
        })

        const result = await response.json().catch(() => ({}))

        if (!response.ok) {
          throw new Error(result.detail || 'Could not load this project.')
        }

        if (!cancelled) setProject(result)
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Project load failed.')
        }
      }
    }

    void loadProject()

    return () => {
      cancelled = true
    }
  }, [projectId])

  return (
    <main className="project-upload-page">
      <button
        type="button"
        className="project-upload-submit"
        onClick={onBack}
      >
        <ArrowLeft size={18} /> Back to projects
      </button>

      {error && <p className="project-upload-error">{error}</p>}

      {project ? (
        <>
          <header className="project-upload-heading">
            <span className="project-upload-eyebrow">ANNOTATION ENVIRONMENT</span>
            <h1>{project.project_name}</h1>
            <p>Project ID: {project.project_id}</p>
          </header>

          <section className="project-upload-result">
            <h2><ImageIcon size={20} /> Dataset workspace</h2>
            <p>
              Project status: <strong>{project.status}</strong>
            </p>
            <p>Project type: {project.project_type}</p>
            <p>
              The project and dataset are registered. The next step is loading
              the dataset images and implementing the annotation canvas.
            </p>
            <p><Tags size={16} /> Annotation tools will be added here.</p>
          </section>
        </>
      ) : !error ? (
        <p>Loading project...</p>
      ) : null}
    </main>
  )
}
