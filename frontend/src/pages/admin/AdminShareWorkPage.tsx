import { useCallback, useEffect, useMemo, useState } from 'react'
import { Moon, Sun } from 'lucide-react'
import { TableViewWrapper } from '../../components/common/TableViewWrapper'
import { useAppTheme } from '../../utils/theme'
import '../../styles/AdminShareWorkPage.css'
import { API_BASE } from '../../config/api'

type Props = {
  projectId: number
  onBack: () => void
  onSessionExpired?: () => void
}

type Project = {
  admin_project_id: number
  project_name: string
  project_code: string
  total_images: number
}

type Stats = {
  total_images: number
  shared: number
  pending: number
  annotated: number
  unannotated: number
  annotators: number
}

type User = {
  user_id: number
  username: string
  email: string
  is_online: number | boolean
}

interface Assignment {
  assignment_id: number;
  username: string;
  user_id: number;
  email: string;
  start_sequence: number;
  end_sequence: number;
  image_count: number;
  annotated_count: number;
  unannotated_count: number;
  status: string;
}

type ShareData = {
  project: Project
  stats: Stats
  assignments: Assignment[]
}

export default function AdminShareWorkPage({ projectId, onBack, onSessionExpired }: Props) {
  const [theme, , toggleTheme] = useAppTheme()
  const [data, setData] = useState<ShareData | null>(null)
  const [users, setUsers] = useState<User[]>([])
  const [allocations, setAllocations] = useState<Record<number, number>>({})
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
const [releasingAssignmentId, setReleasingAssignmentId] =
  useState<number | null>(null);

const handleReleaseUnannotated = async (assignment: any) => {
  const count = Number(assignment.unannotated_count || 0);

  if (count <= 0) return;

  const confirmed = window.confirm(
    `Release ${count} unannotated images from ${assignment.username}?`
  );

  if (!confirmed) return;

  try {
    setReleasingAssignmentId(assignment.assignment_id);

    
const response = await fetch(
  `${API_BASE}/admin/projects/${projectId}/assignments/${assignment.assignment_id}/release-unannotated`,
  {
    method: "POST",
    credentials: "include",
  }
);

const responseText = await response.text();

let result: any = {};

if (responseText.trim()) {
  try {
    result = JSON.parse(responseText);
  } catch {
    throw new Error(
      `Invalid server response: ${responseText}`
    );
  }
}

if (!response.ok) {
  console.log("Release URL:", response.url);
  console.log("HTTP status:", response.status);
  console.log("Response:", responseText);

  throw new Error(
    `Release failed: ${response.status} - ${responseText}`
  );
}

alert(
  `${result.released_count ?? 0} images released successfully.`
);

await loadData();
  } catch (error) {
    console.error("Release error:", error);

    alert(
      error instanceof Error
        ? error.message
        : "Failed to release images."
    );
  } finally {
    setReleasingAssignmentId(null);
  }
};
  const request = useCallback(async (url: string, options?: RequestInit) => {
    const response = await fetch(`${API_BASE}${url}`, {
      credentials: 'include',
      ...options,
      headers: {
        ...(options?.headers || {}),
        ...(options?.body ? { 'Content-Type': 'application/json' } : {}),
      },
    })

    if (response.status === 401) {
      onSessionExpired?.()
    }

    const result = await response.json().catch(() => ({}))

    if (!response.ok) {
      throw new Error(result.detail || `Request failed (${response.status}).`)
    }

    return result
  }, [onSessionExpired])

  const loadData = useCallback(async (silent = false) => {
    if (!silent) {
      setLoading(true)
      setError('')
    }

    try {
      const [shareResult, userResult] = await Promise.all([
        request(`/admin/projects/${projectId}/share-work`),
        request(`/admin/projects/${projectId}/available-users`),
      ])

      // Guard against a response for a different project.
      if (Number(shareResult.project?.admin_project_id) !== projectId) {
        throw new Error('The server returned data for a different project.')
      }

      setData(shareResult)
      setUsers(Array.isArray(userResult.users) ? userResult.users : [])
      if (silent) setError('')
    } catch (err) {
      if (!silent) {
        setData(null)
        setUsers([])
        setError(err instanceof Error ? err.message : 'Unable to load Share Work.')
      }
    } finally {
      if (!silent) {
        setLoading(false)
      }
    }
  }, [projectId, request])

  useEffect(() => {
    setAllocations({})
    setSuccess('')
  }, [projectId])

  useEffect(() => {
    void loadData(false)

    const interval = window.setInterval(() => {
      void loadData(true)
    }, 10000)

    const onVisibility = () => {
      if (document.visibilityState === 'visible') {
        void loadData(true)
      }
    }
    document.addEventListener('visibilitychange', onVisibility)

    return () => {
      window.clearInterval(interval)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [loadData])

  const allocatedNow = useMemo(
    () => Object.values(allocations).reduce((sum, count) => sum + count, 0),
    [allocations]
  )

  // The backend's shared count is the number of allocated annotation-image rows.
  const remaining = data
    ? Math.max(data.stats.total_images - data.stats.shared, 0)
    : 0

  function updateAllocation(userId: number, rawValue: string) {
    const value = rawValue === '' ? 0 : Number(rawValue)

    setAllocations(current => ({
      ...current,
      [userId]: Number.isFinite(value)
        ? Math.max(0, Math.floor(value))
        : 0,
    }))
  }

  async function handleAssign() {
    if (!data) return

    const selected = Object.entries(allocations)
      .map(([userId, imageCount]) => ({
        user_id: Number(userId),
        image_count: imageCount,
      }))
      .filter(item => item.image_count > 0)

    if (selected.length === 0) {
      setError('Enter an image count for at least one annotator.')
      return
    }

    if (allocatedNow > remaining) {
      setError(`You can allocate only ${remaining} more images.`)
      return
    }

    setSaving(true)
    setError('')
    setSuccess('')

    try {
      await request(`/admin/projects/${projectId}/assign`, {
        method: 'POST',
        body: JSON.stringify({ allocations: selected }),
      })

      setAllocations({})
      setSuccess('Images assigned successfully.')
      await loadData()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Assignment failed.')
    } finally {
      setSaving(false)
    }
  }

  if (loading) {
    return (
      <main className="share-work-page">
        <button className="share-back-button" onClick={onBack}>
          ← Back to Projects
        </button>
        <p className="share-loading">
          Loading Share Work for project ID {projectId}...
        </p>
      </main>
    )
  }

  if (!data) {
    return (
      <main className="share-work-page">
        <button className="share-back-button" onClick={onBack}>
          ← Back to Projects
        </button>
        <p className="share-error">
          {error || `Project ${projectId} data unavailable.`}
        </p>
        <button className="share-refresh-button" onClick={() => void loadData()}>
          Retry
        </button>
      </main>
    )
  }

  const statCards = [
    { label: 'Total images', value: data.stats.total_images },
    { label: 'Shared', value: data.stats.shared },
    { label: 'Pending', value: data.stats.pending },
    { label: 'Annotated', value: data.stats.annotated },
    { label: 'Unannotated', value: data.stats.unannotated },
    { label: 'Annotators shared', value: data.stats.annotators },
  ]

  return (
    <main className="share-work-page">
      <header className="share-work-header">
        <div>
          <button className="share-back-button" onClick={onBack}>
            ← Back to Projects
          </button>

          <h1>Share Work</h1>
          <p>
            {data.project.project_name} · {data.project.project_code}
          </p>
          <small>Project ID: {data.project.admin_project_id}</small>
        </div>

        <div className="share-header-actions">
          <button type="button" className="share-refresh-button" onClick={toggleTheme}>
            {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
            <span>{theme === 'dark' ? 'Light mode' : 'Dark mode'}</span>
          </button>

          <button
            className="share-refresh-button"
            onClick={() => void loadData()}
            disabled={loading || saving}
          >
            Refresh
          </button>
        </div>
      </header>

      {error && (
        <div className="share-alert share-alert-error" role="alert">
          {error}
        </div>
      )}

      {success && (
        <div className="share-alert share-alert-success" role="status">
          {success}
        </div>
      )}

      <section className="share-stats-grid">
        {statCards.map(stat => (
          <article className="share-stat-card" key={stat.label}>
            <span>{stat.label}</span>
            <strong>{stat.value.toLocaleString()}</strong>
          </article>
        ))}
      </section>

      <section className="share-panel">
        <div className="share-panel-heading">
          <div>
            <h2>Assign images to annotators</h2>
            <p>
              Images are allocated in sequence order. Each new allocation
              starts after the previous active allocation.
            </p>
          </div>

          <div className="share-remaining">
            <strong>{remaining.toLocaleString()}</strong>
            <span>images remaining</span>
          </div>
        </div>

        <div className="share-allocation-summary">
          <span>New allocation: {allocatedNow.toLocaleString()} images</span>
          <span>
            Remaining after allocation:{' '}
            {Math.max(remaining - allocatedNow, 0).toLocaleString()}
          </span>
        </div>

        <TableViewWrapper title="Annotator Allocation">
          <table className="share-table">
            <thead>
              <tr>
                <th>Annotator</th>
                <th>User ID</th>
                <th>Email</th>
                <th>Online status</th>
                <th>Images to assign</th>
              </tr>
            </thead>

            <tbody>
              {users.map(user => {
                const isOnline = Boolean(user.is_online)

                return (
                  <tr key={user.user_id}>
                    <td className="share-user-name">{user.username}</td>
                    <td>{user.user_id}</td>
                    <td>{user.email}</td>
                    <td>
                      <span
                        className={
                          isOnline
                            ? 'share-status share-status-online'
                            : 'share-status share-status-offline'
                        }
                      >
                        {isOnline ? 'Online' : 'Offline'}
                      </span>
                    </td>
                    <td>
                      <input
                        className="share-count-input"
                        type="number"
                        min="0"
                        step="1"
                        max={remaining}
                        value={allocations[user.user_id] ?? ''}
                        placeholder="0"
                        disabled={saving || remaining === 0}
                        onChange={event =>
                          updateAllocation(user.user_id, event.target.value)
                        }
                      />
                    </td>
                  </tr>
                )
              })}

              {users.length === 0 && (
                <tr>
                  <td colSpan={5} className="share-empty">
                    No active annotators found.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </TableViewWrapper>

        <div className="share-submit-row">
          <button
            className="share-assign-button"
            onClick={() => void handleAssign()}
            disabled={
              saving ||
              allocatedNow <= 0 ||
              allocatedNow > remaining ||
              users.length === 0
            }
          >
            {saving ? 'Assigning...' : 'Assign Images'}
          </button>
        </div>
      </section>

     
<section className="share-panel">
  <div className="share-panel-heading">
    <div>
      <h2>Assignment history</h2>
      <p>Previously allocated image ranges for this project.</p>
    </div>
  </div>

  <TableViewWrapper title="Assignment History">
    <table className="share-table">
      <thead>
        <tr>
          <th>Annotator</th>
          <th>User ID</th>
          <th>Email</th>
          <th>Start sequence</th>
          <th>End sequence</th>
          <th>Image count</th>
          <th>Annotated</th>
          <th>Unannotated</th>
          <th>Status</th>
          <th>Action</th>
        </tr>
      </thead>

      <tbody>
        {data.assignments.map(assignment => (
          <tr key={assignment.assignment_id}>
            <td className="share-user-name">
              {assignment.username}
            </td>

            <td>{assignment.user_id}</td>
            <td>{assignment.email}</td>
            <td>{assignment.start_sequence}</td>
            <td>{assignment.end_sequence}</td>
            <td>{assignment.image_count}</td>
            <td>{assignment.annotated_count ?? 0}</td>
            <td>{assignment.unannotated_count ?? 0}</td>

            <td>
              <span className="share-status share-status-assigned">
                {assignment.status}
              </span>
            </td>

            <td>
              {assignment.unannotated_count > 0 ? (
                <button
                  type="button"
                  className="release-button"
                  onClick={() => handleReleaseUnannotated(assignment)}
                  disabled={releasingAssignmentId === assignment.assignment_id}
                >
                  {releasingAssignmentId === assignment.assignment_id
                    ? "Releasing..."
                    : `Release ${assignment.unannotated_count}`}
                </button>
              ) : (
                <span>—</span>
              )}
            </td>
          </tr>
        ))}

        {data.assignments.length === 0 && (
          <tr>
            <td colSpan={10} className="share-empty">
              No images have been assigned yet.
            </td>
          </tr>
        )}
      </tbody>
    </table>
  </TableViewWrapper>
</section>

    </main>
  )
}