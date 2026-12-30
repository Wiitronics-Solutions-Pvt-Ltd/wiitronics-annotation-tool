import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity,
  ArrowLeft,
  Award,
  BarChart3,
  CheckCircle2,
  Cloud,
  Cpu,
  Download,
  FileSpreadsheet,
  FolderCheck,
  GitCompare,
  HardDrive,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  UploadCloud,
} from 'lucide-react'
import { API_BASE } from '../../config/api'
import { formatApiErrorMessage } from '../../utils/apiError'
import '../../styles/AdminProjectPage.css'
import '../../styles/AdminTrainingPage.css'

interface ClassSchemaItem {
  class_index: number
  class_name: string
}

interface BestVersionSummary {
  version_id: number
  version_number: number
  version_tag: string
  engine_type: string
  training_mode: string
  model_variant: string | null
  device_mode: string | null
  map50: number | null
  map50_95: number | null
  accuracy: number | null
  latency_ms: number | null
  total_images: number | null
  cumulative_images: number | null
  completed_at: string | null
}

interface TrainingClassCard {
  class_name: string
  class_schema: ClassSchemaItem[]
  project_count: number
  total_project_images: number
  annotated_project_images: number
  version_count: number
  regression_pool_count: number
  best_version?: BestVersionSummary | null
  latest_version: {
    version_id: number
    version_number: number
    version_tag: string
    engine_type?: string
    training_mode?: string
    total_images: number
    cumulative_images?: number
    map50: number | null
    accuracy: number | null
    latency_ms: number | null
    status: string
    created_at: string | null
  } | null
}

interface HardwareInfo {
  cuda_available: boolean
  gpu_name: string | null
  cpu_count: number
  cloud_supported?: boolean
  kaggle_configured?: boolean
}

interface TrainingVersionRow {
  version_id: number
  class_name: string
  version_number: number
  version_tag: string
  engine_type: string
  training_mode: string
  parent_version_id: number | null
  total_images: number
  new_images_count: number
  cumulative_images: number
  train_count: number
  val_count: number
  test_count: number
  train_pct: number
  val_pct: number
  test_pct: number
  epochs: number
  imgsz: number
  model_variant: string
  precision_mode: string
  output_format?: string
  color_mode?: string
  device_mode: string
  status: string
  progress_pct: number
  status_message: string | null
  live_log?: string | null
  remote_pid?: number | null
  remote_cuda_host?: string | null
  accuracy: number | null
  precision_score: number | null
  recall_score: number | null
  map50: number | null
  map50_95: number | null
  latency_ms: number | null
  regression_sample_count: number
  drive_folder_path: string | null
  drive_bundle_file_id?: string | null
  drive_script_file_id?: string | null
  drive_last_model_file_id: string | null
  drive_log_file_id: string | null
  drive_excel_file_id: string | null
  drive_onnx_file_id: string | null
  error_message: string | null
  created_at: string | null
  completed_at: string | null
}

interface RegressionSlice {
  source_version_id: number
  source_version_number: number
  version_tag: string
  sample_count: number
  accuracy?: number
  precision_score?: number
  recall_score?: number
  map50?: number
  map50_95?: number
}

interface RegressionRunRow {
  run_id?: number
  version_id: number
  version_tag: string
  pool_total_images: number
  accuracy: number | null
  precision_score: number | null
  recall_score: number | null
  map50: number | null
  map50_95: number | null
  latency_ms: number | null
  avg_confidence: number | null
  total_detections: number
  slice_breakdown_json?: RegressionSlice[]
  slice_breakdown?: RegressionSlice[]
}

interface ClassTrainingDetail {
  class_name: string
  classes: ClassSchemaItem[]
  project_count: number
  total_project_images: number
  annotated_project_images: number
  projects: Array<{
    project_id: number
    project_code: string
    project_name: string
    total_images: number
    annotated_images: number
    status: string
  }>
  drive_stats: {
    folder_found: boolean
    folder_path: string
    images_count: number
    labels_count: number
    paired_count: number
    new_untrained_count?: number
  }
  hardware: HardwareInfo
  versions: TrainingVersionRow[]
  best_version?: BestVersionSummary | null
  regression_pool: {
    total_samples: number
    slices: RegressionSlice[]
  }
  regression_runs: RegressionRunRow[]
}

interface VisualTestResponse {
  class_name: string
  total_images: number
  versions: Array<{
    version_id: number
    version_tag: string
    engine_type?: string
    total_detections: number
    avg_confidence: number
    avg_inference_ms: number
  }>
  images: Array<{
    filename: string
    width: number
    height: number
    image_base64: string
    results_by_version: Array<{
      version_id: number
      version_tag: string
      inference_ms: number
      detection_count: number
      avg_confidence: number
      detections: Array<{
        class_id: number
        class_name: string
        confidence: number
        box: number[]
        yolo: [number, number, number, number]
      }>
    }>
  }>
}

type EngineType = 'ultralytics' | 'apache_yolox'
type TrainingMode = 'baseline' | 'incremental'
type DeviceMode = 'cpu' | 'gpu' | 'cloud' | 'remote_cuda' | 'kaggle'
type StudioSubTab = 'train' | 'regression' | 'visual_test'

type Props = {
  onBack: () => void
  onSessionExpired?: () => void
}

const ULTRALYTICS_VARIANTS = [
  { value: 'yolo11n', label: 'YOLO11 Nano (Fastest)' },
  { value: 'yolo11s', label: 'YOLO11 Small (Balanced)' },
  { value: 'yolo11m', label: 'YOLO11 Medium (Accurate)' },
  { value: 'yolo11l', label: 'YOLO11 Large' },
  { value: 'yolo11x', label: 'YOLO11 XLarge' },
  { value: 'yolov8n', label: 'YOLOv8 Nano' },
  { value: 'yolov8s', label: 'YOLOv8 Small' },
  { value: 'yolov8m', label: 'YOLOv8 Medium' },
]

const APACHE_YOLOX_VARIANTS = [
  { value: 'nano', label: 'YOLOX-Nano (Lightweight / Jetson)' },
  { value: 'tiny', label: 'YOLOX-Tiny (Fast Edge)' },
  { value: 'small', label: 'YOLOX-S Small (Balanced)' },
  { value: 'medium', label: 'YOLOX-M Medium (Accurate)' },
  { value: 'large', label: 'YOLOX-L Large' },
  { value: 'xlarge', label: 'YOLOX-X XLarge' },
]

function formatShortTimestamp(iso: string | null | undefined): string {
  if (!iso) return '—'
  const dt = new Date(iso)
  if (Number.isNaN(dt.getTime())) return iso
  return dt.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function engineLabel(engineType: string | undefined): string {
  return engineType === 'apache_yolox' ? 'Apache-2.0 YOLOX' : 'Ultralytics'
}

interface ChartPoint {
  key: string | number
  label: string
  subLabel?: string
  map50: number | null
  accuracy: number | null
  map50_95: number | null
  isBest?: boolean
}

function PerformanceTimelineChart({
  points,
  emptyMessage,
}: {
  points: ChartPoint[]
  emptyMessage: string
}) {
  if (!points.length) {
    return (
      <p style={{ color: 'var(--admin-muted)', fontSize: 13 }}>
        {emptyMessage}
      </p>
    )
  }

  const width = Math.max(580, points.length * 145)
  const height = 265
  const padL = 48
  const padR = 28
  const padT = 26
  const padB = 54
  const innerW = width - padL - padR
  const innerH = height - padT - padB

  const xPos = (idx: number) =>
    points.length === 1 ? padL + innerW / 2 : padL + (idx / (points.length - 1)) * innerW
  const yPos = (pct: number) => padT + innerH - (Math.max(0, Math.min(100, pct)) / 100) * innerH

  const buildPath = (getter: (p: ChartPoint) => number | null) =>
    points
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xPos(i).toFixed(1)} ${yPos(getter(p) ?? 0).toFixed(1)}`)
      .join(' ')

  return (
    <div className="train-chart-box">
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', maxHeight: 285 }}>
        {[0, 25, 50, 75, 100].map(tick => {
          const y = yPos(tick)
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="rgba(148,163,184,0.22)" strokeDasharray="4 4" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="11" fill="#94a3b8">
                {tick}%
              </text>
            </g>
          )
        })}

        {points.length > 1 && (
          <>
            <path d={buildPath(p => p.map50)} fill="none" stroke="#06b6d4" strokeWidth="3" />
            <path d={buildPath(p => p.accuracy)} fill="none" stroke="#10b981" strokeWidth="2.5" strokeDasharray="5 3" />
            <path d={buildPath(p => p.map50_95)} fill="none" stroke="#8b5cf6" strokeWidth="2" />
          </>
        )}

        {points.map((p, idx) => {
          const x = xPos(idx)
          const ym = yPos(p.map50 ?? 0)
          const ya = yPos(p.accuracy ?? 0)
          return (
            <g key={p.key}>
              {p.isBest && (
                <circle cx={x} cy={ym} r="10.5" fill="rgba(245, 158, 11, 0.22)" stroke="#f59e0b" strokeWidth="2" />
              )}
              <circle cx={x} cy={ym} r="5.5" fill={p.isBest ? '#f59e0b' : '#06b6d4'} />
              <circle cx={x} cy={ya} r="4.5" fill="#10b981" />
              <text x={x} y={ym - (p.isBest ? 14 : 10)} textAnchor="middle" fontSize="11" fontWeight="700" fill={p.isBest ? '#f59e0b' : '#06b6d4'}>
                {p.isBest ? '★ ' : ''}{p.map50 ?? 0}%
              </text>
              <text x={x} y={height - 24} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#94a3b8">
                {p.label}
              </text>
              {p.subLabel && (
                <text x={x} y={height - 9} textAnchor="middle" fontSize="10" fill="#64748b">
                  {p.subLabel}
                </text>
              )}
            </g>
          )
        })}
      </svg>

      <div style={{ display: 'flex', gap: 18, justifyContent: 'center', fontSize: 12, color: 'var(--admin-muted)', flexWrap: 'wrap' }}>
        <span><strong style={{ color: '#06b6d4' }}>● mAP50 (%)</strong></span>
        <span><strong style={{ color: '#10b981' }}>● Accuracy / F1 (%)</strong></span>
        <span><strong style={{ color: '#8b5cf6' }}>● mAP50-95 (%)</strong></span>
        <span><strong style={{ color: '#f59e0b' }}>★ Best Performing Version</strong></span>
      </div>
    </div>
  )
}

export default function AdminTrainingPage({ onBack, onSessionExpired }: Props) {
  const [classes, setClasses] = useState<TrainingClassCard[]>([])
  const [loadingList, setLoadingList] = useState(true)
  const [selectedClassName, setSelectedClassName] = useState<string | null>(null)
  const [detail, setDetail] = useState<ClassTrainingDetail | null>(null)
  const [loadingDetail, setLoadingDetail] = useState(false)
  const [subTab, setSubTab] = useState<StudioSubTab>('train')

  const [error, setError] = useState('')
  const [statusMessage, setStatusMessage] = useState('')

  // Training form controls
  const [engineType, setEngineType] = useState<EngineType>('apache_yolox')
  const [trainingMode, setTrainingMode] = useState<TrainingMode>('baseline')
  const [trainPct, setTrainPct] = useState(80)
  const [valPct, setValPct] = useState(10)
  const [testPct, setTestPct] = useState(10)
  const [epochs, setEpochs] = useState(25)
  const [imgsz, setImgsz] = useState(640)
  const [modelVariant, setModelVariant] = useState('medium')
  const [precisionMode, setPrecisionMode] = useState<'fp32' | 'fp16'>('fp32')
  const [outputFormat, setOutputFormat] = useState<'pt' | 'onnx' | 'both'>('pt')
  const [colorMode, setColorMode] = useState<'rgb' | 'grayscale'>('rgb')
  const [resumeFromLast, setResumeFromLast] = useState(true)
  const [reconnecting, setReconnecting] = useState(false)
  const [deviceMode, setDeviceMode] = useState<DeviceMode>('cpu')
  const [cudaHost, setCudaHost] = useState('192.168.1.151')
  const [cudaUsername, setCudaUsername] = useState('wiitronics')
  const [cudaPassword, setCudaPassword] = useState('')
  const [kaggleUsername, setKaggleUsername] = useState('')
  const [kaggleKey, setKaggleKey] = useState('')
  const [regressionSampleCount, setRegressionSampleCount] = useState(400)
  const [showDeviceConfirm, setShowDeviceConfirm] = useState(false)
  const [startingTrain, setStartingTrain] = useState(false)
  const [activeJob, setActiveJob] = useState<TrainingVersionRow | null>(null)

  // Cloud import uploads keyed per version_id
  const [uploadingCloudId, setUploadingCloudId] = useState<number | null>(null)
  const [cloudBestFiles, setCloudBestFiles] = useState<Record<number, File | null>>({})
  const [cloudLastFiles, setCloudLastFiles] = useState<Record<number, File | null>>({})
  const [cloudLogFiles, setCloudLogFiles] = useState<Record<number, File | null>>({})
  const [cloudMetricsFiles, setCloudMetricsFiles] = useState<Record<number, File | null>>({})
  const [cloudOnnxFiles, setCloudOnnxFiles] = useState<Record<number, File | null>>({})

  // Regression benchmark & visual test controls
  const [selectedRegVersionIds, setSelectedRegVersionIds] = useState<number[]>([])
  const [runningRegBench, setRunningRegBench] = useState(false)
  const [visualUsePool, setVisualUsePool] = useState(true)
  const [visualPoolLimit, setVisualPoolLimit] = useState(6)
  const [visualConf, setVisualConf] = useState(0.25)
  const [visualFiles, setVisualFiles] = useState<File[]>([])
  const [runningVisual, setRunningVisual] = useState(false)
  const [visualResult, setVisualResult] = useState<VisualTestResponse | null>(null)
  const [activeVisualImgIdx, setActiveVisualImgIdx] = useState(0)
  const visualFileRef = useRef<HTMLInputElement>(null)

  const loadClasses = useCallback(async () => {
    setLoadingList(true)
    setError('')
    try {
      const res = await fetch(`${API_BASE}/admin/training/classes`, { credentials: 'include' })
      if (res.status === 401) {
        onSessionExpired?.()
        return
      }
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || 'Could not load training classes.')
      setClasses(Array.isArray(data.classes) ? data.classes : [])
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Could not load annotation classes.'))
    } finally {
      setLoadingList(false)
    }
  }, [onSessionExpired])

  const loadClassDetail = useCallback(async (className: string, refreshDrive = true) => {
    setLoadingDetail(true)
    setError('')
    try {
      const res = await fetch(
        `${API_BASE}/admin/training/classes/${encodeURIComponent(className)}?refresh_drive=${refreshDrive}`,
        { credentials: 'include' },
      )
      if (res.status === 401) {
        onSessionExpired?.()
        return
      }
      const data = (await res.json().catch(() => ({}))) as ClassTrainingDetail & { detail?: string }
      if (!res.ok) throw new Error(data.detail || 'Could not load training details.')
      setDetail(data)

      const completedIds = (data.versions || [])
        .filter(v => v.status === 'completed')
        .map(v => v.version_id)
      setSelectedRegVersionIds(completedIds)

      const running = (data.versions || []).find(v => v.status === 'queued' || v.status === 'running')
      setActiveJob(running ?? null)

      if (data.hardware?.cuda_available) {
        setDeviceMode('gpu')
      }
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Could not load class training studio.'))
    } finally {
      setLoadingDetail(false)
    }
  }, [onSessionExpired])

  useEffect(() => {
    void loadClasses()
  }, [loadClasses])

  useEffect(() => {
    if (!activeJob || !selectedClassName) return
    const timer = window.setInterval(() => {
      void (async () => {
        try {
          const res = await fetch(`${API_BASE}/admin/training/jobs/${activeJob.version_id}`, {
            credentials: 'include',
          })
          if (!res.ok) return
          const job = (await res.json()) as TrainingVersionRow
          setActiveJob(job)
          if (job.status === 'completed' || job.status === 'failed') {
            setActiveJob(null)
            if (job.status === 'completed') {
              setStatusMessage(
                `${job.version_tag} completed and saved to Google Drive (${job.drive_folder_path || 'train_model'}).`,
              )
            } else {
              setError(job.error_message || 'Training failed.')
            }
            await loadClassDetail(selectedClassName, false)
          }
        } catch (err) {
          console.warn('Training status poll error:', err)
        }
      })()
    }, 2500)
    return () => window.clearInterval(timer)
  }, [activeJob, selectedClassName, loadClassDetail])

  const completedVersions = useMemo(
    () => (detail?.versions || []).filter(v => v.status === 'completed'),
    [detail],
  )

  const completedSameEngine = useMemo(
    () => completedVersions.filter(v => (v.engine_type || 'ultralytics') === engineType),
    [completedVersions, engineType],
  )

  const canIncremental =
    completedSameEngine.length > 0 && (detail?.drive_stats.new_untrained_count ?? 0) >= 2

  useEffect(() => {
    if (trainingMode === 'incremental' && !canIncremental) {
      setTrainingMode('baseline')
    }
  }, [trainingMode, canIncremental])

  const handleEngineChange = (nextEngine: EngineType) => {
    setEngineType(nextEngine)
    setModelVariant(nextEngine === 'apache_yolox' ? 'medium' : 'yolo11m')
    setShowDeviceConfirm(false)
  }

  const openClassStudio = (cname: string) => {
    setSelectedClassName(cname)
    setSubTab('train')
    setVisualResult(null)
    setStatusMessage('')
    setShowDeviceConfirm(false)
    void loadClassDetail(cname, true)
  }

  const handleConfirmAndStartTraining = async () => {
    if (!selectedClassName) return
    if (trainPct + valPct + testPct !== 100) {
      setError('Train, Validation, and Test percentages must total 100%.')
      return
    }
    setStartingTrain(true)
    setError('')
    setStatusMessage('')
    try {
      const res = await fetch(
        `${API_BASE}/admin/training/classes/${encodeURIComponent(selectedClassName)}/start`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'include',
          body: JSON.stringify({
            engine_type: engineType,
            training_mode: trainingMode,
            train_pct: trainPct,
            val_pct: valPct,
            test_pct: testPct,
            epochs,
            imgsz,
            model_variant: modelVariant,
            precision_mode: precisionMode,
            output_format: outputFormat,
            color_mode: colorMode,
            resume_from_last: resumeFromLast,
            device_mode: deviceMode,
            device_confirmed: true,
            regression_sample_count: regressionSampleCount,
            ...(deviceMode === 'remote_cuda'
              ? {
                  cuda_host: cudaHost.trim(),
                  cuda_username: cudaUsername.trim(),
                  cuda_password: cudaPassword,
                }
              : {}),
            ...(deviceMode === 'kaggle'
              ? {
                  kaggle_username: kaggleUsername.trim() || undefined,
                  kaggle_key: kaggleKey.trim() || undefined,
                }
              : {}),
          }),
        },
      )
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || 'Could not start training.')
      setShowDeviceConfirm(false)

      if (data.cloud_bundle_ready) {
        setStatusMessage(
          `Colab Drive package ready for ${data.version_tag}. Copy the Colab cell below, run on Colab GPU, then click Sync Results from Drive.`,
        )
      } else {
        setStatusMessage(`Started ${data.version_tag} (${engineLabel(engineType)}) on ${deviceMode.toUpperCase()}...`)
      }
      await loadClassDetail(selectedClassName, false)
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Could not launch training.'))
    } finally {
      setStartingTrain(false)
    }
  }

  const handleImportCloudResults = async (versionId: number, versionTag: string) => {
    if (!selectedClassName) return
    const bestFile = cloudBestFiles[versionId]
    if (!bestFile) {
      setError(`Please select best.pt for ${versionTag} before importing.`)
      return
    }
    setUploadingCloudId(versionId)
    setError('')
    setStatusMessage('')
    const formData = new FormData()
    formData.append('best_model', bestFile, bestFile.name)
    if (cloudLastFiles[versionId]) {
      formData.append('last_model', cloudLastFiles[versionId] as File, (cloudLastFiles[versionId] as File).name)
    }
    if (cloudLogFiles[versionId]) {
      formData.append('train_log', cloudLogFiles[versionId] as File, (cloudLogFiles[versionId] as File).name)
    }
    if (cloudMetricsFiles[versionId]) {
      formData.append('metrics_json', cloudMetricsFiles[versionId] as File, (cloudMetricsFiles[versionId] as File).name)
    }
    if (cloudOnnxFiles[versionId]) {
      formData.append('onnx_model', cloudOnnxFiles[versionId] as File, (cloudOnnxFiles[versionId] as File).name)
    }

    try {
      const res = await fetch(`${API_BASE}/admin/training/jobs/${versionId}/cloud-import`, {
        method: 'POST',
        credentials: 'include',
        body: formData,
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || 'Could not import cloud results.')
      setStatusMessage(`${versionTag} cloud results evaluated, Excel benchmark generated & uploaded to Drive!`)
      await loadClassDetail(selectedClassName, false)
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Cloud result import failed.'))
    } finally {
      setUploadingCloudId(null)
    }
  }

  const handleRunRegressionBenchmark = async () => {
    if (!selectedClassName || selectedRegVersionIds.length === 0) return
    setRunningRegBench(true)
    setError('')
    setStatusMessage('')
    try {
      const res = await fetch(
        `${API_BASE}/admin/training/classes/${encodeURIComponent(selectedClassName)}/regression/run`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          credentials: 'include',
          body: JSON.stringify({ version_ids: selectedRegVersionIds }),
        },
      )
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || 'Regression benchmark failed.')
      setStatusMessage(`Evaluated ${data.runs?.length || 0} model version(s) against the cumulative regression pool.`)
      await loadClassDetail(selectedClassName, false)
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Regression benchmark failed.'))
    } finally {
      setRunningRegBench(false)
    }
  }

  const handleRunVisualRegression = async () => {
    if (!selectedClassName || selectedRegVersionIds.length === 0) {
      setError('Select at least one completed model version.')
      return
    }
    if (!visualUsePool && visualFiles.length === 0) {
      setError('Select custom images or switch to Sample from Regression Pool.')
      return
    }
    setRunningVisual(true)
    setError('')
    const formData = new FormData()
    formData.append('version_ids', JSON.stringify(selectedRegVersionIds))
    formData.append('use_pool_sample', String(visualUsePool))
    formData.append('pool_sample_limit', String(visualPoolLimit))
    formData.append('confidence', String(visualConf))
    if (!visualUsePool) {
      visualFiles.forEach(f => formData.append('files', f, f.name))
    }

    try {
      const res = await fetch(
        `${API_BASE}/admin/training/classes/${encodeURIComponent(selectedClassName)}/regression/visual-test`,
        {
          method: 'POST',
          credentials: 'include',
          body: formData,
        },
      )
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || 'Visual regression test failed.')
      setVisualResult(data)
      setActiveVisualImgIdx(0)
    } catch (err) {
      setError(formatApiErrorMessage(err, 'Visual regression test failed.'))
    } finally {
      setRunningVisual(false)
    }
  }

  const awaitingCloudVersions = useMemo(
    () => (detail?.versions || []).filter(v => v.status === 'awaiting_cloud_upload'),
    [detail],
  )

  const effectiveDatasetCount = useMemo(() => {
    if (!detail) return 0
    if (trainingMode === 'incremental') {
      return detail.drive_stats.new_untrained_count ?? 0
    }
    return detail.drive_stats.paired_count ?? 0
  }, [detail, trainingMode])

  const splitCountsPreview = useMemo(() => {
    const total = effectiveDatasetCount
    const tr = Math.round((total * trainPct) / 100)
    const va = Math.round((total * valPct) / 100)
    const te = Math.max(0, total - tr - va)
    return { total, tr, va, te }
  }, [effectiveDatasetCount, trainPct, valPct])

  const nextVersionTag = useMemo(() => {
    const maxV = Math.max(0, ...(detail?.versions || []).map(v => v.version_number))
    return `version_${maxV + 1}`
  }, [detail])

  const bestVersion = detail?.best_version ?? null

  const versionChartPoints: ChartPoint[] = useMemo(() => {
    return completedVersions.map(v => ({
      key: v.version_id,
      label: v.version_tag,
      subLabel: `${v.total_images} imgs · ${formatShortTimestamp(v.completed_at || v.created_at)}`,
      map50: v.map50,
      accuracy: v.accuracy,
      map50_95: v.map50_95,
      isBest: bestVersion ? v.version_id === bestVersion.version_id : false,
    }))
  }, [completedVersions, bestVersion])

  const regressionChartPoints: ChartPoint[] = useMemo(() => {
    const bestRegMap = Math.max(
      -1,
      ...(detail?.regression_runs || []).map(r => r.map50 ?? -1),
    )
    return (detail?.regression_runs || []).map(r => ({
      key: r.version_id,
      label: r.version_tag,
      subLabel: `${r.pool_total_images} pool imgs`,
      map50: r.map50,
      accuracy: r.accuracy,
      map50_95: r.map50_95,
      isBest: bestRegMap >= 0 && r.map50 === bestRegMap,
    }))
  }, [detail])

  const activeVariants = engineType === 'apache_yolox' ? APACHE_YOLOX_VARIANTS : ULTRALYTICS_VARIANTS

  // ==================== CLASSES GRID OVERVIEW ====================
  if (!selectedClassName) {
    return (
      <section className="dashboard-page">
        <div className="page-heading">
          <div>
            <div className="eyebrow">MODEL TRAINING & CTO REGRESSION</div>
            <h1>Annotation Classes Training Studio</h1>
            <p className="dashboard-subtitle">
              Train versioned Ultralytics or Apache-2.0 YOLOX models per annotation class on CPU, GPU, or Cloud,
              compare baseline vs incremental runs, and export Drive Excel benchmarks.
            </p>
          </div>
          <div className="page-heading-actions">
            <button className="secondary-button" type="button" onClick={onBack}>
              <ArrowLeft size={16} /> Back to Dashboard
            </button>
            <button className="secondary-button" type="button" onClick={() => void loadClasses()} disabled={loadingList}>
              <RefreshCw size={16} /> Refresh
            </button>
          </div>
        </div>

        {error && <div className="project-upload-error">{error}</div>}

        {loadingList ? (
          <div className="dashboard-empty">Loading annotation classes...</div>
        ) : classes.length === 0 ? (
          <div className="dashboard-empty">
            <Cpu size={28} />
            <h3>No annotation classes found yet</h3>
            <p>Create a project and finalize annotations to start training.</p>
          </div>
        ) : (
          <div className="train-class-grid">
            {classes.map(cls => (
              <article key={cls.class_name} className="train-class-card">
                <div className="train-class-card-top">
                  <span className="train-class-badge">
                    <Layers size={13} />
                    {cls.class_name}
                  </span>
                  {cls.best_version ? (
                    <span className="train-badge-best">
                      <Award size={12} />
                      {cls.best_version.version_tag}
                      {cls.best_version.map50 !== null ? ` · ${cls.best_version.map50}% mAP50` : ''}
                    </span>
                  ) : cls.latest_version ? (
                    <span className="train-ver-pill">
                      {cls.latest_version.version_tag}
                    </span>
                  ) : (
                    <span className="train-ver-pill muted">Not trained</span>
                  )}
                </div>

                <h3>{cls.class_name}</h3>

                <div className="train-chip-row">
                  {cls.class_schema.map(c => (
                    <span key={c.class_index} className="train-id-chip">
                      <em>{c.class_index}</em>
                      {c.class_name}
                    </span>
                  ))}
                </div>

                <div className="train-class-stats">
                  <div className="train-stat-mini">
                    <strong>{cls.project_count}</strong>
                    <span>Projects</span>
                  </div>
                  <div className="train-stat-mini">
                    <strong>{cls.total_project_images.toLocaleString()}</strong>
                    <span>Total Project Images</span>
                  </div>
                  <div className="train-stat-mini">
                    <strong>{cls.version_count}</strong>
                    <span>Trained Versions</span>
                  </div>
                  <div className="train-stat-mini">
                    <strong>{cls.regression_pool_count}</strong>
                    <span>Regression Samples</span>
                  </div>
                </div>

                <button
                  type="button"
                  className="primary-button"
                  style={{ width: '100%', marginTop: 'auto' }}
                  onClick={() => openClassStudio(cls.class_name)}
                >
                  <Play size={15} /> Train & Benchmark
                </button>
              </article>
            ))}
          </div>
        )}
      </section>
    )
  }

  // ==================== CLASS DETAIL TRAINING STUDIO ====================
  return (
    <section className="dashboard-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">ANNOTATION CLASS TRAINING STUDIO</div>
          <h1 style={{ textTransform: 'capitalize' }}>{selectedClassName}</h1>
          <div className="train-chip-row" style={{ marginTop: 8 }}>
            {(detail?.classes || []).map(c => (
              <span key={c.class_index} className="train-id-chip">
                Class ID <em>{c.class_index}</em>: {c.class_name}
              </span>
            ))}
          </div>
        </div>

        <div className="page-heading-actions">
          <button
            className="secondary-button"
            type="button"
            onClick={() => {
              setSelectedClassName(null)
              setDetail(null)
              void loadClasses()
            }}
          >
            <ArrowLeft size={16} /> All Classes
          </button>
          <button
            className="secondary-button"
            type="button"
            onClick={() => void loadClassDetail(selectedClassName, true)}
            disabled={loadingDetail}
          >
            <RefreshCw size={16} /> Sync Drive Counts
          </button>
        </div>
      </div>

      {error && <div className="project-upload-error">{error}</div>}

      {/* TOP KPI STRIP */}
      <div className="train-kpi-strip">
        <div className="train-kpi-card">
          <span>Projects Created</span>
          <strong>{detail?.project_count ?? 0}</strong>
          <small>Under &quot;{selectedClassName}&quot; class</small>
        </div>
        <div className="train-kpi-card">
          <span>Total Project Images</span>
          <strong>{(detail?.total_project_images ?? 0).toLocaleString()}</strong>
          <small>{detail?.annotated_project_images ?? 0} annotated in DB</small>
        </div>
        <div className="train-kpi-card">
          <span>Drive Final Images</span>
          <strong>{detail?.drive_stats.images_count ?? 0}</strong>
          <small>{detail?.drive_stats.folder_path}/images</small>
        </div>
        <div className="train-kpi-card">
          <span>Drive Final Labels</span>
          <strong>{detail?.drive_stats.labels_count ?? 0}</strong>
          <small>
            {detail?.drive_stats.paired_count ?? 0} paired · {detail?.drive_stats.new_untrained_count ?? 0} new untrained
          </small>
        </div>
        <div className="train-kpi-card">
          <span>Trained Versions</span>
          <strong>{detail?.versions.length ?? 0}</strong>
          <small>Pool: {detail?.regression_pool.total_samples ?? 0} regression imgs</small>
        </div>
      </div>

      {/* ★ BEST PERFORMING MODEL HIGHLIGHT */}
      {bestVersion && (
        <div className="train-best-banner">
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <span className="train-badge-best">
              <Award size={13} /> ★ BEST PERFORMING MODEL: {bestVersion.version_tag}
            </span>
            <strong style={{ fontSize: 15 }}>
              {engineLabel(bestVersion.engine_type)} ·{' '}
              {bestVersion.training_mode === 'incremental' ? 'Fine Tuning' : 'Baseline'} ·{' '}
              {bestVersion.model_variant} ({String(bestVersion.device_mode || 'cpu').toUpperCase()})
            </strong>
            <span style={{ fontSize: 12.5, color: 'var(--admin-muted)' }}>
              Achieved on {formatShortTimestamp(bestVersion.completed_at)} · Trained on{' '}
              {bestVersion.total_images ?? 0} images ({bestVersion.cumulative_images ?? bestVersion.total_images ?? 0} cumulative)
            </span>
          </div>
          <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap', alignItems: 'center' }}>
            <div>
              <div style={{ fontSize: 11, color: 'var(--admin-muted)', fontWeight: 700 }}>mAP50</div>
              <strong style={{ fontSize: 18, color: '#f59e0b' }}>{bestVersion.map50 ?? 0}%</strong>
            </div>
            <div>
              <div style={{ fontSize: 11, color: 'var(--admin-muted)', fontWeight: 700 }}>ACCURACY (F1)</div>
              <strong style={{ fontSize: 18, color: '#10b981' }}>{bestVersion.accuracy ?? 0}%</strong>
            </div>
            <div>
              <div style={{ fontSize: 11, color: 'var(--admin-muted)', fontWeight: 700 }}>LATENCY</div>
              <strong style={{ fontSize: 18 }}>{bestVersion.latency_ms ?? 0} ms</strong>
            </div>
            <a
              className="train-mini-btn"
              href={`${API_BASE}/admin/training/versions/${bestVersion.version_id}/download/excel`}
            >
              <FileSpreadsheet size={13} /> Benchmark .xlsx
            </a>
          </div>
        </div>
      )}

      {/* SUB-TAB NAVIGATION */}
      <div className="train-subtabs">
        <button
          type="button"
          className={`train-subtab-btn ${subTab === 'train' ? 'active' : ''}`}
          onClick={() => setSubTab('train')}
        >
          <Sliders size={15} /> Train & Version Benchmarks
        </button>
        <button
          type="button"
          className={`train-subtab-btn ${subTab === 'regression' ? 'active' : ''}`}
          onClick={() => setSubTab('regression')}
        >
          <BarChart3 size={15} /> Regression Pool & Version Graph
        </button>
        <button
          type="button"
          className={`train-subtab-btn ${subTab === 'visual_test' ? 'active' : ''}`}
          onClick={() => setSubTab('visual_test')}
        >
          <GitCompare size={15} /> Live Regression Test
        </button>
      </div>

      {loadingDetail && !detail ? (
        <div className="dashboard-empty">Loading class studio...</div>
      ) : (
        <>
          {/* ==================== TAB 1: TRAIN & VERSION BENCHMARKS ==================== */}
          {subTab === 'train' && (
            <>
              {/* LINKED PROJECTS SUMMARY */}
              <div className="train-panel-card">
                <div className="train-panel-header">
                  <h3><FolderCheck size={16} /> Projects in &quot;{selectedClassName}&quot; ({detail?.project_count ?? 0})</h3>
                  <span style={{ fontSize: 12, color: 'var(--admin-muted)' }}>
                    Use <strong>Admin Dashboard → Open User Workspace → Move to final</strong> after reviewing user work to populate{' '}
                    <code>{detail?.drive_stats.folder_path}</code>.
                  </span>
                </div>
                {detail && detail.projects.length > 0 ? (
                  <div className="train-table-wrap">
                    <table className="train-table">
                      <thead>
                        <tr>
                          <th>Project ID</th>
                          <th>Code</th>
                          <th>Name</th>
                          <th>Uploaded Images</th>
                          <th>Annotated Images</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.projects.map(p => (
                          <tr key={p.project_id}>
                            <td>#{p.project_id}</td>
                            <td>{p.project_code}</td>
                            <td><strong>{p.project_name}</strong></td>
                            <td>{p.total_images}</td>
                            <td>{p.annotated_images}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p style={{ color: 'var(--admin-muted)', fontSize: 13 }}>No projects linked to this class yet.</p>
                )}
              </div>

              {/* TRAINING CONFIGURATION */}
              <div className="train-panel-card">
                <div className="train-panel-header">
                  <h3><Cpu size={16} /> Configure & Launch {nextVersionTag}</h3>
                  <span style={{ fontSize: 12, color: 'var(--admin-muted)' }}>
                    Saves <code>best.pt</code>, <code>last.pt</code>, <code>train.log</code>, <code>classes.txt</code>,{' '}
                    <code>.xlsx</code> benchmark &amp; <code>metrics.json</code> to Drive{' '}
                    <code>train_model/{selectedClassName}/{nextVersionTag}</code>
                  </span>
                </div>

                {/* ENGINE, STRATEGY & COMPUTE TARGET DROPDOWNS */}
                <div className="train-form-grid" style={{ marginBottom: 14 }}>
                  <div className="train-field">
                    <label>Training Engine / License</label>
                    <select
                      value={engineType}
                      onChange={e => handleEngineChange(e.target.value as EngineType)}
                    >
                      <option value="apache_yolox">Apache-2.0 License-Free (YOLOX — Random Init)</option>
                      <option value="ultralytics">Ultralytics (YOLO11 / YOLOv8)</option>
                    </select>
                  </div>

                  <div className="train-field">
                    <label>Training Strategy (Baseline vs Fine Tuning)</label>
                    <select
                      value={trainingMode}
                      onChange={e => {
                        setTrainingMode(e.target.value as TrainingMode)
                        setShowDeviceConfirm(false)
                      }}
                    >
                      <option value="baseline">
                        Baseline — Full Dataset ({detail?.drive_stats.paired_count ?? 0} paired images)
                      </option>
                      <option value="incremental" disabled={!canIncremental}>
                        Fine Tuning — New Images Only ({detail?.drive_stats.new_untrained_count ?? 0} new + prev best.pt)
                      </option>
                    </select>
                  </div>

                  <div className="train-field">
                    <label>Compute Execution Target</label>
                    <select
                      value={deviceMode}
                      onChange={e => {
                        setDeviceMode(e.target.value as DeviceMode)
                        setShowDeviceConfirm(false)
                      }}
                    >
                      <option value="cpu">
                        CPU ({detail?.hardware.cpu_count ?? 1} cores — Local PyTorch)
                      </option>
                      <option value="gpu" disabled={!detail?.hardware.cuda_available}>
                        GPU ({detail?.hardware.cuda_available ? detail.hardware.gpu_name || 'CUDA' : 'Unavailable on Host'})
                      </option>
                      <option value="kaggle">
                        Kaggle Cloud GPU (1-Click Auto · Free 30 hrs/wk T4/P100)
                      </option>
                      <option value="remote_cuda">
                        Remote CUDA GPU (Jetson SSH + Drive gdown)
                      </option>
                      <option value="cloud">
                        Colab Cloud (Drive Cell + Sync)
                      </option>
                    </select>
                  </div>
                </div>

                {deviceMode === 'kaggle' && (
                  <div className="train-form-grid" style={{ marginBottom: 12 }}>
                    <div className="train-field">
                      <label>
                        Kaggle Username{' '}
                        {detail?.hardware.kaggle_configured && (
                          <span style={{ color: '#10b981', fontWeight: 600 }}>(kaggle.json detected)</span>
                        )}
                      </label>
                      <input
                        type="text"
                        placeholder={detail?.hardware.kaggle_configured ? 'Optional (using secrets/kaggle.json)' : 'Your Kaggle username'}
                        value={kaggleUsername}
                        onChange={e => setKaggleUsername(e.target.value)}
                      />
                    </div>
                    <div className="train-field">
                      <label>Kaggle API Key</label>
                      <input
                        type="password"
                        placeholder={detail?.hardware.kaggle_configured ? 'Optional (using secrets/kaggle.json)' : 'Paste key from kaggle.json'}
                        value={kaggleKey}
                        onChange={e => setKaggleKey(e.target.value)}
                      />
                    </div>
                  </div>
                )}

                {deviceMode === 'remote_cuda' && (
                  <div className="train-form-grid" style={{ marginBottom: 12 }}>
                    <div className="train-field">
                      <label>CUDA Host IP</label>
                      <input
                        type="text"
                        placeholder="192.168.1.151"
                        value={cudaHost}
                        onChange={e => setCudaHost(e.target.value)}
                      />
                    </div>
                    <div className="train-field">
                      <label>SSH Username</label>
                      <input
                        type="text"
                        placeholder="wiitronics"
                        value={cudaUsername}
                        onChange={e => setCudaUsername(e.target.value)}
                      />
                    </div>
                    <div className="train-field">
                      <label>SSH Password</label>
                      <input
                        type="password"
                        placeholder="Enter SSH password"
                        value={cudaPassword}
                        onChange={e => setCudaPassword(e.target.value)}
                      />
                    </div>
                    <div className="train-field" style={{ justifyContent: 'flex-end' }}>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                        <input
                          type="checkbox"
                          checked={resumeFromLast}
                          onChange={e => setResumeFromLast(e.target.checked)}
                        />
                        Resume from last.pt if interrupted
                      </label>
                    </div>
                  </div>
                )}

                {completedSameEngine.length > 0 && (detail?.drive_stats.new_untrained_count ?? 0) < 2 && (
                  <p style={{ fontSize: 12, color: 'var(--admin-muted)', marginBottom: 12 }}>
                    Incremental mode requires at least 2 newly finalized paired images since your last completed version
                    (currently {detail?.drive_stats.new_untrained_count ?? 0} new paired).
                  </p>
                )}

                <div className="train-form-grid">
                  <div className="train-field">
                    <label>Train Split (%)</label>
                    <input
                      type="number"
                      min={10}
                      max={90}
                      value={trainPct}
                      onChange={e => setTrainPct(Number(e.target.value) || 0)}
                    />
                  </div>
                  <div className="train-field">
                    <label>Validation Split (%)</label>
                    <input
                      type="number"
                      min={5}
                      max={80}
                      value={valPct}
                      onChange={e => setValPct(Number(e.target.value) || 0)}
                    />
                  </div>
                  <div className="train-field">
                    <label>Test Split (%)</label>
                    <input
                      type="number"
                      min={0}
                      max={50}
                      value={testPct}
                      onChange={e => setTestPct(Number(e.target.value) || 0)}
                    />
                  </div>
                  <div className="train-field">
                    <label>Epochs</label>
                    <input
                      type="number"
                      min={1}
                      max={500}
                      value={epochs}
                      onChange={e => setEpochs(Math.max(1, Number(e.target.value) || 1))}
                    />
                  </div>
                  <div className="train-field">
                    <label>Image Size (imgsz)</label>
                    <select value={imgsz} onChange={e => setImgsz(Number(e.target.value))}>
                      {[320, 416, 512, 640, 1280].map(sz => (
                        <option key={sz} value={sz}>{sz} × {sz}</option>
                      ))}
                    </select>
                  </div>
                  <div className="train-field">
                    <label>Model Architecture / Scale</label>
                    <select value={modelVariant} onChange={e => setModelVariant(e.target.value)}>
                      {activeVariants.map(v => (
                        <option key={v.value} value={v.value}>
                          {v.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="train-field">
                    <label>Training Precision</label>
                    <select
                      value={precisionMode}
                      onChange={e => setPrecisionMode(e.target.value as 'fp32' | 'fp16')}
                    >
                      <option value="fp32">FP32 (Full Precision)</option>
                      <option value="fp16">FP16 (Half Precision)</option>
                    </select>
                  </div>
                  <div className="train-field">
                    <label>Expected Output Format</label>
                    <select
                      value={outputFormat}
                      onChange={e => setOutputFormat(e.target.value as 'pt' | 'onnx' | 'both')}
                    >
                      <option value="pt">PyTorch (.pt / .pth)</option>
                      <option value="onnx">ONNX (.onnx)</option>
                      <option value="both">Both (.pt + .onnx)</option>
                    </select>
                  </div>
                  <div className="train-field">
                    <label>Image Color Mode</label>
                    <select
                      value={colorMode}
                      onChange={e => setColorMode(e.target.value as 'rgb' | 'grayscale')}
                    >
                      <option value="rgb">RGB (Color)</option>
                      <option value="grayscale">Grayscale</option>
                    </select>
                  </div>
                  <div className="train-field">
                    <label>Random Regression Sample (Images)</label>
                    <input
                      type="number"
                      min={0}
                      max={5000}
                      value={regressionSampleCount}
                      onChange={e => setRegressionSampleCount(Math.max(0, Number(e.target.value) || 0))}
                    />
                  </div>
                </div>

                <div style={{ marginTop: 14, fontSize: 12.5, color: 'var(--admin-muted)' }}>
                  Split total:{' '}
                  <strong style={{ color: trainPct + valPct + testPct === 100 ? '#10b981' : '#ef4444' }}>
                    {trainPct + valPct + testPct}%
                  </strong>{' '}
                  · Estimated split from {splitCountsPreview.total} paired images:{' '}
                  <strong>{splitCountsPreview.tr} train</strong> / <strong>{splitCountsPreview.va} val</strong> /{' '}
                  <strong>{splitCountsPreview.te} test</strong>
                  {trainingMode === 'incremental' && completedSameEngine.length > 0 && (
                    <>
                      {' '}· Finetuning from{' '}
                      <strong>{completedSameEngine[completedSameEngine.length - 1].version_tag}</strong>
                    </>
                  )}
                </div>

                {!showDeviceConfirm ? (
                  <div style={{ marginTop: 16 }}>
                    <button
                      type="button"
                      className="primary-button"
                      disabled={
                        startingTrain ||
                        !!activeJob ||
                        trainPct + valPct + testPct !== 100 ||
                        effectiveDatasetCount < 2
                      }
                      onClick={() => setShowDeviceConfirm(true)}
                    >
                      {deviceMode === 'cloud' ? <Cloud size={15} /> : <Play size={15} />}
                      {deviceMode === 'cloud'
                        ? `Prepare Cloud Package for ${nextVersionTag}`
                        : `Review & Train ${nextVersionTag}`}
                    </button>
                  </div>
                ) : (
                  <div className="train-confirm-box">
                    <strong>
                      Confirm {engineLabel(engineType)} Run on {deviceMode.toUpperCase()} ({nextVersionTag})
                    </strong>
                    <span style={{ fontSize: 13 }}>
                      Strategy: <strong>{trainingMode === 'incremental' ? 'Fine Tuning (New images + prev best.pt)' : 'Baseline (All images)'}</strong> ·
                      Color: <strong>{colorMode.toUpperCase()}</strong> · Output: <strong>{outputFormat.toUpperCase()}</strong> ·
                      Images: <strong>{effectiveDatasetCount}</strong> · Split:{' '}
                      <strong>{trainPct}/{valPct}/{testPct}%</strong> · Epochs: <strong>{epochs}</strong> · ImgSz:{' '}
                      <strong>{imgsz}</strong> · Arch: <strong>{modelVariant}</strong> · Precision:{' '}
                      <strong>{precisionMode.toUpperCase()}</strong> · Regression Sample:{' '}
                      <strong>{regressionSampleCount}</strong> random images.
                    </span>
                    <div className="train-confirm-actions">
                      <button
                        type="button"
                        className="primary-button"
                        disabled={startingTrain}
                        onClick={() => void handleConfirmAndStartTraining()}
                      >
                        <CheckCircle2 size={15} />
                        {startingTrain
                          ? 'Preparing...'
                          : deviceMode === 'cloud'
                            ? `Confirm & Build Cloud ZIP (${nextVersionTag})`
                            : `Confirm & Start on ${deviceMode.toUpperCase()}`}
                      </button>
                      <button
                        type="button"
                        className="secondary-button"
                        disabled={startingTrain}
                        onClick={() => setShowDeviceConfirm(false)}
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {/* LIVE TERMINAL LOG VIEWER */}
              {(() => {
                const latestVer = activeJob || (detail?.versions?.length ? detail.versions[detail.versions.length - 1] : null)
                const terminalText = [
                  statusMessage ? `[INFO] ${statusMessage}` : '',
                  latestVer?.live_log || '',
                  !latestVer?.live_log && latestVer?.status_message ? `[${latestVer.version_tag}] ${latestVer.status_message}` : '',
                  latestVer?.error_message ? `[ERROR] ${latestVer.error_message}` : '',
                ]
                  .filter(Boolean)
                  .join('\n')
                return (
                  <div className="train-panel-card">
                    <div className="train-panel-header">
                      <h3>
                        <Activity size={16} /> Training Terminal Log
                        {latestVer ? ` — ${latestVer.version_tag} (${latestVer.status}${latestVer.progress_pct ? ` · ${latestVer.progress_pct}%` : ''})` : ''}
                      </h3>
                      {activeJob?.device_mode === 'remote_cuda' && (
                        <button
                          type="button"
                          className="secondary-button"
                          disabled={reconnecting || !cudaHost || !cudaUsername || !cudaPassword}
                          onClick={async () => {
                            setReconnecting(true)
                            try {
                              const r = await fetch(`${API_BASE}/admin/training/jobs/${activeJob.version_id}/reconnect`, {
                                method: 'POST',
                                headers: { 'Content-Type': 'application/json' },
                                credentials: 'include',
                                body: JSON.stringify({
                                  cuda_host: cudaHost.trim(),
                                  cuda_username: cudaUsername.trim(),
                                  cuda_password: cudaPassword,
                                }),
                              })
                              if (!r.ok) {
                                const d = await r.json().catch(() => ({}))
                                throw new Error(d.detail || 'Reconnect failed')
                              }
                              await loadClassDetail(selectedClassName, false)
                            } catch (e) {
                              setError(formatApiErrorMessage(e, 'Could not reconnect to CUDA host.'))
                            } finally {
                              setReconnecting(false)
                            }
                          }}
                        >
                          <RefreshCw size={14} /> {reconnecting ? 'Reconnecting...' : 'Reconnect CUDA Log'}
                        </button>
                      )}
                    </div>
                    <pre
                      style={{
                        background: '#0b1220',
                        color: '#e2e8f0',
                        padding: '14px 16px',
                        borderRadius: 10,
                        fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace',
                        fontSize: 12.5,
                        lineHeight: 1.55,
                        maxHeight: 340,
                        overflowY: 'auto',
                        whiteSpace: 'pre-wrap',
                        wordBreak: 'break-word',
                        margin: 0,
                      }}
                    >
                      {terminalText || 'No training logs yet. Configure and launch a training job above to view live logs.'}
                    </pre>
                  </div>
                )
              })()}

              {/* AWAITING CLOUD UPLOAD CARDS */}
              {awaitingCloudVersions.length > 0 && (
                <div className="train-panel-card">
                  <div className="train-panel-header">
                    <h3><Cloud size={16} /> Cloud Training Packages Awaiting Results ({awaitingCloudVersions.length})</h3>
                  </div>
                  {awaitingCloudVersions.map(cv => {
                    const colabInstall =
                      cv.engine_type === 'apache_yolox'
                        ? '!pip install -q gdown loguru thop ninja tabulate psutil tqdm pycocotools onnx onnxruntime opencv-python-headless && pip install -q --no-deps --no-build-isolation git+https://github.com/Megvii-BaseDetection/YOLOX.git'
                        : '!pip install -q gdown ultralytics onnx onnxsim opencv-python-headless'
                    const colabSnippet = [
                      colabInstall,
                      cv.drive_script_file_id
                        ? `!gdown ${cv.drive_script_file_id} -O train_cuda.py && gdown ${cv.drive_bundle_file_id} -O dataset_bundle.zip`
                        : '# Drive IDs missing — download ZIP instead',
                      '!python3 -c "import zipfile; zipfile.ZipFile(\'dataset_bundle.zip\').extractall(\'.\')"',
                      '!python3 -u train_cuda.py 2>&1 | tee train.log',
                      'from google.colab import drive; import os, shutil',
                      "drive.mount('/content/drive')",
                      `out_dir = '/content/drive/MyDrive/wiitronics_cloud_outputs/${cv.class_name}/${cv.version_tag}'`,
                      'os.makedirs(out_dir, exist_ok=True)',
                      "for f in ['best.pt','last.pt','best.onnx','metrics.json','train.log']:\n  if os.path.exists(f): shutil.copy2(f, os.path.join(out_dir, f))",
                      "print('Saved outputs to Drive:', out_dir)",
                    ].join('\n')
                    return (
                    <div key={cv.version_id} className="train-cloud-box">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                        <div>
                          <strong>
                            {cv.version_tag} · {engineLabel(cv.engine_type)} · {cv.model_variant} ({cv.total_images} images)
                          </strong>
                          <div style={{ fontSize: 12, color: 'var(--admin-muted)' }}>
                            Paste &amp; run the cell below in Google Colab (T4 GPU), then click <strong>Sync Results from Drive</strong>.
                          </div>
                        </div>
                        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                          <button
                            type="button"
                            className="secondary-button"
                            onClick={() => {
                              void navigator.clipboard.writeText(colabSnippet)
                              setStatusMessage(`Copied Colab cell for ${cv.version_tag}. Paste into Colab (T4 GPU) and run!`)
                            }}
                          >
                            Copy Colab Cell
                          </button>
                          <button
                            type="button"
                            className="primary-button"
                            disabled={uploadingCloudId === cv.version_id}
                            onClick={async () => {
                              setUploadingCloudId(cv.version_id)
                              setError('')
                              try {
                                const r = await fetch(`${API_BASE}/admin/training/jobs/${cv.version_id}/cloud-sync`, {
                                  method: 'POST',
                                  credentials: 'include',
                                })
                                const d = await r.json().catch(() => ({}))
                                if (!r.ok) throw new Error(d.detail || 'Could not sync from Drive.')
                                setStatusMessage(`Synced & finalized ${cv.version_tag} from Google Drive!`)
                                await loadClassDetail(selectedClassName, true)
                              } catch (err) {
                                setError(formatApiErrorMessage(err, 'Drive sync failed.'))
                              } finally {
                                setUploadingCloudId(null)
                              }
                            }}
                          >
                            <RefreshCw size={14} /> {uploadingCloudId === cv.version_id ? 'Syncing...' : 'Sync Results from Drive'}
                          </button>
                          <a
                            className="secondary-button"
                            href={`${API_BASE}/admin/training/jobs/${cv.version_id}/cloud-bundle`}
                          >
                            <Download size={14} /> ZIP
                          </a>
                        </div>
                      </div>

                      {cv.drive_script_file_id && (
                        <pre
                          style={{
                            background: '#0b1220',
                            color: '#e2e8f0',
                            padding: '10px 12px',
                            borderRadius: 8,
                            fontSize: 11.5,
                            overflowX: 'auto',
                            marginTop: 10,
                            marginBottom: 10,
                            whiteSpace: 'pre-wrap',
                          }}
                        >
                          {colabSnippet}
                        </pre>
                      )}

                      <div className="train-cloud-grid">
                        <label className="train-field">
                          <span>best.pt (Required)</span>
                          <input
                            type="file"
                            accept=".pt,.pth"
                            onChange={e =>
                              setCloudBestFiles(prev => ({ ...prev, [cv.version_id]: e.target.files?.[0] ?? null }))
                            }
                          />
                        </label>
                        <label className="train-field">
                          <span>last.pt (Optional)</span>
                          <input
                            type="file"
                            accept=".pt,.pth"
                            onChange={e =>
                              setCloudLastFiles(prev => ({ ...prev, [cv.version_id]: e.target.files?.[0] ?? null }))
                            }
                          />
                        </label>
                        <label className="train-field">
                          <span>train.log (Optional)</span>
                          <input
                            type="file"
                            accept=".log,.txt"
                            onChange={e =>
                              setCloudLogFiles(prev => ({ ...prev, [cv.version_id]: e.target.files?.[0] ?? null }))
                            }
                          />
                        </label>
                        <label className="train-field">
                          <span>metrics.json (Optional)</span>
                          <input
                            type="file"
                            accept=".json"
                            onChange={e =>
                              setCloudMetricsFiles(prev => ({ ...prev, [cv.version_id]: e.target.files?.[0] ?? null }))
                            }
                          />
                        </label>
                        <label className="train-field">
                          <span>best.onnx (Optional)</span>
                          <input
                            type="file"
                            accept=".onnx"
                            onChange={e =>
                              setCloudOnnxFiles(prev => ({ ...prev, [cv.version_id]: e.target.files?.[0] ?? null }))
                            }
                          />
                        </label>
                      </div>

                      <div>
                        <button
                          type="button"
                          className="primary-button"
                          disabled={uploadingCloudId === cv.version_id || !cloudBestFiles[cv.version_id]}
                          onClick={() => void handleImportCloudResults(cv.version_id, cv.version_tag)}
                        >
                          {uploadingCloudId === cv.version_id ? (
                            <Loader2 size={15} className="train-spin" />
                          ) : (
                            <UploadCloud size={15} />
                          )}
                          {uploadingCloudId === cv.version_id
                            ? 'Evaluating & Uploading to Drive...'
                            : `Import Cloud Results for ${cv.version_tag}`}
                        </button>
                      </div>
                    </div>
                    )
                  })}
                </div>
              )}

              {/* MODEL VERSION PERFORMANCE TIMELINE GRAPH */}
              <div className="train-panel-card">
                <div className="train-panel-header">
                  <h3><BarChart3 size={16} /> Model Performance Across Versions</h3>
                  <span style={{ fontSize: 12, color: 'var(--admin-muted)' }}>
                    Tracks accuracy &amp; mAP50 progression across timestamps with best version highlighted
                  </span>
                </div>
                <PerformanceTimelineChart
                  points={versionChartPoints}
                  emptyMessage="Complete at least one training version to view the performance timeline graph."
                />
              </div>

              {/* VERSION BENCHMARK HISTORY */}
              <div className="train-panel-card">
                <div className="train-panel-header">
                  <h3><HardDrive size={16} /> Trained Version Benchmarks ({detail?.versions.length ?? 0})</h3>
                </div>
                {!detail || detail.versions.length === 0 ? (
                  <p style={{ color: 'var(--admin-muted)', fontSize: 13 }}>
                    No trained model versions yet for &quot;{selectedClassName}&quot;. Launch <strong>version_1</strong> above!
                  </p>
                ) : (
                  <div className="train-table-wrap">
                    <table className="train-table">
                      <thead>
                        <tr>
                          <th>Version</th>
                          <th>Engine</th>
                          <th>Strategy</th>
                          <th>Trained / Cumul.</th>
                          <th>Split (T / V / Te)</th>
                          <th>Epochs</th>
                          <th>ImgSz</th>
                          <th>Arch</th>
                          <th>Prec.</th>
                          <th>Device</th>
                          <th>Accuracy</th>
                          <th>mAP50</th>
                          <th>mAP50-95</th>
                          <th>Latency</th>
                          <th>Timestamp</th>
                          <th>Status</th>
                          <th>Artifacts (Drive)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.versions.map(v => {
                          const isBest = bestVersion && v.version_id === bestVersion.version_id
                          return (
                            <tr key={v.version_id}>
                              <td>
                                <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                                  <strong>{v.version_tag}</strong>
                                  {isBest && <span className="train-badge-best">★ BEST</span>}
                                </div>
                              </td>
                              <td>
                                <span className={`train-engine-badge ${v.engine_type === 'apache_yolox' ? 'apache' : ''}`}>
                                  {engineLabel(v.engine_type)}
                                </span>
                              </td>
                              <td>{v.training_mode === 'incremental' ? 'Fine Tuning' : 'Baseline'}</td>
                              <td>
                                {v.total_images} / {v.cumulative_images || v.total_images}
                              </td>
                              <td>{v.train_count} / {v.val_count} / {v.test_count}</td>
                              <td>{v.epochs}</td>
                              <td>{v.imgsz}</td>
                              <td>{v.model_variant}</td>
                              <td>{v.precision_mode.toUpperCase()}</td>
                              <td>{v.device_mode.toUpperCase()}</td>
                              <td>{v.accuracy !== null ? `${v.accuracy}%` : '—'}</td>
                              <td style={{ color: isBest ? '#f59e0b' : '#06b6d4', fontWeight: 700 }}>
                                {v.map50 !== null ? `${v.map50}%` : '—'}
                              </td>
                              <td>{v.map50_95 !== null ? `${v.map50_95}%` : '—'}</td>
                              <td>{v.latency_ms !== null ? `${v.latency_ms} ms` : '—'}</td>
                              <td>{formatShortTimestamp(v.completed_at || v.created_at)}</td>
                              <td>{v.status}</td>
                              <td>
                                {v.status === 'completed' ? (
                                  <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
                                    <a
                                      className="train-mini-btn"
                                      href={`${API_BASE}/admin/training/versions/${v.version_id}/download/model`}
                                    >
                                      <Download size={12} /> best.pt
                                    </a>
                                    {v.drive_last_model_file_id && (
                                      <a
                                        className="train-mini-btn"
                                        href={`${API_BASE}/admin/training/versions/${v.version_id}/download/last_model`}
                                      >
                                        last.pt
                                      </a>
                                    )}
                                    {v.drive_excel_file_id && (
                                      <a
                                        className="train-mini-btn"
                                        href={`${API_BASE}/admin/training/versions/${v.version_id}/download/excel`}
                                      >
                                        <FileSpreadsheet size={12} /> .xlsx
                                      </a>
                                    )}
                                    {v.drive_log_file_id && (
                                      <a
                                        className="train-mini-btn"
                                        href={`${API_BASE}/admin/training/versions/${v.version_id}/download/log`}
                                      >
                                        .log
                                      </a>
                                    )}
                                    {v.drive_onnx_file_id && (
                                      <a
                                        className="train-mini-btn"
                                        href={`${API_BASE}/admin/training/versions/${v.version_id}/download/onnx`}
                                      >
                                        .onnx
                                      </a>
                                    )}
                                    <a
                                      className="train-mini-btn"
                                      href={`${API_BASE}/admin/training/versions/${v.version_id}/download/classes`}
                                    >
                                      classes.txt
                                    </a>
                                    <a
                                      className="train-mini-btn"
                                      href={`${API_BASE}/admin/training/versions/${v.version_id}/download/metrics`}
                                    >
                                      .json
                                    </a>
                                  </div>
                                ) : (
                                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                                    <span>{v.error_message || v.status_message || '—'}</span>
                                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                                      {(v.status === 'running' || v.status === 'queued') && (
                                        <button
                                          type="button"
                                          className="train-mini-btn"
                                          style={{ color: '#ef4444', borderColor: 'rgba(239,68,68,0.4)' }}
                                          onClick={async () => {
                                            try {
                                              const r = await fetch(`${API_BASE}/admin/training/jobs/${v.version_id}/stop`, {
                                                method: 'POST',
                                                headers: { 'Content-Type': 'application/json' },
                                                credentials: 'include',
                                                body: JSON.stringify({
                                                  cuda_host: (v.remote_cuda_host || cudaHost).trim(),
                                                  cuda_username: cudaUsername.trim(),
                                                  cuda_password: cudaPassword,
                                                }),
                                              })
                                              if (!r.ok) {
                                                const d = await r.json().catch(() => ({}))
                                                throw new Error(d.detail || 'Could not stop training')
                                              }
                                              await loadClassDetail(selectedClassName, false)
                                            } catch (e) {
                                              setError(formatApiErrorMessage(e, 'Could not stop training.'))
                                            }
                                          }}
                                        >
                                          Stop
                                        </button>
                                      )}
                                      {v.status === 'failed' && v.device_mode === 'remote_cuda' && (
                                        <button
                                          type="button"
                                          className="train-mini-btn"
                                          disabled={!cudaPassword}
                                          title={!cudaPassword ? 'Enter SSH Password in Configure section above to restart' : 'Restart from last.pt'}
                                          onClick={async () => {
                                            try {
                                              const r = await fetch(`${API_BASE}/admin/training/jobs/${v.version_id}/restart`, {
                                                method: 'POST',
                                                headers: { 'Content-Type': 'application/json' },
                                                credentials: 'include',
                                                body: JSON.stringify({
                                                  cuda_host: (v.remote_cuda_host || cudaHost).trim(),
                                                  cuda_username: cudaUsername.trim(),
                                                  cuda_password: cudaPassword,
                                                }),
                                              })
                                              if (!r.ok) {
                                                const d = await r.json().catch(() => ({}))
                                                throw new Error(d.detail || 'Could not restart from last.pt')
                                              }
                                              await loadClassDetail(selectedClassName, false)
                                            } catch (e) {
                                              setError(formatApiErrorMessage(e, 'Could not restart from last.pt.'))
                                            }
                                          }}
                                        >
                                          <RefreshCw size={12} /> Restart (last.pt)
                                        </button>
                                      )}
                                    </div>
                                  </div>
                                )}
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </>
          )}

          {/* ==================== TAB 2: REGRESSION POOL & VERSION GRAPH ==================== */}
          {subTab === 'regression' && detail && (
            <>
              <div className="train-panel-card">
                <div className="train-panel-header">
                  <h3><Sparkles size={16} /> Cumulative CTO Regression Pool ({detail.regression_pool.total_samples} Images)</h3>
                </div>
                {detail.regression_pool.slices.length === 0 ? (
                  <p style={{ color: 'var(--admin-muted)', fontSize: 13 }}>
                    No regression samples yet. Each trained version automatically randomly samples new images into the golden regression pool.
                  </p>
                ) : (
                  <div className="train-chip-row">
                    {detail.regression_pool.slices.map(s => (
                      <span key={s.source_version_number} className="train-id-chip">
                        <em>{s.version_tag}</em>: {s.sample_count} random samples
                      </span>
                    ))}
                  </div>
                )}

                <div style={{ marginTop: 18, display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                  <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--admin-muted)' }}>
                    Versions to Benchmark:
                  </span>
                  {completedVersions.map(v => {
                    const checked = selectedRegVersionIds.includes(v.version_id)
                    return (
                      <label key={v.version_id} className="train-id-chip" style={{ cursor: 'pointer' }}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() =>
                            setSelectedRegVersionIds(prev =>
                              checked ? prev.filter(id => id !== v.version_id) : [...prev, v.version_id],
                            )
                          }
                        />
                        <span>{v.version_tag} ({v.total_images} imgs)</span>
                      </label>
                    )
                  })}
                  <button
                    type="button"
                    className="primary-button"
                    disabled={runningRegBench || selectedRegVersionIds.length === 0 || detail.regression_pool.total_samples === 0}
                    onClick={() => void handleRunRegressionBenchmark()}
                  >
                    {runningRegBench ? <Loader2 size={15} className="train-spin" /> : <Activity size={15} />}
                    {runningRegBench ? 'Running Benchmark...' : 'Run Cross-Version Regression Benchmark'}
                  </button>
                </div>
              </div>

              <div className="train-panel-card">
                <div className="train-panel-header">
                  <h3><BarChart3 size={16} /> Multi-Version Regression Accuracy Graph</h3>
                </div>
                <PerformanceTimelineChart
                  points={regressionChartPoints}
                  emptyMessage="No regression benchmark runs yet. Train at least one version or click Run Cross-Version Regression Benchmark above."
                />

                {detail.regression_runs.length > 0 && (
                  <div className="train-table-wrap" style={{ marginTop: 16 }}>
                    <table className="train-table">
                      <thead>
                        <tr>
                          <th>Version</th>
                          <th>Pool Tested</th>
                          <th>mAP50</th>
                          <th>mAP50 Delta</th>
                          <th>Accuracy (F1)</th>
                          <th>Precision</th>
                          <th>Recall</th>
                          <th>Latency (ms)</th>
                          <th>Slice Breakdown</th>
                        </tr>
                      </thead>
                      <tbody>
                        {detail.regression_runs.map((run, idx) => {
                          const prev = idx > 0 ? detail.regression_runs[idx - 1] : null
                          const delta =
                            prev && run.map50 !== null && prev.map50 !== null
                              ? Number((run.map50 - prev.map50).toFixed(2))
                              : null
                          const slices = run.slice_breakdown_json || run.slice_breakdown || []
                          return (
                            <tr key={run.version_id}>
                              <td><strong>{run.version_tag}</strong></td>
                              <td>{run.pool_total_images} imgs</td>
                              <td style={{ color: '#06b6d4', fontWeight: 700 }}>{run.map50 ?? '—'}%</td>
                              <td>
                                {delta === null ? (
                                  'Baseline'
                                ) : (
                                  <span className={delta >= 0 ? 'train-delta-pos' : 'train-delta-neg'}>
                                    {delta >= 0 ? `+${delta}%` : `${delta}%`}
                                  </span>
                                )}
                              </td>
                              <td>{run.accuracy ?? '—'}%</td>
                              <td>{run.precision_score ?? '—'}%</td>
                              <td>{run.recall_score ?? '—'}%</td>
                              <td>{run.latency_ms ?? '—'} ms</td>
                              <td>
                                <div className="train-chip-row">
                                  {slices.map(sl => (
                                    <span key={sl.version_tag} className="train-id-chip">
                                      <em>{sl.version_tag}</em> ({sl.sample_count}): {sl.map50 ?? 0}%
                                    </span>
                                  ))}
                                </div>
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </>
          )}

          {/* ==================== TAB 3: LIVE VISUAL REGRESSION TEST ==================== */}
          {subTab === 'visual_test' && detail && (
            <div className="train-panel-card">
              <div className="train-panel-header">
                <h3><GitCompare size={16} /> Side-by-Side Regression Visual Testing</h3>
                <span style={{ fontSize: 12, color: 'var(--admin-muted)' }}>
                  Compare predicted boxes across selected versions on pool samples or new uploaded images
                </span>
              </div>

              <div className="train-form-grid">
                <div className="train-field">
                  <label>Test Image Source</label>
                  <select
                    value={visualUsePool ? 'pool' : 'upload'}
                    onChange={e => setVisualUsePool(e.target.value === 'pool')}
                  >
                    <option value="pool">Sample from Cumulative Regression Pool ({detail.regression_pool.total_samples})</option>
                    <option value="upload">Upload New Test Images</option>
                  </select>
                </div>

                {visualUsePool ? (
                  <div className="train-field">
                    <label>Sample Image Count</label>
                    <input
                      type="number"
                      min={1}
                      max={20}
                      value={visualPoolLimit}
                      onChange={e => setVisualPoolLimit(Math.max(1, Math.min(20, Number(e.target.value) || 6)))}
                    />
                  </div>
                ) : (
                  <div className="train-field">
                    <label>Upload Test Images</label>
                    <input
                      ref={visualFileRef}
                      type="file"
                      multiple
                      accept="image/*"
                      onChange={e => setVisualFiles(Array.from(e.target.files || []))}
                    />
                  </div>
                )}

                <div className="train-field">
                  <label>Confidence Threshold ({Math.round(visualConf * 100)}%)</label>
                  <input
                    type="range"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={visualConf}
                    onChange={e => setVisualConf(Number(e.target.value))}
                  />
                </div>
              </div>

              <div style={{ marginTop: 14, display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                {completedVersions.map(v => {
                  const checked = selectedRegVersionIds.includes(v.version_id)
                  return (
                    <label key={v.version_id} className="train-id-chip" style={{ cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() =>
                          setSelectedRegVersionIds(prev =>
                            checked ? prev.filter(id => id !== v.version_id) : [...prev, v.version_id],
                          )
                        }
                      />
                      <span>{v.version_tag} ({engineLabel(v.engine_type)})</span>
                    </label>
                  )
                })}

                <button
                  type="button"
                  className="primary-button"
                  disabled={runningVisual || selectedRegVersionIds.length === 0}
                  onClick={() => void handleRunVisualRegression()}
                >
                  {runningVisual ? <Loader2 size={15} className="train-spin" /> : <Play size={15} />}
                  {runningVisual ? 'Testing Versions...' : 'Run Visual Regression Test'}
                </button>
              </div>

              {visualResult && visualResult.images.length > 0 && (
                <div style={{ marginTop: 20 }}>
                  <div className="train-chip-row" style={{ marginBottom: 12 }}>
                    {visualResult.images.map((img, i) => (
                      <button
                        key={img.filename + i}
                        type="button"
                        className="train-mini-btn"
                        style={i === activeVisualImgIdx ? { borderColor: 'var(--admin-primary)', color: 'var(--admin-primary)' } : undefined}
                        onClick={() => setActiveVisualImgIdx(i)}
                      >
                        {img.filename}
                      </button>
                    ))}
                  </div>

                  {visualResult.images[activeVisualImgIdx] && (
                    <div className="train-visual-grid">
                      {visualResult.images[activeVisualImgIdx].results_by_version.map(vr => (
                        <div key={vr.version_id} className="train-visual-card">
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                            <strong>{vr.version_tag}</strong>
                            <span style={{ fontSize: 11.5, color: 'var(--admin-muted)' }}>
                              {vr.detection_count} det(s) · {(vr.avg_confidence * 100).toFixed(1)}% · {vr.inference_ms} ms
                            </span>
                          </div>
                          <div className="train-visual-frame">
                            <img
                              src={visualResult.images[activeVisualImgIdx].image_base64}
                              alt={visualResult.images[activeVisualImgIdx].filename}
                            />
                            <svg viewBox="0 0 1 1" preserveAspectRatio="none">
                              {vr.detections.map((d, dIdx) => {
                                const [xc, yc, bw, bh] = d.yolo
                                const x = xc - bw / 2
                                const y = yc - bh / 2
                                return (
                                  <g key={dIdx}>
                                    <rect x={x} y={y} width={bw} height={bh} className="train-bbox" />
                                    <text
                                      x={x}
                                      y={Math.max(0.04, y - 0.01)}
                                      className="train-bbox-label"
                                      fontSize="0.035"
                                    >
                                      {d.class_name} {(d.confidence * 100).toFixed(0)}%
                                    </text>
                                  </g>
                                )
                              })}
                            </svg>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </section>
  )
}
