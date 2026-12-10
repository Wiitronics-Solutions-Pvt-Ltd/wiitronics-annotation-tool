import { useMemo, useRef, useState, type ChangeEvent } from 'react'
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRightLeft,
  CheckCircle2,
  Cpu,
  Download,
  FileArchive,
  FolderUp,
  GitCompare,
  Image as ImageIcon,
  Info,
  Layers,
  Loader2,
  Moon,
  Plus,
  SearchCheck,
  Sliders,
  Sparkles,
  Sun,
  Trash2,
  UploadCloud,
} from 'lucide-react'
import { API_BASE } from '../../config/api'
import { TableViewWrapper } from '../../components/common/TableViewWrapper'
import { WiitronicsLogo } from '../../components/common/WiitronicsLogo'
import { formatApiErrorMessage } from '../../utils/apiError'
import { useAppTheme } from '../../utils/theme'
import './ModelTestingPage.css'

type StudioTab = 'inspect' | 'convert' | 'test' | 'compare'

interface DetectionItem {
  class_id: number
  class_name: string
  confidence: number
  box: [number, number, number, number]
  yolo: [number, number, number, number]
}

interface ImageResult {
  filename: string
  width: number
  height: number
  detections: DetectionItem[]
  yolo_txt: string
  image_base64: string
  inference_ms?: number
}

interface ModelTestResponse {
  success: boolean
  total_images: number
  total_detections: number
  avg_confidence: number
  load_time_ms?: number
  avg_inference_ms?: number
  model_name: string
  architecture?: string
  model_classes: string[]
  plate_classes?: string[]
  scope?: string
  warning?: string | null
  results: ImageResult[]
}

interface InspectedModelDetails {
  filename: string
  file_type: string
  architecture_family?: string
  model_kind: string
  file_size_bytes: number
  file_size_display: string
  load_time_ms: number
  inference_runtime: string
  precision: string
  input_type: string
  input_shape: Array<number | string>
  output_shape: Array<number | string>
  inputs: Array<{ name: string; type: string; shape: Array<number | string> }>
  outputs: Array<{ name: string; type: string; shape: Array<number | string> }>
  total_parameters: number
  layer_count: number
  weight_dtypes: Record<string, number>
  opset_version: number | null
  ir_version?: number | null
  producer?: string | null
  classes: Array<{ class_id: number; class_name: string }>
  inferred_class_count?: number | null
  can_export_onnx: boolean
  can_run_detection: boolean
  metadata: Record<string, unknown>
}

interface ConversionSummary {
  source: string
  output_filename: string
  target_format: string
  precision: string
  opset: number | null
  output_size_display: string
  conversion_time_ms: number
}

interface CompareModelSummary {
  model_name: string
  format: string
  architecture?: string
  load_time_ms: number
  avg_inference_ms: number
  total_detections: number
  avg_confidence: number
  max_confidence: number
  model_classes: string[]
  detected_classes: string[]
}

interface CompareImageResult {
  filename: string
  width: number
  height: number
  image_base64: string
  results_by_model: Array<{
    model_name: string
    format: string
    architecture?: string
    inference_ms: number
    detection_count: number
    avg_confidence: number
    detections: DetectionItem[]
    yolo_txt: string
  }>
}

interface CompareResponse {
  success: boolean
  total_images: number
  confidence: number
  scope: string
  models: CompareModelSummary[]
  images: CompareImageResult[]
}

interface ModelTestingPageProps {
  onBack: () => void
}

const MODEL_EXTENSIONS = ['.pt', '.onnx', '.pth', '.safetensors'] as const

const isSupportedModelFile = (name: string): boolean =>
  MODEL_EXTENSIONS.some(ext => name.toLowerCase().endsWith(ext))

const formatShape = (shape: Array<number | string> | undefined): string => {
  if (!shape || shape.length === 0) return 'N/A'
  return `[${shape.join(', ')}]`
}

const formatParams = (count: number): string => {
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(2)}M (${count.toLocaleString()})`
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K (${count.toLocaleString()})`
  return count.toLocaleString()
}

export default function ModelTestingPage({ onBack }: ModelTestingPageProps) {
  const [theme, , toggleTheme] = useAppTheme()
  const [activeTab, setActiveTab] = useState<StudioTab>('inspect')

  const [inspectSourceMode, setInspectSourceMode] = useState<'file' | 'folder'>('file')
  const [inspectFile, setInspectFile] = useState<File | null>(null)
  const [inspectFolderFiles, setInspectFolderFiles] = useState<File[]>([])
  const [inspectLoading, setInspectLoading] = useState(false)
  const [inspectError, setInspectError] = useState<string | null>(null)
  const [inspectResult, setInspectResult] = useState<InspectedModelDetails | null>(null)
  const inspectInputRef = useRef<HTMLInputElement>(null)
  const inspectFolderInputRef = useRef<HTMLInputElement>(null)

  const [convertFile, setConvertFile] = useState<File | null>(null)
  const [convertFolderFiles, setConvertFolderFiles] = useState<File[]>([])
  const [convertUseSystem, setConvertUseSystem] = useState(false)
  const [targetFormat, setTargetFormat] = useState<'onnx' | 'pt' | 'pth' | 'safetensors'>('onnx')
  const [precision, setPrecision] = useState<'fp32' | 'fp16' | 'int8'>('fp32')
  const [opset, setOpset] = useState<number>(17)
  const [convertLoading, setConvertLoading] = useState(false)
  const [convertError, setConvertError] = useState<string | null>(null)
  const [convertSummary, setConvertSummary] = useState<ConversionSummary | null>(null)
  const convertInputRef = useRef<HTMLInputElement>(null)
  const convertFolderInputRef = useRef<HTMLInputElement>(null)

  const [modelFile, setModelFile] = useState<File | null>(null)
  const [modelFolderFiles, setModelFolderFiles] = useState<File[]>([])
  const [useSystemModel, setUseSystemModel] = useState(true)
  const [testScope, setTestScope] = useState<'all' | 'plates_only'>('plates_only')
  const [preprocessMode, setPreprocessMode] = useState<'auto' | 'yolo' | 'imagenet' | 'raw_255'>('auto')
  const [uploadType, setUploadType] = useState<'files' | 'zip' | 'folder'>('files')
  const [selectedFiles, setSelectedFiles] = useState<File[]>([])
  const [confidence, setConfidence] = useState<number>(0.25)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [response, setResponse] = useState<ModelTestResponse | null>(null)
  const [activeIndex, setActiveIndex] = useState<number>(0)
  const [exportOpen, setExportOpen] = useState(false)
  const [exporting, setExporting] = useState(false)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const folderInputRef = useRef<HTMLInputElement>(null)
  const zipInputRef = useRef<HTMLInputElement>(null)
  const modelInputRef = useRef<HTMLInputElement>(null)
  const modelFolderInputRef = useRef<HTMLInputElement>(null)

  const [compareIncludeSystem, setCompareIncludeSystem] = useState(true)
  const [compareModels, setCompareModels] = useState<File[]>([])
  const [compareUploadType, setCompareUploadType] = useState<'files' | 'zip' | 'folder'>('files')
  const [compareImages, setCompareImages] = useState<File[]>([])
  const [compareConfidence, setCompareConfidence] = useState<number>(0.25)
  const [compareScope, setCompareScope] = useState<'all' | 'plates_only'>('all')
  const [comparePreprocessMode, setComparePreprocessMode] = useState<'auto' | 'yolo' | 'imagenet' | 'raw_255'>('auto')
  const [compareLoading, setCompareLoading] = useState(false)
  const [compareError, setCompareError] = useState<string | null>(null)
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null)
  const [compareImageIdx, setCompareImageIdx] = useState<number>(0)

  const compareModelInputRef = useRef<HTMLInputElement>(null)
  const compareFileInputRef = useRef<HTMLInputElement>(null)
  const compareZipInputRef = useRef<HTMLInputElement>(null)
  const compareFolderInputRef = useRef<HTMLInputElement>(null)

  const runInspect = async (file: File | null, useSystem: boolean, folderFiles: File[] = []) => {
    setInspectLoading(true)
    setInspectError(null)
    const formData = new FormData()
    if (useSystem) {
      formData.append('use_system_model', 'true')
    } else if (folderFiles.length > 0) {
      folderFiles.forEach(f => formData.append('model_folder_files', f, f.name))
    } else if (file) {
      formData.append('model_file', file, file.name)
    } else {
      setInspectLoading(false)
      return
    }

    try {
      const res = await fetch(`${API_BASE}/api/model-test/inspect`, {
        method: 'POST',
        body: formData,
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || 'Could not inspect this model.')
      }
      setInspectResult(data.details)
    } catch (err) {
      setInspectError(formatApiErrorMessage(err, 'Model inspection failed.'))
    } finally {
      setInspectLoading(false)
    }
  }

  const handleInspectFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    if (!isSupportedModelFile(file.name)) {
      setInspectError('Supported formats: .pt, .onnx, .pth, .safetensors')
      return
    }
    setInspectFolderFiles([])
    setInspectFile(file)
    void runInspect(file, false)
  }

  const handleInspectFolderChange = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : []
    e.target.value = ''
    if (files.length === 0) return
    const hasModel = files.some(f => isSupportedModelFile(f.name))
    if (!hasModel) {
      setInspectError('Selected folder does not contain a .pt, .onnx, .pth, or .safetensors model.')
      return
    }
    setInspectFile(null)
    setInspectFolderFiles(files)
    void runInspect(null, false, files)
  }

  const handleConvertFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    if (!isSupportedModelFile(file.name)) {
      setConvertError('Supported formats: .pt, .onnx, .pth, .safetensors')
      return
    }
    setConvertFolderFiles([])
    setConvertFile(file)
    setConvertUseSystem(false)
    setConvertError(null)
    setConvertSummary(null)
  }

  const handleConvertFolderChange = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : []
    e.target.value = ''
    if (files.length === 0) return
    if (!files.some(f => isSupportedModelFile(f.name))) {
      setConvertError('Selected folder does not contain a .pt, .onnx, .pth, or .safetensors model.')
      return
    }
    setConvertFile(null)
    setConvertFolderFiles(files)
    setConvertUseSystem(false)
    setConvertError(null)
    setConvertSummary(null)
  }

  const convertPrimaryModelName = useMemo(() => {
    if (convertUseSystem) return 'best.pt'
    if (convertFile) return convertFile.name
    const found = convertFolderFiles.find(f => isSupportedModelFile(f.name))
    return found ? found.name : ''
  }, [convertUseSystem, convertFile, convertFolderFiles])

  const predictedConvertedFilename = useMemo(() => {
    const baseName = convertPrimaryModelName
      ? convertPrimaryModelName.replace(/\.[^/.]+$/, '')
      : 'model'
    if (targetFormat === 'onnx') {
      return `${baseName}_${precision}_onnx_opset${opset}.onnx`
    }
    return `${baseName}_${precision}_${targetFormat}.${targetFormat}`
  }, [convertPrimaryModelName, targetFormat, precision, opset])

  const handleRunConvert = async () => {
    if (!convertUseSystem && !convertFile && convertFolderFiles.length === 0) {
      setConvertError('Please select a model file, model folder, or choose System best.pt.')
      return
    }

    setConvertLoading(true)
    setConvertError(null)
    setConvertSummary(null)

    const formData = new FormData()
    if (convertUseSystem) {
      formData.append('use_system_model', 'true')
    } else if (convertFolderFiles.length > 0) {
      convertFolderFiles.forEach(f => formData.append('model_folder_files', f, f.name))
    } else if (convertFile) {
      formData.append('model_file', convertFile, convertFile.name)
    }
    formData.append('target_format', targetFormat)
    formData.append('precision', precision)
    formData.append('opset', String(opset))

    try {
      const res = await fetch(`${API_BASE}/api/model-test/convert`, {
        method: 'POST',
        body: formData,
      })

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}))
        throw new Error(errData.detail || 'Conversion failed on server.')
      }

      const infoHeader = res.headers.get('X-Conversion-Info')
      let parsedInfo: ConversionSummary | null = null
      if (infoHeader) {
        try {
          parsedInfo = JSON.parse(infoHeader)
        } catch (parseErr) {
          console.warn('Could not parse X-Conversion-Info header:', parseErr)
          parsedInfo = null
        }
      }

      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = parsedInfo?.output_filename || predictedConvertedFilename
      document.body.appendChild(anchor)
      anchor.click()
      anchor.remove()
      URL.revokeObjectURL(url)

      setConvertSummary(
        parsedInfo || {
          source: convertPrimaryModelName || 'model',
          output_filename: predictedConvertedFilename,
          target_format: targetFormat,
          precision: precision.toUpperCase(),
          opset: targetFormat === 'onnx' ? opset : null,
          output_size_display: `${(blob.size / (1024 * 1024)).toFixed(2)} MB`,
          conversion_time_ms: 0,
        },
      )
    } catch (err) {
      setConvertError(formatApiErrorMessage(err, 'Model conversion failed.'))
    } finally {
      setConvertLoading(false)
    }
  }

  const handleModelChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0]
      if (!isSupportedModelFile(file.name)) {
        setError('Single Model Test supports .pt, .onnx, .pth, and .safetensors files.')
        return
      }
      setModelFolderFiles([])
      setModelFile(file)
      setUseSystemModel(false)
      setTestScope('all')
      setError(null)
    }
  }

  const handleModelFolderChange = (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files ? Array.from(e.target.files) : []
    e.target.value = ''
    if (files.length === 0) return
    if (!files.some(f => isSupportedModelFile(f.name))) {
      setError('Selected model folder does not contain a .pt, .onnx, .pth, or .safetensors file.')
      return
    }
    setModelFile(null)
    setModelFolderFiles(files)
    setUseSystemModel(false)
    setTestScope('all')
    setError(null)
  }

  const handleFilesChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      setSelectedFiles(Array.from(e.target.files))
      setError(null)
    }
  }

  const handleRunInference = async () => {
    if (selectedFiles.length === 0) {
      setError('Please select at least one image or a ZIP archive.')
      return
    }

    setLoading(true)
    setError(null)

    const formData = new FormData()
    if (!useSystemModel && modelFolderFiles.length > 0) {
      modelFolderFiles.forEach(f => formData.append('model_folder_files', f, f.name))
    } else if (!useSystemModel && modelFile) {
      formData.append('model_file', modelFile, modelFile.name)
    }
    formData.append('confidence', String(confidence))
    formData.append('scope', testScope)
    formData.append('preprocess_mode', preprocessMode)
    selectedFiles.forEach(file => formData.append('files', file, file.name))

    try {
      const res = await fetch(`${API_BASE}/api/model-test/run`, {
        method: 'POST',
        body: formData,
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || 'Inference failed on the server.')
      }
      setResponse(data)
      setActiveIndex(0)
    } catch (err) {
      setError(formatApiErrorMessage(err, 'An error occurred during inference.'))
    } finally {
      setLoading(false)
    }
  }

  const handleExport = async (format: 'labels_only' | 'images_labels') => {
    if (!response || !response.results.length) return
    setExporting(true)
    setExportOpen(false)

    try {
      const res = await fetch(`${API_BASE}/api/model-test/export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ format, results: response.results }),
      })
      if (!res.ok) throw new Error('Export failed on the server.')

      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download =
        format === 'labels_only'
          ? 'yolo_labels_only.zip'
          : 'yolo_dataset_images_labels.zip'
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to download export ZIP.')
    } finally {
      setExporting(false)
    }
  }

  const handleAddCompareModels = (e: ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return
    const incoming = Array.from(e.target.files)
    e.target.value = ''

    const valid: File[] = []
    for (const f of incoming) {
      if (!isSupportedModelFile(f.name)) {
        setCompareError(`Skipped "${f.name}": Comparison inference supports .pt, .onnx, .pth, and .safetensors models.`)
        continue
      }
      valid.push(f)
    }
    if (valid.length > 0) {
      setCompareModels(prev => [...prev, ...valid])
      setCompareError(null)
    }
  }

  const handleCompareImagesChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      setCompareImages(Array.from(e.target.files))
      setCompareError(null)
    }
  }

  const handleRunCompare = async () => {
    const totalCount = (compareIncludeSystem ? 1 : 0) + compareModels.length
    if (totalCount < 2) {
      setCompareError('Select at least 2 models to compare (e.g. System best.pt + uploaded model, or 2+ uploaded models).')
      return
    }
    if (compareImages.length === 0) {
      setCompareError('Please select at least one test image or ZIP archive.')
      return
    }

    setCompareLoading(true)
    setCompareError(null)

    const formData = new FormData()
    formData.append('include_system_model', String(compareIncludeSystem))
    formData.append('confidence', String(compareConfidence))
    formData.append('scope', compareScope)
    formData.append('preprocess_mode', comparePreprocessMode)
    compareModels.forEach(m => formData.append('model_files', m, m.name))
    compareImages.forEach(img => formData.append('files', img, img.name))

    try {
      const res = await fetch(`${API_BASE}/api/model-test/compare`, {
        method: 'POST',
        body: formData,
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || 'Comparison failed on server.')
      }
      setCompareResult(data)
      setCompareImageIdx(0)
    } catch (err) {
      setCompareError(formatApiErrorMessage(err, 'Model comparison failed.'))
    } finally {
      setCompareLoading(false)
    }
  }

  const activeResult: ImageResult | undefined = response?.results[activeIndex]
  const activeCompareImage: CompareImageResult | undefined = compareResult?.images[compareImageIdx]

  const bestAccuracyModelName = useMemo(() => {
    if (!compareResult || !compareResult.models.length) return null
    const sorted = [...compareResult.models].sort((a, b) => b.avg_confidence - a.avg_confidence)
    return sorted[0]?.avg_confidence > 0 ? sorted[0].model_name : null
  }, [compareResult])

  return (
    <div className={`test-page-container ${theme}`}>
      {/* TOP NAVIGATION BAR */}
      <header className="test-header">
        <div className="test-header-left">
          <button type="button" className="test-back-btn" onClick={onBack}>
            <ArrowLeft size={16} />
            <span>Home</span>
          </button>
          <div className="test-title-wrap">
            <WiitronicsLogo size="sm" />
            <div>
              <h2>Model Testing Studio</h2>
              <span>Inspect, Convert, Test & Compare Models</span>
            </div>
          </div>
        </div>

        {/* CENTER MODE TABS */}
        <nav className="test-mode-nav" aria-label="Studio modes">
          <button
            type="button"
            className={`test-mode-tab ${activeTab === 'inspect' ? 'active' : ''}`}
            onClick={() => setActiveTab('inspect')}
          >
            <SearchCheck size={15} />
            <span>Inspect Model</span>
          </button>
          <button
            type="button"
            className={`test-mode-tab ${activeTab === 'convert' ? 'active' : ''}`}
            onClick={() => setActiveTab('convert')}
          >
            <ArrowRightLeft size={15} />
            <span>Convert Model</span>
          </button>
          <button
            type="button"
            className={`test-mode-tab ${activeTab === 'test' ? 'active' : ''}`}
            onClick={() => setActiveTab('test')}
          >
            <Sparkles size={15} />
            <span>Single Test</span>
          </button>
          <button
            type="button"
            className={`test-mode-tab ${activeTab === 'compare' ? 'active' : ''}`}
            onClick={() => setActiveTab('compare')}
          >
            <GitCompare size={15} />
            <span>Compare Models</span>
          </button>
        </nav>

        {/* RIGHT ACTIONS: THEME TOGGLE + EXPORT */}
        <div className="test-header-right">
          <button
            type="button"
            className="test-theme-btn"
            onClick={toggleTheme}
            title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          >
            {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
            <span>{theme === 'dark' ? 'Light' : 'Dark'}</span>
          </button>

          {activeTab === 'test' && (
            <div className="test-export-wrapper">
              <button
                type="button"
                className="test-export-btn"
                disabled={!response || !response.results.length || exporting}
                onClick={() => setExportOpen(open => !open)}
                title="Download results in preferred format"
              >
                <Download size={15} />
                <span>{exporting ? 'Zipping...' : 'Download Results'}</span>
                <span className="test-caret">▾</span>
              </button>

              {exportOpen && (
                <div className="test-export-menu">
                  <button
                    type="button"
                    className="test-export-item"
                    onClick={() => handleExport('labels_only')}
                  >
                    <strong>Labels Only (.txt ZIP)</strong>
                    <span>YOLO format coordinates for all detections</span>
                  </button>

                  <button
                    type="button"
                    className="test-export-item"
                    onClick={() => handleExport('images_labels')}
                  >
                    <strong>Images + Labels (ZIP)</strong>
                    <span>Full dataset ready for YOLO training</span>
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </header>

      {/* ==================== TAB 1: MODEL INSPECTOR ==================== */}
      {activeTab === 'inspect' && (
        <div className="test-workspace">
          <aside className="test-sidebar">
            <div className="test-section-title">
              <SearchCheck size={16} />
              <b>Upload Any Model</b>
            </div>

            <div className="test-type-tabs">
              <button
                type="button"
                className={inspectSourceMode === 'file' ? 'active' : ''}
                onClick={() => {
                  setInspectSourceMode('file')
                  setInspectFolderFiles([])
                  setInspectError(null)
                }}
              >
                <UploadCloud size={14} />
                Model File
              </button>
              <button
                type="button"
                className={inspectSourceMode === 'folder' ? 'active' : ''}
                onClick={() => {
                  setInspectSourceMode('folder')
                  setInspectFile(null)
                  setInspectError(null)
                }}
              >
                <FolderUp size={14} />
                Model Folder
              </button>
            </div>

            <div
              className="test-dropzone"
              onClick={() => {
                if (inspectSourceMode === 'folder') {
                  inspectFolderInputRef.current?.click()
                } else {
                  inspectInputRef.current?.click()
                }
              }}
            >
              <UploadCloud size={32} className="test-drop-icon" />
              <p>
                {inspectSourceMode === 'folder'
                  ? inspectFolderFiles.length > 0
                    ? `${inspectFolderFiles.length} folder file(s) loaded`
                    : 'Click to upload model folder'
                  : inspectFile
                    ? inspectFile.name
                    : 'Click to upload model file'}
              </p>
              <small>
                {inspectSourceMode === 'folder'
                  ? 'Reads .pt, .onnx, .pth, .safetensors + config.json / data.yaml / classes.txt'
                  : 'Supports .pt, .onnx, .pth, .safetensors'}
              </small>
              <input
                ref={inspectInputRef}
                type="file"
                accept=".pt,.onnx,.pth,.safetensors"
                style={{ display: 'none' }}
                onChange={handleInspectFileChange}
              />
              <input
                ref={inspectFolderInputRef}
                type="file"
                {...({ webkitdirectory: '', directory: '' } as any)}
                style={{ display: 'none' }}
                onChange={handleInspectFolderChange}
              />
            </div>

            <button
              type="button"
              className="test-secondary-btn"
              disabled={inspectLoading}
              onClick={() => {
                setInspectFile(null)
                setInspectFolderFiles([])
                void runInspect(null, true)
              }}
            >
              <Cpu size={15} />
              <span>Inspect System best.pt</span>
            </button>

            {(inspectFile || inspectFolderFiles.length > 0) && (
              <button
                type="button"
                className="test-run-btn"
                disabled={inspectLoading}
                onClick={() => void runInspect(inspectFile, false, inspectFolderFiles)}
              >
                {inspectLoading ? (
                  <>
                    <Loader2 size={16} className="test-spin" />
                    <span>Inspecting Model...</span>
                  </>
                ) : (
                  <>
                    <SearchCheck size={16} />
                    <span>
                      Re-Inspect{' '}
                      {inspectFile
                        ? inspectFile.name
                        : inspectFolderFiles.find(f => isSupportedModelFile(f.name))?.name || 'Folder'}
                    </span>
                  </>
                )}
              </button>
            )}

            {inspectError && <div className="test-error-box">{inspectError}</div>}

            <div className="test-info-note">
              <Info size={15} />
              <span>
                Inspects architecture family, tensor precision, input/output shapes, parameter count,
                load time, inference engine, and class IDs/names.
              </span>
            </div>
          </aside>

          <main className="test-main test-scroll-main">
            {inspectLoading ? (
              <div className="test-empty-state">
                <Loader2 size={44} className="test-spin test-empty-icon" />
                <h3>Analyzing Model Structure...</h3>
                <p>Reading architecture, input/output shapes, runtime metadata, and classes.</p>
              </div>
            ) : inspectResult ? (
              <div className="studio-panel-stack">
                {/* KPI ROW */}
                <div className="test-metrics-bar">
                  <div className="test-metric">
                    <b className="text-blue">{inspectResult.file_type}</b>
                    <span>File Type</span>
                  </div>
                  <div className="test-metric">
                    <b>{inspectResult.file_size_display}</b>
                    <span>File Size</span>
                  </div>
                  <div className="test-metric">
                    <b className="text-green">{inspectResult.load_time_ms} ms</b>
                    <span>Load Time</span>
                  </div>
                  <div className="test-metric">
                    <b>{formatParams(inspectResult.total_parameters)}</b>
                    <span>Total Parameters</span>
                  </div>
                  <div className="test-metric">
                    <b>{inspectResult.layer_count}</b>
                    <span>Layers / Nodes</span>
                  </div>
                </div>

                {/* DETAIL CARDS GRID */}
                <div className="studio-grid-2">
                  <div className="studio-card">
                    <div className="studio-card-header">
                      <Cpu size={16} />
                      <h3>Model & Runtime Details</h3>
                    </div>
                    <div className="studio-kv-list">
                      <div><span>Filename</span><strong>{inspectResult.filename}</strong></div>
                      <div><span>Architecture Family</span><strong>{inspectResult.architecture_family || inspectResult.model_kind}</strong></div>
                      <div><span>Model Kind</span><strong>{inspectResult.model_kind}</strong></div>
                      <div><span>Inference Runtime</span><strong>{inspectResult.inference_runtime}</strong></div>
                      <div><span>Primary Precision</span><strong>{inspectResult.precision}</strong></div>
                      <div><span>ONNX Opset</span><strong>{inspectResult.opset_version ?? 'N/A'}</strong></div>
                      <div><span>Can Run Detection</span><strong>{inspectResult.can_run_detection ? 'Yes' : 'Weights only (needs graph/config)'}</strong></div>
                      <div><span>Can Export to ONNX</span><strong>{inspectResult.can_export_onnx ? 'Yes' : 'Weights only (needs graph/config)'}</strong></div>
                    </div>
                  </div>

                  <div className="studio-card">
                    <div className="studio-card-header">
                      <Layers size={16} />
                      <h3>Input / Output & Precision</h3>
                    </div>
                    <div className="studio-kv-list">
                      <div><span>Input Type</span><strong>{inspectResult.input_type || 'N/A'}</strong></div>
                      <div><span>Input Shape</span><strong className="mono">{formatShape(inspectResult.input_shape)}</strong></div>
                      <div><span>Output Shape</span><strong className="mono">{formatShape(inspectResult.output_shape)}</strong></div>
                      {inspectResult.inputs.length > 1 && (
                        <div>
                          <span>All Inputs ({inspectResult.inputs.length})</span>
                          <strong className="mono">
                            {inspectResult.inputs.map(i => `${i.name}${formatShape(i.shape)}`).join(', ')}
                          </strong>
                        </div>
                      )}
                      {inspectResult.outputs.length > 1 && (
                        <div>
                          <span>All Outputs ({inspectResult.outputs.length})</span>
                          <strong className="mono">
                            {inspectResult.outputs.map(o => `${o.name}${formatShape(o.shape)}`).join(', ')}
                          </strong>
                        </div>
                      )}
                      <div>
                        <span>Weight DTypes</span>
                        <strong>
                          {Object.entries(inspectResult.weight_dtypes)
                            .map(([dt, cnt]) => `${dt}: ${cnt.toLocaleString()}`)
                            .join(' · ') || 'N/A'}
                        </strong>
                      </div>
                    </div>
                  </div>
                </div>

                {/* CLASSES CARD */}
                <div className="studio-card">
                  <div className="studio-card-header">
                    <Sparkles size={16} />
                    <h3>
                      Class IDs & Class Names (
                      {inspectResult.classes.length > 0
                        ? inspectResult.classes.length
                        : inspectResult.inferred_class_count ?? 0}
                      )
                    </h3>
                  </div>
                  {inspectResult.classes.length > 0 ? (
                    <div className="studio-class-grid">
                      {inspectResult.classes.map(cls => (
                        <div key={cls.class_id} className="studio-class-chip">
                          <span className="studio-class-id">{cls.class_id}</span>
                          <span className="studio-class-name">{cls.class_name}</span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="studio-muted-text">
                      {inspectResult.inferred_class_count
                        ? `Detected ${inspectResult.inferred_class_count} output class(es) from model head, but no text labels are embedded in this file. Upload the model folder with config.json / data.yaml / classes.txt to resolve class names.`
                        : 'No class names embedded inside this file. Upload a model folder containing config.json / data.yaml / classes.txt to resolve class labels.'}
                    </p>
                  )}
                </div>
              </div>
            ) : (
              <div className="test-empty-state">
                <SearchCheck size={48} className="test-empty-icon" />
                <h3>Model Inspector</h3>
                <p>
                  Upload any <strong>.pt, .onnx, .pth, or .safetensors</strong> file or model folder on the left
                  (or inspect System <strong>best.pt</strong>) to see architecture details, input/output shapes,
                  inference backend, and class IDs/names.
                </p>
              </div>
            )}
          </main>
        </div>
      )}

      {/* ==================== TAB 2: MODEL CONVERTER ==================== */}
      {activeTab === 'convert' && (
        <div className="test-workspace">
          <aside className="test-sidebar">
            <div className="test-section-title">
              <ArrowRightLeft size={16} />
              <b>1. Source Model</b>
            </div>

            <div className="test-model-card">
              <label className="test-radio-label">
                <input
                  type="radio"
                  name="convert_source"
                  checked={convertUseSystem}
                  onChange={() => {
                    setConvertUseSystem(true)
                    setConvertFile(null)
                    setConvertFolderFiles([])
                    setConvertError(null)
                  }}
                />
                <div>
                  <strong>System Model (best.pt)</strong>
                  <span>Convert built-in YOLO plate detector</span>
                </div>
              </label>

              <label className="test-radio-label">
                <input
                  type="radio"
                  name="convert_source"
                  checked={!convertUseSystem && convertFolderFiles.length === 0}
                  onChange={() => {
                    setConvertUseSystem(false)
                    setConvertFolderFiles([])
                    convertInputRef.current?.click()
                  }}
                />
                <div>
                  <strong>Upload Model File</strong>
                  <span>
                    {convertFile
                      ? convertFile.name
                      : 'Supports .pt, .onnx, .pth, .safetensors'}
                  </span>
                </div>
              </label>

              <label className="test-radio-label">
                <input
                  type="radio"
                  name="convert_source"
                  checked={!convertUseSystem && convertFolderFiles.length > 0}
                  onChange={() => {
                    setConvertUseSystem(false)
                    setConvertFile(null)
                    convertFolderInputRef.current?.click()
                  }}
                />
                <div>
                  <strong>Upload Model Folder</strong>
                  <span>
                    {convertFolderFiles.length > 0
                      ? `${convertPrimaryModelName} (+${convertFolderFiles.length - 1} file(s))`
                      : 'Model + companion .yaml / config.json'}
                  </span>
                </div>
              </label>

              <input
                ref={convertInputRef}
                type="file"
                accept=".pt,.onnx,.pth,.safetensors"
                style={{ display: 'none' }}
                onChange={handleConvertFileChange}
              />
              <input
                ref={convertFolderInputRef}
                type="file"
                {...({ webkitdirectory: '', directory: '' } as any)}
                style={{ display: 'none' }}
                onChange={handleConvertFolderChange}
              />
            </div>

            <div className="test-section-title">
              <Sliders size={16} />
              <b>2. Target Format & Precision</b>
            </div>

            <label className="studio-field">
              <span>Target Output Format</span>
              <select
                value={targetFormat}
                onChange={e => setTargetFormat(e.target.value as typeof targetFormat)}
              >
                <option value="onnx">ONNX (.onnx)</option>
                <option value="pt">PyTorch (.pt)</option>
                <option value="pth">PyTorch State (.pth)</option>
                <option value="safetensors">SafeTensors (.safetensors)</option>
              </select>
            </label>

            <label className="studio-field">
              <span>Inference Precision</span>
              <div className="studio-pill-group">
                {(['fp32', 'fp16', 'int8'] as const).map(p => (
                  <button
                    key={p}
                    type="button"
                    className={precision === p ? 'active' : ''}
                    onClick={() => setPrecision(p)}
                  >
                    {p.toUpperCase()}
                  </button>
                ))}
              </div>
            </label>

            {targetFormat === 'onnx' && (
              <label className="studio-field">
                <span>ONNX Opset Version</span>
                <select
                  value={opset}
                  onChange={e => setOpset(Number(e.target.value))}
                >
                  {[12, 13, 14, 15, 16, 17, 18, 19, 20, 21].map(v => (
                    <option key={v} value={v}>
                      Opset {v} {v === 17 ? '(Recommended)' : ''}
                    </option>
                  ))}
                </select>
              </label>
            )}

            <div className="studio-preview-name">
              <span>Output Filename</span>
              <strong className="mono">{predictedConvertedFilename}</strong>
            </div>

            <button
              type="button"
              className="test-run-btn"
              disabled={convertLoading || (!convertUseSystem && !convertFile && convertFolderFiles.length === 0)}
              onClick={() => void handleRunConvert()}
            >
              {convertLoading ? (
                <>
                  <Loader2 size={16} className="test-spin" />
                  <span>Converting Model...</span>
                </>
              ) : (
                <>
                  <Download size={16} />
                  <span>Convert & Download</span>
                </>
              )}
            </button>

            {convertError && <div className="test-error-box">{convertError}</div>}
          </aside>

          <main className="test-main test-scroll-main">
            {convertSummary ? (
              <div className="studio-panel-stack">
                <div className="studio-success-banner">
                  <CheckCircle2 size={20} />
                  <div>
                    <strong>Conversion Complete — Download Started</strong>
                    <p>
                      Generated <span className="mono">{convertSummary.output_filename}</span> ({convertSummary.output_size_display})
                    </p>
                  </div>
                </div>

                <div className="studio-card">
                  <div className="studio-card-header">
                    <ArrowRightLeft size={16} />
                    <h3>Conversion Summary</h3>
                  </div>
                  <div className="studio-kv-list">
                    <div><span>Source Model</span><strong>{convertSummary.source}</strong></div>
                    <div><span>Output File</span><strong className="mono">{convertSummary.output_filename}</strong></div>
                    <div><span>Target Format</span><strong>.{convertSummary.target_format}</strong></div>
                    <div><span>Precision</span><strong>{convertSummary.precision}</strong></div>
                    <div><span>ONNX Opset</span><strong>{convertSummary.opset ?? 'N/A'}</strong></div>
                    <div><span>Output Size</span><strong>{convertSummary.output_size_display}</strong></div>
                    <div><span>Conversion Time</span><strong>{convertSummary.conversion_time_ms} ms</strong></div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="test-empty-state">
                <ArrowRightLeft size={48} className="test-empty-icon" />
                <h3>Model Format & Precision Converter</h3>
                <p>
                  Convert between <strong>.pt, .onnx, .pth, and .safetensors</strong> with{' '}
                  <strong>FP32, FP16, or INT8</strong> precision and selectable ONNX{' '}
                  <strong>Opset (12–21)</strong>. Example: <code>best.pt</code> →{' '}
                  <code>best_fp32_onnx_opset17.onnx</code>.
                </p>
              </div>
            )}
          </main>
        </div>
      )}

      {/* ==================== TAB 3: SINGLE MODEL TEST ==================== */}
      {activeTab === 'test' && (
        <div className="test-workspace">
          <aside className="test-sidebar">
            <div className="test-section-title">
              <Cpu size={16} />
              <b>1. Model Selection</b>
            </div>

            <div className="test-model-card">
              <label className="test-radio-label">
                <input
                  type="radio"
                  name="model_choice"
                  checked={useSystemModel}
                  onChange={() => {
                    setUseSystemModel(true)
                    setModelFile(null)
                    setModelFolderFiles([])
                    setTestScope('plates_only')
                  }}
                />
                <div>
                  <strong>System Model (best.pt)</strong>
                  <span>Built-in verified YOLO number plate detector</span>
                </div>
              </label>

              <label className="test-radio-label">
                <input
                  type="radio"
                  name="model_choice"
                  checked={!useSystemModel && modelFolderFiles.length === 0}
                  onChange={() => {
                    setUseSystemModel(false)
                    setModelFolderFiles([])
                    modelInputRef.current?.click()
                  }}
                />
                <div>
                  <strong>Custom Model (.pt / .onnx / .pth / .safetensors)</strong>
                  <span>{modelFile ? modelFile.name : 'YOLO, DETR, RF-DETR, RT-DETR, TorchVision, ONNX'}</span>
                </div>
              </label>

              <label className="test-radio-label">
                <input
                  type="radio"
                  name="model_choice"
                  checked={!useSystemModel && modelFolderFiles.length > 0}
                  onChange={() => {
                    setUseSystemModel(false)
                    setModelFile(null)
                    modelFolderInputRef.current?.click()
                  }}
                />
                <div>
                  <strong>Custom Model Folder</strong>
                  <span>
                    {modelFolderFiles.length > 0
                      ? `${modelFolderFiles.find(f => isSupportedModelFile(f.name))?.name || 'Model'} (+${modelFolderFiles.length - 1})`
                      : 'Model + config.json / data.yaml / classes.txt'}
                  </span>
                </div>
              </label>

              <input
                ref={modelInputRef}
                type="file"
                accept=".pt,.onnx,.pth,.safetensors"
                style={{ display: 'none' }}
                onChange={handleModelChange}
              />
              <input
                ref={modelFolderInputRef}
                type="file"
                {...({ webkitdirectory: '', directory: '' } as any)}
                style={{ display: 'none' }}
                onChange={handleModelFolderChange}
              />
            </div>

            <div className="studio-pill-group">
              <button
                type="button"
                className={testScope === 'all' ? 'active' : ''}
                onClick={() => setTestScope('all')}
              >
                All Classes
              </button>
              <button
                type="button"
                className={testScope === 'plates_only' ? 'active' : ''}
                onClick={() => setTestScope('plates_only')}
              >
                Plates Only
              </button>
            </div>

            <label className="studio-field">
              <span>Input Normalization</span>
              <select
                value={preprocessMode}
                onChange={e => setPreprocessMode(e.target.value as typeof preprocessMode)}
              >
                <option value="auto">Auto (Detect Architecture)</option>
                <option value="yolo">YOLO / TorchVision (0–1 RGB)</option>
                <option value="imagenet">ImageNet Mean/Std (DETR / RF-DETR)</option>
                <option value="raw_255">Raw 0–255 Pixels (YOLOX / TF)</option>
              </select>
            </label>

            <div className="test-section-title">
              <UploadCloud size={16} />
              <b>2. Input Images</b>
            </div>

            <div className="test-type-tabs">
              <button
                type="button"
                className={uploadType === 'files' ? 'active' : ''}
                onClick={() => {
                  setUploadType('files')
                  setSelectedFiles([])
                }}
              >
                <ImageIcon size={14} />
                Files
              </button>
              <button
                type="button"
                className={uploadType === 'zip' ? 'active' : ''}
                onClick={() => {
                  setUploadType('zip')
                  setSelectedFiles([])
                }}
              >
                <FileArchive size={14} />
                ZIP
              </button>
              <button
                type="button"
                className={uploadType === 'folder' ? 'active' : ''}
                onClick={() => {
                  setUploadType('folder')
                  setSelectedFiles([])
                }}
              >
                <FolderUp size={14} />
                Folder
              </button>
            </div>

            <div
              className="test-dropzone"
              onClick={() => {
                if (uploadType === 'files') fileInputRef.current?.click()
                else if (uploadType === 'zip') zipInputRef.current?.click()
                else folderInputRef.current?.click()
              }}
            >
              <UploadCloud size={30} className="test-drop-icon" />
              <p>
                {uploadType === 'files' && 'Click to browse image files'}
                {uploadType === 'zip' && 'Click to select a ZIP archive'}
                {uploadType === 'folder' && 'Click to select an image folder'}
              </p>
              <small>
                {selectedFiles.length > 0
                  ? `${selectedFiles.length} file(s) selected`
                  : 'Supports .jpg, .png, .webp, .zip'}
              </small>

              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept="image/*"
                style={{ display: 'none' }}
                onChange={handleFilesChange}
              />
              <input
                ref={zipInputRef}
                type="file"
                accept=".zip"
                style={{ display: 'none' }}
                onChange={handleFilesChange}
              />
              <input
                ref={folderInputRef}
                type="file"
                {...({ webkitdirectory: '', directory: '' } as any)}
                style={{ display: 'none' }}
                onChange={handleFilesChange}
              />
            </div>

            <div className="test-section-title">
              <Sliders size={16} />
              <b>3. Confidence Threshold</b>
              <span className="test-conf-val">{Math.round(confidence * 100)}%</span>
            </div>

            <div className="test-slider-wrap">
              <input
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                value={confidence}
                onChange={e => setConfidence(parseFloat(e.target.value))}
              />
            </div>

            <button
              type="button"
              className="test-run-btn"
              disabled={loading || selectedFiles.length === 0}
              onClick={handleRunInference}
            >
              {loading ? (
                <>
                  <Loader2 size={16} className="test-spin" />
                  <span>Running Detection...</span>
                </>
              ) : (
                <>
                  <Sparkles size={16} />
                  <span>Run Detection</span>
                </>
              )}
            </button>

            {error && <div className="test-error-box">{error}</div>}
          </aside>

          <main className="test-main">
            <div className="test-metrics-bar">
              <div className="test-metric">
                <b>{response ? response.total_images : 0}</b>
                <span>Images Tested</span>
              </div>
              <div className="test-metric">
                <b className="text-green">{response ? response.total_detections : 0}</b>
                <span>Detections</span>
              </div>
              <div className="test-metric">
                <b>{response ? `${(response.avg_confidence * 100).toFixed(1)}%` : '0%'}</b>
                <span>Avg Confidence</span>
              </div>
              <div className="test-metric">
                <b>{response?.avg_inference_ms ? `${response.avg_inference_ms} ms` : '0 ms'}</b>
                <span>Avg Inference</span>
              </div>
              <div className="test-metric">
                <b className="text-blue">
                  {response?.model_name || (useSystemModel ? 'System best.pt' : modelFile?.name || 'Custom')}
                </b>
                <span>{response?.architecture || 'Active Model'}</span>
              </div>
            </div>

            {response?.warning && (
              <div className="test-warning-banner">
                <AlertTriangle size={18} className="test-warning-icon" />
                <div className="test-warning-content">
                  <strong>Plate / Licence-Plate Filter Active</strong>
                  <p>{response.warning}</p>
                </div>
              </div>
            )}

            {response && response.results.length > 0 ? (
              <div className="test-display-area">
                <div className="test-preview-box">
                  {activeResult && (
                    <div className="test-image-frame">
                      <img src={activeResult.image_base64} alt={activeResult.filename} />
                      <svg viewBox="0 0 1 1" preserveAspectRatio="none">
                        {activeResult.detections.map((det, idx) => {
                          const [xc, yc, w, h] = det.yolo
                          const x = xc - w / 2
                          const y = yc - h / 2
                          return (
                            <g key={idx}>
                              <rect x={x} y={y} width={w} height={h} className="test-bbox" />
                              <rect
                                x={x}
                                y={Math.max(0, y - 0.045)}
                                width={Math.min(Math.max(w, 0.16), 0.34)}
                                height={0.04}
                                className="test-bbox-tag"
                              />
                              <text
                                x={x + 0.008}
                                y={Math.max(0, y - 0.045) + 0.028}
                                className="test-bbox-text"
                                fontSize="0.026"
                              >
                                {det.class_name} · {(det.confidence * 100).toFixed(0)}%
                              </text>
                            </g>
                          )
                        })}
                      </svg>
                    </div>
                  )}
                </div>

                <div className="test-details-pane">
                  <div className="test-details-header">
                    <b>{activeResult?.filename}</b>
                    <span>
                      {activeResult?.width} × {activeResult?.height} px ·{' '}
                      {activeResult?.detections.length} detection(s)
                      {activeResult?.inference_ms ? ` · ${activeResult.inference_ms} ms` : ''}
                    </span>
                  </div>

                  <div className="test-pane-section">
                    <div className="test-subheading">YOLO Label Output</div>
                    <pre className="test-yolo-txt">
                      {activeResult?.yolo_txt || 'No object detected in this image.'}
                    </pre>
                    <small className="test-hint">
                      Format: &lt;class_id&gt; &lt;x_center&gt; &lt;y_center&gt; &lt;width&gt; &lt;height&gt;
                    </small>
                  </div>

                  <div className="test-pane-section">
                    <div className="test-subheading">Detections</div>
                    <div className="test-det-list">
                      {activeResult?.detections.map((det, idx) => (
                        <div key={idx} className="test-det-card">
                          <span className="test-det-idx">{idx + 1}</span>
                          <div>
                            <strong>{det.class_name}</strong>
                            <small>Confidence: {(det.confidence * 100).toFixed(1)}%</small>
                          </div>
                          <span className="test-det-coords">[{det.box.join(', ')}]</span>
                        </div>
                      ))}
                      {activeResult?.detections.length === 0 && (
                        <p className="test-no-det">
                          No detection above {Math.round(confidence * 100)}% threshold.
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="test-pane-section test-thumbs-section">
                    <div className="test-subheading">All Tested Images ({response.results.length})</div>
                    <div className="test-thumb-grid">
                      {response.results.map((res, idx) => (
                        <button
                          key={idx}
                          type="button"
                          className={`test-thumb-btn ${idx === activeIndex ? 'active' : ''}`}
                          onClick={() => setActiveIndex(idx)}
                        >
                          <img src={res.image_base64} alt={res.filename} />
                          <span className="test-thumb-count">{res.detections.length}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="test-empty-state">
                <Cpu size={48} className="test-empty-icon" />
                <h3>Ready for Model Verification</h3>
                <p>
                  Select System <strong>best.pt</strong> or upload any{' '}
                  <strong>.pt, .onnx, .pth, or .safetensors</strong> model or folder (YOLO, DETR,
                  RF-DETR, RT-DETR, TorchVision, Apache/ONNX), choose images, and click{' '}
                  <strong>Run Detection</strong>.
                </p>
              </div>
            )}
          </main>
        </div>
      )}

      {/* ==================== TAB 4: MODEL COMPARISON ==================== */}
      {activeTab === 'compare' && (
        <div className="test-workspace">
          <aside className="test-sidebar">
            <div className="test-section-title">
              <GitCompare size={16} />
              <b>1. Models to Compare (2+)</b>
            </div>

            <div className="test-model-card">
              <label className="test-radio-label">
                <input
                  type="checkbox"
                  checked={compareIncludeSystem}
                  onChange={e => setCompareIncludeSystem(e.target.checked)}
                />
                <div>
                  <strong>Include System best.pt</strong>
                  <span>Baseline plate detector</span>
                </div>
              </label>

              {compareModels.map((file, idx) => (
                <div key={`${file.name}-${idx}`} className="compare-model-item">
                  <span title={file.name}>{file.name}</span>
                  <button
                    type="button"
                    onClick={() =>
                      setCompareModels(prev => prev.filter((_, i) => i !== idx))
                    }
                    title="Remove model"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))}

              <button
                type="button"
                className="test-secondary-btn"
                onClick={() => compareModelInputRef.current?.click()}
              >
                <Plus size={15} />
                <span>Add .pt / .onnx / .pth / .safetensors</span>
              </button>

              <input
                ref={compareModelInputRef}
                type="file"
                multiple
                accept=".pt,.onnx,.pth,.safetensors"
                style={{ display: 'none' }}
                onChange={handleAddCompareModels}
              />
            </div>

            <div className="studio-pill-group">
              <button
                type="button"
                className={compareScope === 'all' ? 'active' : ''}
                onClick={() => setCompareScope('all')}
              >
                All Classes
              </button>
              <button
                type="button"
                className={compareScope === 'plates_only' ? 'active' : ''}
                onClick={() => setCompareScope('plates_only')}
              >
                Plates Only
              </button>
            </div>

            <label className="studio-field">
              <span>Input Normalization</span>
              <select
                value={comparePreprocessMode}
                onChange={e => setComparePreprocessMode(e.target.value as typeof comparePreprocessMode)}
              >
                <option value="auto">Auto (Detect Architecture)</option>
                <option value="yolo">YOLO / TorchVision (0–1 RGB)</option>
                <option value="imagenet">ImageNet Mean/Std (DETR / RF-DETR)</option>
                <option value="raw_255">Raw 0–255 Pixels (YOLOX / TF)</option>
              </select>
            </label>

            <div className="test-section-title">
              <UploadCloud size={16} />
              <b>2. Test Images</b>
            </div>

            <div className="test-type-tabs">
              <button
                type="button"
                className={compareUploadType === 'files' ? 'active' : ''}
                onClick={() => {
                  setCompareUploadType('files')
                  setCompareImages([])
                }}
              >
                <ImageIcon size={14} />
                Files
              </button>
              <button
                type="button"
                className={compareUploadType === 'zip' ? 'active' : ''}
                onClick={() => {
                  setCompareUploadType('zip')
                  setCompareImages([])
                }}
              >
                <FileArchive size={14} />
                ZIP
              </button>
              <button
                type="button"
                className={compareUploadType === 'folder' ? 'active' : ''}
                onClick={() => {
                  setCompareUploadType('folder')
                  setCompareImages([])
                }}
              >
                <FolderUp size={14} />
                Folder
              </button>
            </div>

            <div
              className="test-dropzone"
              onClick={() => {
                if (compareUploadType === 'files') compareFileInputRef.current?.click()
                else if (compareUploadType === 'zip') compareZipInputRef.current?.click()
                else compareFolderInputRef.current?.click()
              }}
            >
              <UploadCloud size={28} className="test-drop-icon" />
              <p>Select images to compare across models</p>
              <small>
                {compareImages.length > 0
                  ? `${compareImages.length} file(s) selected`
                  : 'Supports .jpg, .png, .webp, .zip'}
              </small>
              <input
                ref={compareFileInputRef}
                type="file"
                multiple
                accept="image/*"
                style={{ display: 'none' }}
                onChange={handleCompareImagesChange}
              />
              <input
                ref={compareZipInputRef}
                type="file"
                accept=".zip"
                style={{ display: 'none' }}
                onChange={handleCompareImagesChange}
              />
              <input
                ref={compareFolderInputRef}
                type="file"
                {...({ webkitdirectory: '', directory: '' } as any)}
                style={{ display: 'none' }}
                onChange={handleCompareImagesChange}
              />
            </div>

            <div className="test-section-title">
              <Sliders size={16} />
              <b>3. Confidence Threshold</b>
              <span className="test-conf-val">{Math.round(compareConfidence * 100)}%</span>
            </div>
            <div className="test-slider-wrap">
              <input
                type="range"
                min="0.05"
                max="0.95"
                step="0.05"
                value={compareConfidence}
                onChange={e => setCompareConfidence(parseFloat(e.target.value))}
              />
            </div>

            <button
              type="button"
              className="test-run-btn"
              disabled={compareLoading || compareImages.length === 0}
              onClick={() => void handleRunCompare()}
            >
              {compareLoading ? (
                <>
                  <Loader2 size={16} className="test-spin" />
                  <span>Comparing Models...</span>
                </>
              ) : (
                <>
                  <GitCompare size={16} />
                  <span>Run Model Comparison</span>
                </>
              )}
            </button>

            {compareError && <div className="test-error-box">{compareError}</div>}
          </aside>

          <main className="test-main test-scroll-main">
            {compareResult ? (
              <div className="studio-panel-stack">
                {/* BENCHMARK SUMMARY TABLE */}
                <div className="studio-card">
                  <div className="studio-card-header">
                    <GitCompare size={16} />
                    <h3>Accuracy & Speed Comparison ({compareResult.total_images} Image(s))</h3>
                  </div>
                  <TableViewWrapper title="Model Benchmark Comparison">
                    <table className="studio-table">
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th>Format</th>
                          <th>Architecture</th>
                          <th>Load Time</th>
                          <th>Avg Inference</th>
                          <th>Detections</th>
                          <th>Avg Accuracy / Conf</th>
                          <th>Max Conf</th>
                          <th>Detected Classes</th>
                        </tr>
                      </thead>
                      <tbody>
                        {compareResult.models.map((m, i) => (
                          <tr
                            key={i}
                            className={
                              bestAccuracyModelName === m.model_name ? 'compare-best-row' : ''
                            }
                          >
                            <td>
                              <strong>{m.model_name}</strong>
                              {bestAccuracyModelName === m.model_name && (
                                <span className="compare-best-pill">Highest Conf</span>
                              )}
                            </td>
                            <td>{m.format}</td>
                            <td>{m.architecture || 'Detector'}</td>
                            <td>{m.load_time_ms} ms</td>
                            <td>{m.avg_inference_ms} ms/img</td>
                            <td>{m.total_detections}</td>
                            <td className="text-green">
                              <strong>{(m.avg_confidence * 100).toFixed(1)}%</strong>
                            </td>
                            <td>{(m.max_confidence * 100).toFixed(1)}%</td>
                            <td>{m.detected_classes.join(', ') || 'None'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </TableViewWrapper>
                </div>

                {/* IMAGE SWITCHER */}
                {compareResult.images.length > 1 && (
                  <div className="compare-image-strip">
                    {compareResult.images.map((img, idx) => (
                      <button
                        key={idx}
                        type="button"
                        className={`compare-img-chip ${idx === compareImageIdx ? 'active' : ''}`}
                        onClick={() => setCompareImageIdx(idx)}
                      >
                        <img src={img.image_base64} alt={img.filename} />
                        <span>{img.filename}</span>
                      </button>
                    ))}
                  </div>
                )}

                {/* SIDE-BY-SIDE ANNOTATED VISUAL COMPARISON */}
                {activeCompareImage && (
                  <div className="compare-grid">
                    {activeCompareImage.results_by_model.map((res, mIdx) => (
                      <div key={mIdx} className="compare-card">
                        <div className="compare-card-header">
                          <div>
                            <strong>{res.model_name}</strong>
                            <span>
                              {res.detection_count} detection(s) ·{' '}
                              {(res.avg_confidence * 100).toFixed(1)}% avg conf · {res.inference_ms} ms
                            </span>
                          </div>
                          {bestAccuracyModelName === res.model_name && (
                            <span className="compare-best-pill">Top</span>
                          )}
                        </div>

                        <div className="compare-frame">
                          <img src={activeCompareImage.image_base64} alt={activeCompareImage.filename} />
                          <svg viewBox="0 0 1 1" preserveAspectRatio="none">
                            {res.detections.map((det, dIdx) => {
                              const [xc, yc, w, h] = det.yolo
                              const x = xc - w / 2
                              const y = yc - h / 2
                              return (
                                <g key={dIdx}>
                                  <rect x={x} y={y} width={w} height={h} className="test-bbox" />
                                  <rect
                                    x={x}
                                    y={Math.max(0, y - 0.055)}
                                    width={Math.min(Math.max(w, 0.2), 0.4)}
                                    height={0.048}
                                    className="test-bbox-tag"
                                  />
                                  <text
                                    x={x + 0.008}
                                    y={Math.max(0, y - 0.055) + 0.034}
                                    className="test-bbox-text"
                                    fontSize="0.032"
                                  >
                                    {det.class_name} · {(det.confidence * 100).toFixed(0)}%
                                  </text>
                                </g>
                              )
                            })}
                          </svg>
                        </div>

                        <div className="compare-det-pills">
                          {res.detections.length > 0 ? (
                            res.detections.map((d, dIdx) => (
                              <span key={dIdx} className="compare-det-pill">
                                {d.class_name}: {(d.confidence * 100).toFixed(1)}%
                              </span>
                            ))
                          ) : (
                            <span className="studio-muted-text">No detections</span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="test-empty-state">
                <GitCompare size={48} className="test-empty-icon" />
                <h3>Side-by-Side Model Comparison</h3>
                <p>
                  Add 2 or more <strong>.pt, .onnx, .pth, or .safetensors</strong> models on the left,
                  upload your test images, and compare detections across architectures side-by-side.
                </p>
              </div>
            )}
          </main>
        </div>
      )}
    </div>
  )
}
