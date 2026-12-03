import { useState, useRef, type ChangeEvent } from 'react'
import {
  AlertTriangle,
  ArrowLeft,
  Cpu,
  Download,
  FileArchive,
  FolderUp,
  Image as ImageIcon,
  Loader2,
  Sliders,
  Sparkles,
  UploadCloud,
} from 'lucide-react'
import { formatApiErrorMessage } from '../../utils/apiError'
import './ModelTestingPage.css'
import { API_BASE } from '../../config/api'

interface DetectionItem {
  class_id: number
  class_name: string
  confidence: number
  box: [number, number, number, number] // [x1, y1, x2, y2]
  yolo: [number, number, number, number] // [xc, yc, w, h]
}

interface ImageResult {
  filename: string
  width: number
  height: number
  detections: DetectionItem[]
  yolo_txt: string
  image_base64: string
}

interface ModelTestResponse {
  success: boolean
  total_images: number
  total_detections: number
  avg_confidence: number
  model_name: string
  model_classes: string[]
  plate_classes?: string[]
  warning?: string | null
  results: ImageResult[]
}

interface ModelTestingPageProps {
  onBack: () => void
}

export default function ModelTestingPage({ onBack }: ModelTestingPageProps) {
  // Model state
  const [modelFile, setModelFile] = useState<File | null>(null)
  const [useSystemModel, setUseSystemModel] = useState(true)

  // Input files state
  const [uploadType, setUploadType] = useState<'files' | 'zip' | 'folder'>('files')
  const [selectedFiles, setSelectedFiles] = useState<File[]>([])
  const [confidence, setConfidence] = useState<number>(0.25)

  // Execution state
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [response, setResponse] = useState<ModelTestResponse | null>(null)
  const [activeIndex, setActiveIndex] = useState<number>(0)

  // Export dropdown
  const [exportOpen, setExportOpen] = useState(false)
  const [exporting, setExporting] = useState(false)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const folderInputRef = useRef<HTMLInputElement>(null)
  const zipInputRef = useRef<HTMLInputElement>(null)
  const modelInputRef = useRef<HTMLInputElement>(null)

  // Handle Model Upload
  const handleModelChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0]
      if (!file.name.endsWith('.pt')) {
        setError('Please select a valid PyTorch model weights file (.pt).')
        return
      }
      setModelFile(file)
      setUseSystemModel(false)
      setError(null)
    }
  }

  // Handle Image/Zip/Folder Selection
  const handleFilesChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const fileList = Array.from(e.target.files)
      setSelectedFiles(fileList)
      setError(null)
    }
  }

  // Run Model Inference
  const handleRunInference = async () => {
    if (selectedFiles.length === 0) {
      setError('Please select at least one image or a ZIP archive.')
      return
    }

    setLoading(true)
    setError(null)

    const formData = new FormData()

    if (!useSystemModel && modelFile) {
      formData.append('model_file', modelFile, modelFile.name)
    }

    formData.append('confidence', String(confidence))

    selectedFiles.forEach(file => {
      formData.append('files', file, file.name)
    })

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

  // Handle Download / Export
  const handleExport = async (format: 'labels_only' | 'images_labels') => {
    if (!response || !response.results.length) return

    setExporting(true)
    setExportOpen(false)

    try {
      const res = await fetch(`${API_BASE}/api/model-test/export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          format,
          results: response.results,
        }),
      })

      if (!res.ok) {
        throw new Error('Export failed on the server.')
      }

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

  const activeResult: ImageResult | undefined = response?.results[activeIndex]

  return (
    <div className="test-page-container">
      {/* TOP NAVIGATION BAR */}
      <header className="test-header">
        <div className="test-header-left">
          <button type="button" className="test-back-btn" onClick={onBack}>
            <ArrowLeft size={16} />
            <span>Home</span>
          </button>
          <div className="test-title-wrap">
            <div className="test-badge-w">W</div>
            <div>
              <h2>Model Testing Studio</h2>
              <span>Raw Model Check & Number Plate Verification</span>
            </div>
          </div>
        </div>

        {/* CORNER DOWNLOAD BUTTON WITH USER PREFERENCE */}
        <div className="test-header-right">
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
                  <span>YOLO format coordinates for all detected plates</span>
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
        </div>
      </header>

      {/* MAIN WORKSPACE */}
      <div className="test-workspace">
        {/* LEFT CONTROL PANEL */}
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
                checked={!useSystemModel}
                onChange={() => {
                  setUseSystemModel(false)
                  modelInputRef.current?.click()
                }}
              />
              <div>
                <strong>Custom Model (.pt)</strong>
                <span>{modelFile ? modelFile.name : 'Click to select custom weights'}</span>
              </div>
            </label>

            <input
              ref={modelInputRef}
              type="file"
              accept=".pt"
              style={{ display: 'none' }}
              onChange={handleModelChange}
            />
          </div>

          <div className="test-section-title">
            <UploadCloud size={16} />
            <b>2. Input Images</b>
          </div>

          {/* UPLOAD TYPE SELECTOR */}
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

          {/* DROPZONE */}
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

            {/* Hidden Inputs */}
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

          {/* CONFIDENCE SLIDER */}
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

          {/* RUN INFERENCE BUTTON */}
          <button
            type="button"
            className="test-run-btn"
            disabled={loading || selectedFiles.length === 0}
            onClick={handleRunInference}
          >
            {loading ? (
              <>
                <Loader2 size={16} className="test-spin" />
                <span>Scanning for Plates...</span>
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

        {/* RIGHT RESULTS WORKSPACE */}
        <main className="test-main">
          {/* METRICS BAR */}
          <div className="test-metrics-bar">
            <div className="test-metric">
              <b>{response ? response.total_images : 0}</b>
              <span>Images Tested</span>
            </div>
            <div className="test-metric">
              <b className="text-green">{response ? response.total_detections : 0}</b>
              <span>Plates Detected</span>
            </div>
            <div className="test-metric">
              <b>{response ? `${(response.avg_confidence * 100).toFixed(1)}%` : '0%'}</b>
              <span>Avg Confidence</span>
            </div>
            <div className="test-metric">
              <b className="text-blue">{response?.model_name || (useSystemModel ? 'System best.pt' : 'Custom .pt')}</b>
              <span>Active Model</span>
            </div>
            <div className="test-metric">
              {response?.plate_classes && response.plate_classes.length > 0 ? (
                <span className="test-target-pill">
                  Target: {response.plate_classes.join(', ')}
                </span>
              ) : (
                <span className={`test-target-pill ${response && !response.plate_classes?.length ? 'warning' : ''}`}>
                  Scope: plate / licence-plate only
                </span>
              )}
              <span>Scope Filter</span>
            </div>
          </div>

          {/* WARNING BANNER IF MODEL HAS NO PLATE CLASSES */}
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
              {/* CANVAS / PREVIEW */}
              <div className="test-preview-box">
                {activeResult && (
                  <div className="test-image-frame">
                    <img src={activeResult.image_base64} alt={activeResult.filename} />

                    {/* SVG Bounding Boxes Overlay */}
                    <svg viewBox="0 0 1 1" preserveAspectRatio="none">
                      {activeResult.detections.map((det, idx) => {
                        const [xc, yc, w, h] = det.yolo
                        const x = xc - w / 2
                        const y = yc - h / 2

                        return (
                          <g key={idx}>
                            <rect
                              x={x}
                              y={y}
                              width={w}
                              height={h}
                              className="test-bbox"
                            />
                            {/* Class label badge */}
                            <rect
                              x={x}
                              y={Math.max(0, y - 0.045)}
                              width={Math.min(w, 0.24)}
                              height={0.04}
                              className="test-bbox-tag"
                            />
                            <text
                              x={x + 0.008}
                              y={Math.max(0, y - 0.045) + 0.028}
                              className="test-bbox-text"
                              fontSize="0.028"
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

              {/* SIDE DETAILS: YOLO LABEL + DETECTIONS */}
              <div className="test-details-pane">
                <div className="test-details-header">
                  <b>{activeResult?.filename}</b>
                  <span>
                    {activeResult?.width} × {activeResult?.height} px ·{' '}
                    {activeResult?.detections.length} plate(s)
                  </span>
                </div>

                <div className="test-pane-section">
                  <div className="test-subheading">YOLO Label Output</div>
                  <pre className="test-yolo-txt">
                    {activeResult?.yolo_txt || 'No plate detected in this image.'}
                  </pre>
                  <small className="test-hint">Format: &lt;class_id&gt; &lt;x_center&gt; &lt;y_center&gt; &lt;width&gt; &lt;height&gt;</small>
                </div>

                <div className="test-pane-section">
                  <div className="test-subheading">Plates Detected</div>
                  <div className="test-det-list">
                    {activeResult?.detections.map((det, idx) => (
                      <div key={idx} className="test-det-card">
                        <span className="test-det-idx">{idx + 1}</span>
                        <div>
                          <strong>{det.class_name}</strong>
                          <small>Confidence: {(det.confidence * 100).toFixed(1)}%</small>
                        </div>
                        <span className="test-det-coords">
                          [{det.box.join(', ')}]
                        </span>
                      </div>
                    ))}
                    {activeResult?.detections.length === 0 && (
                      <p className="test-no-det">
                        No number plate or licence-plate detected above {Math.round(confidence * 100)}% threshold.
                      </p>
                    )}
                  </div>
                </div>

                {/* THUMBNAIL STRIP */}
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
              <h3>Ready for Plate Verification</h3>
              <p>
                Select your images, ZIP archive, or image folder on the left, set your
                confidence threshold, and click <strong>Run Detection</strong>. Only number
                plates or licence plates will be identified.
              </p>
            </div>
          )}
        </main>
      </div>
    </div>
  )
}
