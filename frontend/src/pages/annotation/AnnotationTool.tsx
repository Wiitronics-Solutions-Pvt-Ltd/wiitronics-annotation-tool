import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import '../../styles/AnnotationTool.css'
import { formatApiErrorMessage, handleApiResponse } from '../../utils/apiError'
import { API_BASE as API } from '../../config/api'

const createAnnotationId = (): string => {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `ann-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}

type Status = 'annotated' | 'unannotated'
type Tool = 'select' | 'rectangle' | 'polygon' | 'freehand'
type Point = { x: number; y: number }

interface ImageItem {
  annotation_image_id: number
  drive_file_id: string
  filename: string
  status: Status
  annotation_count: number
  saved_annotations?: number
  url?: string
}

interface AnnotationClass {
  class_id: number
  class_name: string
  class_index: number
}

interface UploadedModelClass {
  class_index: number
  class_name: string
}

interface UploadedCustomModel {
  model_id: string
  filename: string
  classes: UploadedModelClass[]
}

interface Annotation {
  annotation_id?: number
  id?: string
  class_id: number
  shape_type: Tool
  coordinates: Point[]
  source?: 'ai' | 'manual'
  confidence?: number
}

interface Workspace {
  project_id: number
  project_name: string
  images: ImageItem[]
  classes: AnnotationClass[]
  total_images: number
  counts: { annotated: number; unannotated: number }
  started_at: string | null
}

interface Props {
  projectId: number
  projectName?: string
  theme: 'light' | 'dark'
  onBack?: () => void
  readOnly?: boolean
  adminUserId?: number
  projectSource?: 'personal' | 'admin_assigned'
  isAdmin?: boolean
}

const headers = { 'Content-Type': 'application/json' }

interface AnnotationBounds {
  x1: number
  y1: number
  x2: number
  y2: number
}

// Return the axis-aligned bounds for rectangle, polygon, or freehand annotations.
const getAnnotationBounds = (
  annotation: Annotation,
): AnnotationBounds | null => {
  const points = annotation.coordinates
  if (!points || points.length < 2) return null

  const xs = points.map(point => point.x)
  const ys = points.map(point => point.y)

  return {
    x1: Math.min(...xs),
    y1: Math.min(...ys),
    x2: Math.max(...xs),
    y2: Math.max(...ys),
  }
}

const calculateBoxOverlap = (
  first: AnnotationBounds,
  second: AnnotationBounds,
): { iou: number; smallerBoxCoverage: number } => {
  const intersectionWidth = Math.max(
    0,
    Math.min(first.x2, second.x2) - Math.max(first.x1, second.x1),
  )
  const intersectionHeight = Math.max(
    0,
    Math.min(first.y2, second.y2) - Math.max(first.y1, second.y1),
  )
  const intersection = intersectionWidth * intersectionHeight

  const firstArea = Math.max(0, first.x2 - first.x1) * Math.max(0, first.y2 - first.y1)
  const secondArea = Math.max(0, second.x2 - second.x1) * Math.max(0, second.y2 - second.y1)
  const union = firstArea + secondArea - intersection
  const smallerArea = Math.min(firstArea, secondArea)

  return {
    iou: union > 0 ? intersection / union : 0,
    smallerBoxCoverage: smallerArea > 0 ? intersection / smallerArea : 0,
  }
}

const isDuplicateAnnotation = (
  prediction: Annotation,
  existing: Annotation,
): boolean => {
  if (prediction.class_id !== existing.class_id) return false

  const predictionBounds = getAnnotationBounds(prediction)
  const existingBounds = getAnnotationBounds(existing)
  if (!predictionBounds || !existingBounds) return false

  const overlap = calculateBoxOverlap(predictionBounds, existingBounds)
  return overlap.iou >= 0.50 || overlap.smallerBoxCoverage >= 0.85
}

export default function AnnotationTool({
  projectId,
  projectName,
  theme,
  onBack,
  readOnly = false,
  adminUserId,
  projectSource = 'personal',
  isAdmin = false,
}: Props) {
  const [workspace, setWorkspace] = useState<Workspace | null>(null)
  const [images, setImages] = useState<ImageItem[]>([])
  const [classes, setClasses] = useState<AnnotationClass[]>([])
  const [annotations, setAnnotations] = useState<Annotation[]>([])
  const [activeIndex, setActiveIndex] = useState(0)
  const [activeClass, setActiveClass] = useState(0)
  const [tool, setTool] = useState<Tool>('rectangle')
  const [zoom, setZoom] = useState(1)
  const [draft, setDraft] = useState<Point[]>([])
  const [selected, setSelected] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [adminEditMode, setAdminEditMode] = useState(false)
  const [message, setMessage] = useState('Loading annotation workspace...')
  const [history, setHistory] = useState<Annotation[][]>([])
  const [future, setFuture] = useState<Annotation[][]>([])
  const [imageUrls, setImageUrls] = useState<Record<string, string>>({})
  const [naturalSizes, setNaturalSizes] = useState<
    Record<string, { w: number; h: number }>
  >({})
  const [canvasBounds, setCanvasBounds] = useState({
    width: 0,
    height: 0,
  })

  const [exportOpen, setExportOpen] = useState(false)
  const [exportFormat, setExportFormat] = useState<
    'labels_only' | 'images_labels'
  >('images_labels')

  const [trainPercent, setTrainPercent] = useState(80)
  const [valPercent, setValPercent] = useState(20)
  const [testPercent, setTestPercent] = useState(0)

  const [exportBusy, setExportBusy] = useState(false)
  const [dirty, setDirty] = useState(false)

  const [autoSaveEnabled, setAutoSaveEnabled] = useState<boolean>(() => {
    return (
      localStorage.getItem(`wiitronics-autosave-${projectId}`) !== 'false'
    )
  })
  const [aiEnabled, setAiEnabled] = useState(false)
  const [aiLoading, setAiLoading] = useState(false)
  const [customModel, setCustomModel] = useState<UploadedCustomModel | null>(null)
  const [modelClassMapping, setModelClassMapping] = useState<Record<number, number | null>>({})
  const [modelUploading, setModelUploading] = useState(false)
  const [movingFinal, setMovingFinal] = useState(false)
  const [annotationsLoadedFor, setAnnotationsLoadedFor] = useState<string | null>(null)

  const aiRequestRef = useRef<AbortController | null>(null)
  const aiRunKeyRef = useRef<string | null>(null)
  const modelInputRef = useRef<HTMLInputElement | null>(null)
  const customModelRef = useRef<UploadedCustomModel | null>(null)
  customModelRef.current = customModel
  const modelClassMappingRef = useRef<Record<number, number | null>>(modelClassMapping)
  modelClassMappingRef.current = modelClassMapping
  const annotationsRef = useRef<Annotation[]>(annotations)
  annotationsRef.current = annotations
  const dirtyImageIdRef = useRef<string | null>(null)
  const annotationLoadRequestRef = useRef(0)
  const canvasAreaRef = useRef<HTMLDivElement>(null)
  const svgRef = useRef<SVGSVGElement>(null)
  const pointerStart = useRef<Point | null>(null)

  const dragStart = useRef<{
    point: Point
    annotation: Annotation
  } | null>(null)

  const isAdminReviewMode = readOnly && typeof adminUserId === 'number'
  const isReviewOrAdmin = isAdminReviewMode || Boolean(isAdmin)
  const canEdit = !readOnly || (isAdminReviewMode && adminEditMode)

  const activeImage = images[activeIndex]
  const activeImageIdRef = useRef<string | null>(null)
  activeImageIdRef.current = activeImage?.drive_file_id ?? null

  const activeUrl = activeImage
    ? imageUrls[activeImage.drive_file_id]
    : undefined

  const activeSize = activeImage
    ? naturalSizes[activeImage.drive_file_id]
    : undefined

  // Persist Auto Save preference separately for each project.
  useEffect(() => {
    if (!canEdit || isAdminReviewMode) return
    localStorage.setItem(
      `wiitronics-autosave-${projectId}`,
      String(autoSaveEnabled),
    )
  }, [autoSaveEnabled, projectId, canEdit, isAdminReviewMode])

  // Measure canvas inner dimensions accurately.
  useEffect(() => {
    const element = canvasAreaRef.current
    if (!element) return

    const measure = () => {
      const w = element.clientWidth
      const h = element.clientHeight
      if (w > 0 && h > 0) {
        setCanvasBounds({
          width: w,
          height: h,
        })
      }
    }

    measure()

    const observer = new ResizeObserver(entries => {
      for (const entry of entries) {
        const cr = entry.contentRect
        if (cr.width > 0 && cr.height > 0) {
          setCanvasBounds({
            width: Math.round(cr.width),
            height: Math.round(cr.height),
          })
        }
      }
    })

    observer.observe(element)
    window.addEventListener('resize', measure)

    return () => {
      observer.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [])

  // 48px padding (24px each side) ensures the image has clean breathing room and never touches the edges.
  const padding = 48
  const availableWidth = Math.max(10, canvasBounds.width - padding)
  const availableHeight = Math.max(10, canvasBounds.height - padding)

  // Calculate the scale needed to fit the complete image inside the canvas.
  const fitScale =
    activeSize && activeSize.w > 0 && activeSize.h > 0 && availableWidth > 0 && availableHeight > 0
      ? Math.min(
          availableWidth / activeSize.w,
          availableHeight / activeSize.h,
        )
      : 0

  const canvasWidth = activeSize && fitScale > 0
    ? Math.max(1, Math.round(activeSize.w * fitScale))
    : 0

  const canvasHeight = activeSize && fitScale > 0
    ? Math.max(1, Math.round(activeSize.h * fitScale))
    : 0

  // An image is annotated exactly when it has at least one annotation.
  const counts = useMemo(
    () => ({
      annotated: images.filter(i => i.annotation_count > 0).length,
      unannotated: images.filter(i => i.annotation_count === 0).length,
    }),
    [images],
  )

  // Show only the selected object's YOLO label when selected.
  const visibleAnnotations =
    selected === null
      ? annotations
      : annotations.filter((_, index) => index === selected)

  const effectiveStatus: Status =
    annotations.length > 0 ? 'annotated' : 'unannotated'

  const request = async (
    url: string,
    options: RequestInit = {},
  ) => {
    const response = await fetch(`${API}${url}`, {
      ...options,
      credentials: 'include',
    })

    const data = await response.json().catch(() => ({}))

    if (!response.ok) {
      throw new Error(data.detail || 'Request failed')
    }

    return data
  }

  const runAIDetection = async (
    imageUrl: string,
    image: ImageItem,
  ) => {
    if (!canEdit || !imageUrl || !image) return

    // Cancel any previous image's detection request.
    aiRequestRef.current?.abort()

    const controller = new AbortController()
    aiRequestRef.current = controller

    setAiLoading(true)
    setMessage('AI is detecting number plates...')

    try {
      const imageResponse = await fetch(imageUrl, {
        signal: controller.signal,
      })

      if (!imageResponse.ok) {
        throw new Error('Could not read image')
      }

      const blob = await imageResponse.blob()
      const formData = new FormData()

      formData.append('file', blob, image.filename)

      const activeModel = customModelRef.current
      const detectUrl = activeModel
        ? `${API}/annotations/${projectId}/ai-detect?model_id=${encodeURIComponent(activeModel.model_id)}`
        : `${API}/annotations/${projectId}/ai-detect`

      const response = await fetch(
        detectUrl,
        {
          method: 'POST',
          credentials: 'include',
          body: formData,
          signal: controller.signal,
        },
      )

      const data = await response.json().catch(() => ({}))

      if (!response.ok) {
        throw new Error(data.detail || 'AI detection failed')
      }

      // Ignore results if the user switched images or disabled AI.
      if (
        controller.signal.aborted ||
        activeImageIdRef.current !== image.drive_file_id
      ) {
        return
      }

      if (!Array.isArray(data.detections)) {
        throw new Error('AI response does not contain a detections array')
      }

      const predictions: Annotation[] = data.detections
        .map((detection: any): Annotation | null => {
          if (
            typeof detection.x1 !== 'number' ||
            typeof detection.y1 !== 'number' ||
            typeof detection.x2 !== 'number' ||
            typeof detection.y2 !== 'number'
          ) {
            return null
          }

          const rawClassName = String(detection.class_name ?? '').trim()
          const detectedClassName = rawClassName
            .toLowerCase()
            .replace(/[^a-z0-9]/g, '')

          let targetClassId: number | null = null

          if (activeModel) {
            const matchedModelClass = activeModel.classes.find(
              item =>
                item.class_index === Number(detection.class_index) ||
                (detectedClassName &&
                  item.class_name.trim().toLowerCase().replace(/[^a-z0-9]/g, '') ===
                    detectedClassName),
            )
            const modelClassIndex = matchedModelClass
              ? matchedModelClass.class_index
              : Number.isFinite(Number(detection.class_index))
                ? Number(detection.class_index)
                : null

            if (modelClassIndex !== null) {
              const mappedId = modelClassMappingRef.current[modelClassIndex]
              if (
                mappedId !== null &&
                mappedId !== undefined &&
                classes.some(c => c.class_id === mappedId)
              ) {
                targetClassId = mappedId
              }
            }
          } else {
            const isPlateClass = [
              'plate',
              'licenseplate',
              'licenceplate',
              'numberplate',
              'vehicleplate',
            ].includes(detectedClassName)

            const matchedProjectClass =
              classes.length === 1 && isPlateClass
                ? classes[0]
                : classes.find(
                    item =>
                      item.class_name.trim().toLowerCase().replace(/[^a-z0-9]/g, '') ===
                      detectedClassName,
                  )

            targetClassId = matchedProjectClass
              ? matchedProjectClass.class_id
              : null
          }

          if (targetClassId === null) {
            return null
          }

          const x1 = Math.max(0, Math.min(1, detection.x1))
          const y1 = Math.max(0, Math.min(1, detection.y1))
          const x2 = Math.max(0, Math.min(1, detection.x2))
          const y2 = Math.max(0, Math.min(1, detection.y2))

          if (x2 <= x1 || y2 <= y1) {
            return null
          }

          return {
            id: createAnnotationId(),
            class_id: targetClassId,
            shape_type: 'rectangle',
            coordinates: [
              { x: x1, y: y1 },
              { x: x2, y: y2 },
            ],
            source: 'ai',
            confidence:
              typeof detection.confidence === 'number'
                ? detection.confidence
                : 0,
          }
        })
        .filter(
          (item: Annotation | null): item is Annotation =>
            item !== null,
        )

      if (!predictions.length) {
        setMessage(
          data.detections.length
            ? 'AI returned detections, but none could be mapped to a project class.'
            : activeModel
              ? `No objects detected using ${activeModel.filename}. You can annotate manually.`
              : 'No number plates detected. You can annotate this image manually.',
        )
        return
      }

      const currentAnnotations = annotationsRef.current
      const newPredictions: Annotation[] = []

      for (const prediction of predictions) {
        const duplicateExists = [
          ...currentAnnotations,
          ...newPredictions,
        ].some(existing => isDuplicateAnnotation(prediction, existing))

        if (duplicateExists) {
          continue
        }

        newPredictions.push(prediction)
      }

      if (newPredictions.length === 0) {
        setMessage(
          predictions.length > 0
            ? 'All detected plates are already annotated. No duplicate annotations were added.'
            : 'No new number plates detected.',
        )
        return
      }

      const updatedAnnotations = [
        ...currentAnnotations,
        ...newPredictions,
      ]

      setHistory(old => [...old, currentAnnotations])
      setFuture([])
      annotationsRef.current = updatedAnnotations
      setAnnotations(updatedAnnotations)
      dirtyImageIdRef.current = image.drive_file_id
      setDirty(true)
      setSelected(null)
      setImages(old =>
        old.map(item =>
          item.drive_file_id === image.drive_file_id
            ? {
                ...item,
                status: updatedAnnotations.length > 0 ? 'annotated' : 'unannotated',
                annotation_count: updatedAnnotations.length,
              }
            : item,
        ),
      )

      setMessage(
        activeModel
          ? `Added ${newPredictions.length} detection(s) with ${activeModel.filename}. ${predictions.length - newPredictions.length} duplicate(s) skipped.`
          : `Added ${newPredictions.length} new plate(s). ${predictions.length - newPredictions.length} duplicate(s) skipped.`,
      )
    } catch (error) {
      if (
        error instanceof DOMException &&
        error.name === 'AbortError'
      ) {
        return
      }

      aiRunKeyRef.current = null

      setMessage(
        error instanceof Error
          ? error.message
          : 'AI detection failed',
      )
    } finally {
      if (aiRequestRef.current === controller) {
        aiRequestRef.current = null
        setAiLoading(false)
      }
    }
  }

  const handleCustomModelUpload = async (
    event: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file || !canEdit) return

    const lowerName = file.name.toLowerCase()
    if (!lowerName.endsWith('.pt') && !lowerName.endsWith('.onnx')) {
      setMessage('Unsupported model format. Please upload a .pt or .onnx file.')
      return
    }

    setModelUploading(true)
    setMessage(`Uploading ${file.name} and reading model classes...`)

    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch(
        `${API}/annotations/${projectId}/custom-model`,
        {
          method: 'POST',
          credentials: 'include',
          body: formData,
        },
      )

      const data = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(data.detail || 'Could not load uploaded model')
      }

      const previousModel = customModelRef.current
      if (previousModel && previousModel.model_id !== data.model_id) {
        void fetch(
          `${API}/annotations/${projectId}/custom-model/${encodeURIComponent(previousModel.model_id)}`,
          { method: 'DELETE', credentials: 'include' },
        ).catch(() => {})
      }

      const uploaded: UploadedCustomModel = {
        model_id: String(data.model_id),
        filename: String(data.filename || file.name),
        classes: Array.isArray(data.classes) ? data.classes : [],
      }

      const initialMapping: Record<number, number | null> = {}
      const usedProjectIds = new Set<number>()
      const normalizeStem = (value: string) => {
        const cleaned = value.trim().toLowerCase().replace(/[^a-z0-9]/g, '')
        return cleaned.length > 3 && cleaned.endsWith('s')
          ? cleaned.slice(0, -1)
          : cleaned
      }

      for (const modelCls of uploaded.classes) {
        const rawNorm = modelCls.class_name.trim().toLowerCase().replace(/[^a-z0-9]/g, '')
        const stem = normalizeStem(modelCls.class_name)

        let matched = classes.find(
          proj =>
            !usedProjectIds.has(proj.class_id) &&
            proj.class_name.trim().toLowerCase().replace(/[^a-z0-9]/g, '') === rawNorm,
        )
        if (!matched && stem) {
          matched = classes.find(
            proj =>
              !usedProjectIds.has(proj.class_id) &&
              normalizeStem(proj.class_name) === stem,
          )
        }

        if (matched) {
          initialMapping[modelCls.class_index] = matched.class_id
          usedProjectIds.add(matched.class_id)
        } else {
          initialMapping[modelCls.class_index] = null
        }
      }

      setCustomModel(uploaded)
      setModelClassMapping(initialMapping)
      aiRunKeyRef.current = null
      const mappedCount = Object.values(initialMapping).filter(v => v !== null).length
      setMessage(
        `Loaded "${uploaded.filename}" (${uploaded.classes.length} model classes, ${mappedCount} mapped to project classes). Map classes below before running AI Assist.`,
      )
    } catch (error) {
      setMessage(
        formatApiErrorMessage(error, 'Could not upload custom model'),
      )
    } finally {
      setModelUploading(false)
    }
  }

  const handleDeleteCustomModel = async () => {
    const current = customModelRef.current
    if (!current) return

    if (aiRequestRef.current) {
      aiRequestRef.current.abort()
      aiRequestRef.current = null
      setAiLoading(false)
    }

    setAiEnabled(false)
    setCustomModel(null)
    setModelClassMapping({})
    aiRunKeyRef.current = null

    const currentAnnotations = annotationsRef.current
    const remaining = currentAnnotations.filter(a => a.source !== 'ai')
    if (remaining.length !== currentAnnotations.length) {
      setHistory(old => [...old, currentAnnotations])
      setFuture([])
      annotationsRef.current = remaining
      setAnnotations(remaining)
      setSelected(null)
      if (activeImage) {
        dirtyImageIdRef.current = activeImage.drive_file_id
        setDirty(true)
        setImages(old =>
          old.map(item =>
            item.drive_file_id === activeImage.drive_file_id
              ? {
                  ...item,
                  status: remaining.length > 0 ? 'annotated' : 'unannotated',
                  annotation_count: remaining.length,
                }
              : item,
          ),
        )
      }
    }

    if (!classes.some(c => c.class_id === activeClass)) {
      setActiveClass(classes[0]?.class_id ?? 0)
    }

    setMessage('Uploaded model and its predictions removed.')

    try {
      await fetch(
        `${API}/annotations/${projectId}/custom-model/${encodeURIComponent(current.model_id)}`,
        {
          method: 'DELETE',
          credentials: 'include',
        },
      )
    } catch {
      // Best-effort cleanup on server
    }
  }

  useEffect(() => {
    return () => {
      const current = customModelRef.current
      if (current) {
        void fetch(
          `${API}/annotations/${projectId}/custom-model/${encodeURIComponent(current.model_id)}`,
          {
            method: 'DELETE',
            credentials: 'include',
            keepalive: true,
          },
        ).catch(() => {})
      }
    }
  }, [projectId])

  const toggleAI = (enabled: boolean) => {
    if (!canEdit) return
    setAiEnabled(enabled)

    if (!enabled) {
      aiRequestRef.current?.abort()
      aiRequestRef.current = null
      aiRunKeyRef.current = null
      setAiLoading(false)
      setMessage('AI disabled. Manual annotation enabled.')
      return
    }

    if (!activeImage) {
      setMessage('Select an image first.')
    } else if (customModelRef.current) {
      setMessage(`AI enabled. Running detection with ${customModelRef.current.filename}...`)
    } else {
      setMessage('AI enabled. Preparing number-plate detection...')
    }
  }

  const modelMappingSignature = useMemo(() => {
    if (!customModel) return 'default'
    return customModel.classes
      .map(c => `${c.class_index}:${modelClassMapping[c.class_index] ?? 'none'}`)
      .join(',')
  }, [customModel, modelClassMapping])

  useEffect(() => {
    if (
      !canEdit ||
      !aiEnabled ||
      !activeImage ||
      !activeUrl ||
      !classes.length ||
      annotationsLoadedFor !== activeImage.drive_file_id
    ) {
      return
    }

    if (customModel) {
      const hasAnyMapped = Object.values(modelClassMapping).some(v => v !== null && v !== undefined)
      if (!hasAnyMapped) {
        setMessage('All model classes are set to None. Map at least one model class to a project class.')
        return
      }
    }

    const key = `${activeImage.drive_file_id}::${customModel?.model_id ?? 'default'}::${modelMappingSignature}`

    if (aiRunKeyRef.current === key) return

    aiRunKeyRef.current = key
    void runAIDetection(activeUrl, activeImage)
  }, [
    aiEnabled,
    canEdit,
    activeImage?.drive_file_id,
    activeUrl,
    classes,
    customModel,
    modelClassMapping,
    modelMappingSignature,
    annotationsLoadedFor,
  ])

  // Load annotation workspace.
  const loadWorkspace = useCallback(async (silent = false) => {
    try {
      if (!silent) {
        setMessage('Loading images from Google Drive...')
      }

      if (readOnly && !adminUserId) {
        throw new Error('Admin view is missing the selected user ID.')
      }

      const workspaceEndpoint =
        projectSource === 'admin_assigned'
          ? `/annotations/assigned/${projectId}/workspace`
          : readOnly
            ? `/annotations/admin/users/${adminUserId}/projects/${projectId}/annotation-workspace`
            : `/annotations/${projectId}/workspace`

      const data: Workspace = await request(workspaceEndpoint)

      const normalizedImages: ImageItem[] = data.images.map(image => {
        const annotationCount = Number(
          image.saved_annotations ?? image.annotation_count ?? 0,
        )

        return {
          ...image,
          annotation_count: annotationCount,
          status: annotationCount > 0 ? 'annotated' : 'unannotated',
        }
      })

      setWorkspace(data)
      setImages(normalizedImages)
      setClasses(data.classes)
      setActiveClass(prev =>
        data.classes.some(c => c.class_id === prev)
          ? prev
          : (data.classes[0]?.class_id ?? 0),
      )

      if (!silent) {
        setMessage('Workspace ready')
      }
    } catch (error) {
      if (!silent) {
        setMessage(
          error instanceof Error
            ? error.message
            : 'Could not load workspace',
        )
      }
    }
  }, [projectId, readOnly, adminUserId, projectSource])

  useEffect(() => {
    void loadWorkspace(false)
  }, [loadWorkspace])

  // Auto-refresh project image list & counts silently without interrupting drawing.
  useEffect(() => {
    const refreshIfSafe = () => {
      if (dirty || draft.length > 0 || busy) return
      void loadWorkspace(true)
    }

    const interval = window.setInterval(refreshIfSafe, 12000)
    const onVisibility = () => {
      if (document.visibilityState === 'visible') {
        refreshIfSafe()
      }
    }
    document.addEventListener('visibilitychange', onVisibility)

    return () => {
      window.clearInterval(interval)
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }, [loadWorkspace, dirty, draft.length, busy])

  // Load image previews from Google Drive.
  useEffect(() => {
    let cancelled = false

    const loadImages = async () => {
      for (const image of images) {
        if (imageUrls[image.drive_file_id]) continue

        try {
          const response = await fetch(
            `${API}${
              projectSource === 'admin_assigned'
                ? `/annotations/assigned/${projectId}/images`
                : readOnly
                  ? `/annotations/admin/users/${adminUserId}/projects/${projectId}/images`
                  : `/annotations/${projectId}/images`
            }/${encodeURIComponent(image.drive_file_id)}`,
            { credentials: 'include' },
          )

          if (!response.ok) {
            throw new Error('Image preview failed')
          }

          const blob = await response.blob()
          const url = URL.createObjectURL(blob)

          if (cancelled) {
            URL.revokeObjectURL(url)
            return
          }

          setImageUrls(old => ({
            ...old,
            [image.drive_file_id]: url,
          }))

          const dimensions = await createImageBitmap(blob)

          setNaturalSizes(old => ({
            ...old,
            [image.drive_file_id]: {
              w: dimensions.width,
              h: dimensions.height,
            },
          }))

          dimensions.close()
        } catch (error) {
          console.error(
            'Image loading failed:',
            image.filename,
            error,
          )
        }
      }
    }

    void loadImages()

    return () => {
      cancelled = true
    }
  }, [images, imageUrls, projectId, readOnly, adminUserId, projectSource])

  // Load saved annotations for the selected image.
  const loadAnnotations = useCallback(
    async (image: ImageItem) => {
      const requestId = ++annotationLoadRequestRef.current
      setAnnotationsLoadedFor(null)

      try {
        const annotationsEndpoint =
          projectSource === 'admin_assigned'
            ? `/annotations/assigned/${projectId}/images/${encodeURIComponent(image.drive_file_id)}/annotations`
            : readOnly
              ? `/annotations/admin/users/${adminUserId}/projects/${projectId}/images/${encodeURIComponent(image.drive_file_id)}/annotations?annotation_image_id=${encodeURIComponent(String(image.annotation_image_id))}`
              : `/annotations/${projectId}/images/${encodeURIComponent(image.drive_file_id)}/annotations`

        const data = await request(annotationsEndpoint)

        if (requestId !== annotationLoadRequestRef.current) return
        if (activeImageIdRef.current !== image.drive_file_id) return

        const loaded: Annotation[] = data.annotations.map(
          (a: Annotation) => ({
            ...a,
            id: String(a.annotation_id ?? a.id ?? createAnnotationId()),
          }),
        )

        annotationsRef.current = loaded
        dirtyImageIdRef.current = null
        setAnnotations(loaded)
        setDirty(false)

        const loadedStatus: Status =
          loaded.length > 0 ? 'annotated' : 'unannotated'

        setImages(old =>
          old.map(item =>
            item.drive_file_id === image.drive_file_id
              ? {
                  ...item,
                  status: loadedStatus,
                  annotation_count: loaded.length,
                }
              : item,
          ),
        )
        setSelected(null)
        setDraft([])
        setHistory([])
        setFuture([])
        setAnnotationsLoadedFor(image.drive_file_id)
      } catch (error) {
        if (requestId !== annotationLoadRequestRef.current) return

        setMessage(
          error instanceof Error
            ? error.message
            : 'Could not load annotations',
        )
      }
    },
    [projectId, readOnly, adminUserId, projectSource],
  )

  useEffect(() => {
    if (activeImage) {
      void loadAnnotations(activeImage)
    } else {
      annotationsRef.current = []
      dirtyImageIdRef.current = null
      setAnnotations([])
      setAnnotationsLoadedFor(null)
    }

    return () => {
      annotationLoadRequestRef.current += 1
    }
  }, [activeImage?.drive_file_id, loadAnnotations])

  useEffect(() => {
    return () => {
      Object.values(imageUrls).forEach(URL.revokeObjectURL)
    }
  }, [])

  const record = (next: Annotation[]) => {
    if (!canEdit) return

    setHistory(old => [...old, annotations])
    setFuture([])
    annotationsRef.current = next
    setAnnotations(next)
    dirtyImageIdRef.current = activeImage?.drive_file_id ?? null
    setDirty(true)

    const nextStatus: Status =
      next.length > 0 ? 'annotated' : 'unannotated'

    setImages(old =>
      old.map((image, index) =>
        index === activeIndex
          ? {
              ...image,
              status: nextStatus,
              annotation_count: next.length,
            }
          : image,
      ),
    )

    setSelected(null)
  }

  const undo = () => {
    if (!canEdit || !history.length) return

    const previousAnnotations = history[history.length - 1]
    setFuture(old => [annotations, ...old])
    annotationsRef.current = previousAnnotations
    setAnnotations(previousAnnotations)
    dirtyImageIdRef.current = activeImage?.drive_file_id ?? null
    setDirty(true)
    setHistory(old => old.slice(0, -1))
    setImages(old =>
      old.map((image, index) =>
        index === activeIndex
          ? {
              ...image,
              status: previousAnnotations.length > 0 ? 'annotated' : 'unannotated',
              annotation_count: previousAnnotations.length,
            }
          : image,
      ),
    )
    setSelected(null)
  }

  const redo = () => {
    if (!canEdit || !future.length) return

    const nextAnnotations = future[0]
    setHistory(old => [...old, annotations])
    annotationsRef.current = nextAnnotations
    setAnnotations(nextAnnotations)
    dirtyImageIdRef.current = activeImage?.drive_file_id ?? null
    setDirty(true)
    setFuture(old => old.slice(1))
    setImages(old =>
      old.map((image, index) =>
        index === activeIndex
          ? {
              ...image,
              status: nextAnnotations.length > 0 ? 'annotated' : 'unannotated',
              annotation_count: nextAnnotations.length,
            }
          : image,
      ),
    )
    setSelected(null)
  }

  // Convert pointer coordinates into normalized image coordinates.
  const getPoint = (
    event: React.PointerEvent<SVGSVGElement>,
  ): Point => {
    const rect = event.currentTarget.getBoundingClientRect()

    return {
      x: Math.max(
        0,
        Math.min(1, (event.clientX - rect.left) / rect.width),
      ),
      y: Math.max(
        0,
        Math.min(1, (event.clientY - rect.top) / rect.height),
      ),
    }
  }

  const startDrawing = (
    event: React.PointerEvent<SVGSVGElement>,
  ) => {
    if (!canEdit) return
    if (tool === 'select') {
      setSelected(null)
      return
    }

    if (!activeImage) return

    const point = getPoint(event)

    if (tool === 'polygon') {
      setDraft(old => [...old, point])
      return
    }

    pointerStart.current = point
    setDraft([point])

    event.currentTarget.setPointerCapture(event.pointerId)
  }

  const moveDrawing = (
    event: React.PointerEvent<SVGSVGElement>,
  ) => {
    if (!canEdit) return
    const point = getPoint(event)

    if (tool === 'select' && dragStart.current) {
      const drag = dragStart.current

      const dx = point.x - drag.point.x
      const dy = point.y - drag.point.y

      if (dx === 0 && dy === 0) return

      dirtyImageIdRef.current = activeImage?.drive_file_id ?? null
      setDirty(true)

      const movedAnnotations = annotationsRef.current.map((a, index) =>
        index === selected
          ? {
              ...a,
              coordinates: drag.annotation.coordinates.map(p => ({
                x: Math.max(0, Math.min(1, p.x + dx)),
                y: Math.max(0, Math.min(1, p.y + dy)),
              })),
            }
          : a,
      )
      annotationsRef.current = movedAnnotations
      setAnnotations(movedAnnotations)

      return
    }

    if (tool === 'freehand' && pointerStart.current) {
      setDraft(old => [...old, point])
    } else if (tool === 'rectangle' && pointerStart.current) {
      setDraft([pointerStart.current, point])
    }
  }

  const endDrawing = () => {
    if (!canEdit) return
    if (tool === 'select') {
      dragStart.current = null
      return
    }

    if (tool === 'polygon' || draft.length < 2) return

    let points = draft

    if (tool === 'rectangle') {
      const a = draft[0]
      const b = draft[draft.length - 1]

      points = [
        {
          x: Math.min(a.x, b.x),
          y: Math.min(a.y, b.y),
        },
        {
          x: Math.max(a.x, b.x),
          y: Math.max(a.y, b.y),
        },
      ]

      if (
        points[1].x - points[0].x < 0.002 ||
        points[1].y - points[0].y < 0.002
      ) {
        setDraft([])
        pointerStart.current = null
        return
      }
    } else if (points.length < 3) {
      setDraft([])
      pointerStart.current = null
      return
    }

    record([
      ...annotations,
      {
        id: createAnnotationId(),
        class_id: activeClass,
        shape_type: tool,
        coordinates: points,
      },
    ])

    setDraft([])
    pointerStart.current = null
  }

  const finishPolygon = () => {
    if (!canEdit || draft.length < 3) return

    record([
      ...annotations,
      {
        id: createAnnotationId(),
        class_id: activeClass,
        shape_type: 'polygon',
        coordinates: draft,
      },
    ])

    setDraft([])
  }

  const selectAnnotation = (
    index: number,
    event: React.PointerEvent,
  ) => {
    if (!canEdit) return
    event.stopPropagation()

    setSelected(index)
    setTool('select')

    dragStart.current = {
      point: getPoint(
        event as React.PointerEvent<SVGSVGElement>,
      ),
      annotation: annotations[index],
    }
  }

  const deleteSelected = () => {
    if (!canEdit || selected === null) return

    record(
      annotations.filter((_, index) => index !== selected),
    )
  }

  const save = async (): Promise<boolean> => {
    if (!canEdit || !activeImage) return false

    if (annotationsLoadedFor !== activeImage.drive_file_id) return false
    if (dirty && dirtyImageIdRef.current !== activeImage.drive_file_id) return false

    if (draft.length > 0) {
      setMessage(
        'Finish or cancel the current shape before saving.',
      )
      return false
    }

    setBusy(true)

    try {
      const saveEndpoint =
        projectSource === 'admin_assigned'
          ? `/annotations/assigned/${projectId}/images/${encodeURIComponent(activeImage.drive_file_id)}/annotations`
          : isAdminReviewMode
            ? `/annotations/admin/users/${adminUserId}/projects/${projectId}/images/${encodeURIComponent(activeImage.drive_file_id)}/annotations?annotation_image_id=${encodeURIComponent(String(activeImage.annotation_image_id))}`
            : `/annotations/${projectId}/images/${encodeURIComponent(activeImage.drive_file_id)}/annotations`

      const data = await request(
        saveEndpoint,
        {
          method: 'PUT',
          headers,
          body: JSON.stringify({ annotations }),
        },
      )

      setImages(old =>
        old.map((image, index) =>
          index === activeIndex
            ? {
                ...image,
                status: annotations.length > 0 ? 'annotated' : 'unannotated',
                annotation_count: annotations.length,
              }
            : image,
        ),
      )

      dirtyImageIdRef.current = null
      setDirty(false)

      setMessage(
        `Saved ${annotations.length} annotations. ${
          data.label?.filename || 'Label state updated'
        }.`,
      )

      return true
    } catch (error) {
      setMessage(formatApiErrorMessage(error, 'Save failed'))
      return false
    } finally {
      setBusy(false)
    }
  }

  const handleMoveToFinal = async () => {
    if (busy || movingFinal) return
    setMovingFinal(true)
    setMessage('Moving annotations to final Google Drive destination...')
    try {
      const url = adminUserId
        ? `${API}/admin/projects/${projectId}/move-to-final?user_id=${adminUserId}`
        : `${API}/admin/projects/${projectId}/move-to-final`

      const res = await fetch(url, {
        method: 'POST',
        credentials: 'include',
      })
      const data = await handleApiResponse<{ message: string; folder: string; count: number }>(
        res,
        'Could not move annotations to final folder.'
      )
      setMessage(`✓ ${data.message || 'Annotations moved to final folder!'} (${data.folder || ''})`)
    } catch (err) {
      setMessage(formatApiErrorMessage(err, 'Failed to move to final folder.'))
    } finally {
      setMovingFinal(false)
    }
  }

  const openDownload = async () => {
    if (!canEdit || busy) return

    if (draft.length > 0) {
      setMessage(
        'Finish or cancel the current shape before downloading.',
      )
      return
    }

    if (dirty && autoSaveEnabled) {
      const saved = await save()
      if (!saved) return
    }

    if (dirty && !autoSaveEnabled) {
      setMessage(
        'You have unsaved annotations. Click Save before downloading.',
      )
      return
    }

    setExportOpen(true)
  }

  useEffect(() => {
    if (
      !canEdit ||
      !autoSaveEnabled ||
      !dirty ||
      !activeImage ||
      annotationsLoadedFor !== activeImage.drive_file_id ||
      dirtyImageIdRef.current !== activeImage.drive_file_id ||
      draft.length > 0 ||
      busy
    ) {
      return
    }

    const timer = window.setTimeout(() => {
      void save()
    }, 850)

    return () => window.clearTimeout(timer)
  }, [
    autoSaveEnabled,
    dirty,
    activeImage?.drive_file_id,
    annotationsLoadedFor,
    annotations,
    draft.length,
    busy,
    canEdit,
  ])

  const goTo = async (index: number) => {
    if (
      index < 0 ||
      index >= images.length ||
      index === activeIndex ||
      busy
    ) {
      return
    }

    if (draft.length > 0) {
      setMessage(
        'Finish or cancel the current shape before changing images.',
      )
      return
    }

    if (canEdit && dirty) {
      if (!autoSaveEnabled) {
        setMessage(
          'Unsaved changes. Click Save or press Ctrl+S before changing images.',
        )
        return
      }

      const saved = await save()
      if (!saved) return
    }

    setActiveIndex(index)
    setZoom(1)
    if (canvasAreaRef.current) {
      canvasAreaRef.current.scrollLeft = 0
      canvasAreaRef.current.scrollTop = 0
    }
  }

  const handleBack = async () => {
    if (!onBack) return

    if (canEdit && dirty) {
      if (!autoSaveEnabled) {
        setMessage(
          'Unsaved changes. Click Save or press Ctrl+S before leaving this page.',
        )
        return
      }

      const saved = await save()
      if (!saved) return
    }

    onBack()
  }

  const selectableClasses = classes

  const resolveClassInfo = useCallback(
    (classId: number): AnnotationClass | undefined => {
      return classes.find(c => c.class_id === classId)
    },
    [classes],
  )

  const labelPreview = useMemo(() => {
    if (!activeSize) return ''

    return visibleAnnotations
      .map(annotation => {
        const pts = annotation.coordinates
        const classIdx = resolveClassInfo(annotation.class_id)?.class_index ?? annotation.class_id

        if (annotation.shape_type === 'rectangle') {
          const a = pts[0]
          const b = pts[1]

          return `${classIdx} ${((a.x + b.x) / 2).toFixed(6)} ${(
            (a.y + b.y) / 2
          ).toFixed(6)} ${Math.abs(b.x - a.x).toFixed(
            6,
          )} ${Math.abs(b.y - a.y).toFixed(6)}`
        }

        return `${classIdx} ${pts
          .map(
            p =>
              `${p.x.toFixed(6)} ${p.y.toFixed(6)}`,
          )
          .join(' ')}`
      })
      .join('\n')
  }, [visibleAnnotations, resolveClassInfo, activeSize])

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (!canEdit) return
      const target = event.target as HTMLElement

      if (
        ['INPUT', 'TEXTAREA', 'SELECT'].includes(
          target.tagName,
        )
      ) {
        return
      }

      const key = event.key.toLowerCase()

      if (
        (event.ctrlKey || event.metaKey) &&
        key === 's'
      ) {
        event.preventDefault()

        if (!autoSaveEnabled) {
          void save()
        } else {
          setMessage(
            'Auto Save is enabled. Your annotations are saved automatically.',
          )
        }
      } else if (
        (event.ctrlKey || event.metaKey) &&
        key === 'z'
      ) {
        event.preventDefault()
        undo()
      } else if (
        (event.ctrlKey || event.metaKey) &&
        key === 'y'
      ) {
        event.preventDefault()
        redo()
      } else if (
        key === 'delete' ||
        key === 'backspace'
      ) {
        deleteSelected()
      } else if (key === 'a') {
        void goTo(activeIndex - 1)
      } else if (key === 'd') {
        void goTo(activeIndex + 1)
      } else if (key === 'w') {
        setTool('rectangle')
      } else if (key === 'q') {
        setTool('polygon')
      } else if (key === 'f') {
        setTool('freehand')
      } else if (
        key === 'enter' &&
        tool === 'polygon'
      ) {
        finishPolygon()
      } else if (key === 'escape') {
        setDraft([])
      }
    }

    window.addEventListener('keydown', handler)

    return () => {
      window.removeEventListener('keydown', handler)
    }
  })

  const exportDataset = async () => {
    if (!canEdit || isAdminReviewMode) return
    if (
      trainPercent + valPercent + testPercent !==
      100
    ) {
      setMessage(
        'Train, validation and test percentages must total 100%.',
      )
      return
    }

    setExportBusy(true)

    try {
      const response = await fetch(
        `${API}/annotations/${projectId}/export`,
        {
          method: 'POST',
          credentials: 'include',
          headers,
          body: JSON.stringify({
            format: exportFormat,
            train_percent: trainPercent,
            val_percent: valPercent,
            test_percent: testPercent,
            review_decision: 'keep_for_annotation',
          }),
        },
      )

      if (!response.ok) {
        const data = await response.json().catch(() => ({}))
        throw new Error(
          data.detail || 'Dataset export failed',
        )
      }

      const blob = await response.blob()
      const url = URL.createObjectURL(blob)

      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = `wiitronics_project_${projectId}_dataset.zip`

      document.body.appendChild(anchor)
      anchor.click()
      anchor.remove()

      URL.revokeObjectURL(url)

      setExportOpen(false)

      await loadWorkspace()

      setMessage('Dataset ZIP downloaded successfully.')
    } catch (error) {
      setMessage(
        error instanceof Error
          ? error.message
          : 'Dataset export failed',
      )
    } finally {
      setExportBusy(false)
    }
  }

  const renderShape = (
    annotation: Annotation,
    index: number,
  ) => {
    const points = annotation.coordinates

    const selectedClass =
      selected === index ? 'shape-selected' : ''

    const common = {
      key: annotation.id || index,
      onPointerDown: !canEdit
        ? undefined
        : (event: React.PointerEvent<SVGElement>) =>
            selectAnnotation(index, event),
    }

    if (annotation.shape_type === 'rectangle') {
      const a = points[0]
      const b = points[1]

      const boxX = Math.min(a.x, b.x)
      const boxY = Math.min(a.y, b.y)
      const boxWidth = Math.abs(b.x - a.x)
      const boxHeight = Math.abs(b.y - a.y)
      const isAI = annotation.source === 'ai'

      return (
        <g key={annotation.id || index}>
          <rect
            {...common}
            x={boxX}
            y={boxY}
            width={boxWidth}
            height={boxHeight}
            className={`shape-box ${selectedClass} ${
              isAI ? 'ai-predicted-box' : ''
            }`}
          />
        </g>
      )
    }

    const joined = points
      .map(p => `${p.x},${p.y}`)
      .join(' ')

    return annotation.shape_type === 'polygon' ? (
      <polygon
        {...common}
        points={joined}
        className={`shape-polygon ${selectedClass}`}
      />
    ) : (
      <polyline
        {...common}
        points={joined}
        className={`shape-freehand ${selectedClass}`}
      />
    )
  }

  return (
    <div className={`ann-app ${theme}`}>
      <header className="ann-header">
        <div className="ann-brand">
          <strong>WIITRONICS</strong>
          <span>Annotation Studio</span>
          <small>
            {projectName ||
              workspace?.project_name ||
              `Project ${projectId}`}
          </small>
        </div>

        <div className="ann-header-right">
          <span className="ann-online-dot" />
          Workspace

          {isAdminReviewMode && (
            <button
              type="button"
              className={`ann-admin-mode-toggle ${adminEditMode ? 'editing' : ''}`}
              style={{
                border: '1px solid var(--accent)',
                borderRadius: 8,
                padding: '8px 12px',
                fontWeight: 600,
                color: adminEditMode ? '#ffffff' : 'var(--accent)',
                background: adminEditMode ? 'var(--accent)' : 'var(--accent-soft)',
                cursor: busy ? 'not-allowed' : 'pointer',
              }}
              disabled={busy}
              onClick={async () => {
                if (adminEditMode) {
                  if (dirty) {
                    const saved = await save()
                    if (!saved) return
                  }
                  setAdminEditMode(false)
                  setAiEnabled(false)
                  setDraft([])
                  setSelected(null)
                  setTool('rectangle')
                  setMessage('Admin review is now in view-only mode.')
                } else {
                  setAdminEditMode(true)
                  setMessage("Edit mode enabled. Changes will be saved to the selected user's assigned annotation records.")
                }
              }}
              title="Switch between read-only review and editing the selected user's annotations"
            >
              {adminEditMode ? 'Edit mode · On' : 'View mode · On'}
            </button>
          )}

          {isReviewOrAdmin && (
            <button
              type="button"
              className="ann-move-final-btn"
              style={{
                border: '1px solid #10b981',
                borderRadius: 8,
                padding: '8px 13px',
                fontWeight: 650,
                color: '#fff',
                background: '#059669',
                cursor: busy || movingFinal ? 'not-allowed' : 'pointer',
                fontSize: 12,
              }}
              disabled={busy || movingFinal}
              onClick={() => void handleMoveToFinal()}
              title="Export and store annotations into the final class folder in Google Drive"
            >
              {movingFinal ? 'Moving to final...' : 'Move to final'}
            </button>
          )}

          {canEdit && (
            <>
              <label className="ann-autosave-toggle">
                <span>Auto Save</span>
                <input
                  type="checkbox"
                  checked={autoSaveEnabled}
                  onChange={event =>
                    setAutoSaveEnabled(event.target.checked)
                  }
                  aria-label="Enable automatic saving"
                />
                <span className="ann-toggle-slider" />
                <span className="ann-autosave-state">
                  {autoSaveEnabled ? 'On' : 'Off'}
                </span>
              </label>

              {!isAdminReviewMode && (
                <button
                  onClick={() => void save()}
                  disabled={!activeImage || busy || autoSaveEnabled}
                  title={
                    autoSaveEnabled
                      ? 'Automatic saving is enabled'
                      : 'Save annotations only'
                  }
                >
                  {busy ? 'Saving...' : 'Save · Ctrl+S'}
                </button>
              )}

              {!isAdminReviewMode && (
                <button
                  onClick={() => void openDownload()}
                  disabled={!activeImage || busy}
                  title="Open dataset download options"
                >
                  Download
                </button>
              )}
            </>
          )}

          {isAdminReviewMode && adminEditMode && (
            <button
              type="button"
              onClick={() => void save()}
              disabled={!activeImage || busy || !dirty}
              title="Save edits to the selected user's assigned annotations"
            >
              {busy ? 'Saving...' : 'Save changes'}
            </button>
          )}

          {onBack && (
            <button onClick={() => void handleBack()}>
              Back
            </button>
          )}
        </div>
      </header>

      <div className="ann-layout">
        {/* LEFT SIDEBAR */}
        <aside className="ann-sidebar">
          <div className="ann-panel-title">
            <b>Dataset images</b>
            <span>{images.length} images</span>
          </div>

          <div className="ann-image-count">
            {images.length
              ? `${activeIndex + 1} / ${images.length}`
              : '0 / 0'}
          </div>

          <div className="ann-thumbnails">
            {images.map((image, index) => (
              <button
                key={image.drive_file_id}
                className={`ann-thumb ${
                  index === activeIndex ? 'active' : ''
                }`}
                onClick={() => void goTo(index)}
              >
                {imageUrls[image.drive_file_id] ? (
                  <img
                    src={imageUrls[image.drive_file_id]}
                    alt=""
                  />
                ) : (
                  <div className="ann-thumb-placeholder">
                    Loading...
                  </div>
                )}

                <span>{image.filename}</span>

                <i
                  className={`ann-status-dot ${image.status}`}
                />
              </button>
            ))}
          </div>

          <div className="ann-navigation">
            <button
              onClick={() => void goTo(activeIndex - 1)}
              disabled={activeIndex === 0}
            >
              ← A Previous
            </button>

            <button
              onClick={() => void goTo(activeIndex + 1)}
              disabled={
                activeIndex >= images.length - 1
              }
            >
              D Next →
            </button>
          </div>
        </aside>

        {/* MAIN CANVAS */}
        <main className="ann-main">
          <div className="ann-toolbar">
            <div className="ann-tool-group">
              {canEdit && (
                <>
                  {([
                    ['select', 'Select'],
                    ['rectangle', '□ Rectangle · W'],
                    ['polygon', '⬡ Polygon · Q'],
                    ['freehand', '✎ Freehand · F'],
                  ] as [Tool, string][]).map(([value, label]) => (
                    <button
                      key={value}
                      className={tool === value ? 'chosen' : ''}
                      onClick={() => {
                        setTool(value)
                        setDraft([])
                      }}
                    >
                      {label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className={`ann-ai-toggle ${aiEnabled ? 'ai-active' : ''}`}
                    onClick={() => toggleAI(!aiEnabled)}
                    disabled={!activeImage}
                    title={
                      customModel
                        ? `Enable or disable AI detection using ${customModel.filename}`
                        : 'Enable or disable AI number plate detection'
                    }
                  >
                    <span>✦</span> AI Assist
                    <span className="ann-ai-state">
                      {aiLoading ? 'Detecting...' : aiEnabled ? 'ON' : 'OFF'}
                    </span>
                  </button>
                  <input
                    ref={modelInputRef}
                    type="file"
                    accept=".pt,.onnx"
                    style={{ display: 'none' }}
                    onChange={handleCustomModelUpload}
                  />
                  <button
                    type="button"
                    className={`ann-model-upload-btn ${customModel ? 'has-model' : ''}`}
                    onClick={() => modelInputRef.current?.click()}
                    disabled={modelUploading}
                    title={
                      customModel
                        ? `Active AI model: ${customModel.filename} (click to replace)`
                        : 'Upload a custom .pt or .onnx model for AI Assist'
                    }
                  >
                    {modelUploading
                      ? 'Uploading...'
                      : customModel
                        ? `↻ ${customModel.filename}`
                        : '↑ Upload model'}
                  </button>
                  {customModel && (
                    <button
                      type="button"
                      className="ann-model-delete-btn"
                      onClick={() => void handleDeleteCustomModel()}
                      title="Delete uploaded model and use project classes"
                    >
                      ✕ Delete
                    </button>
                  )}
                </>
              )}
            </div>

            <div className="ann-tool-group ann-zoom">
              {canEdit && (
                <>
                  <button onClick={undo} disabled={!history.length}>↶</button>
                  <button onClick={redo} disabled={!future.length}>↷</button>
                </>
              )}

              <button
                onClick={() =>
                  setZoom(z => Math.min(8, Number((z * 1.25).toFixed(2))))
                }
                title="Zoom in (+)"
              >
                ＋
              </button>

              <span>{Math.round(zoom * 100)}%</span>

              <button
                onClick={() =>
                  setZoom(z => Math.max(0.25, Number((z / 1.25).toFixed(2))))
                }
                title="Zoom out (-)"
              >
                −
              </button>

              <button
                onClick={() => {
                  setZoom(1)
                  if (canvasAreaRef.current) {
                    canvasAreaRef.current.scrollLeft = 0
                    canvasAreaRef.current.scrollTop = 0
                  }
                }}
                title="Fit full image to canvas"
              >
                Fit
              </button>
            </div>
          </div>

          <div
            ref={canvasAreaRef}
            className="ann-canvas-area"
            onWheel={event => {
              if (event.ctrlKey || event.metaKey) {
                event.preventDefault()

                setZoom(z =>
                  Math.max(
                    0.25,
                    Math.min(
                      8,
                      Number((z * (event.deltaY < 0 ? 1.15 : 1 / 1.15)).toFixed(2)),
                    ),
                  ),
                )
              }
            }}
          >
            {activeImage && activeUrl ? (
              <div
                className="ann-canvas-wrap"
                style={{
                  width: canvasWidth > 0
                    ? Math.max(1, Math.round(canvasWidth * zoom))
                    : 'auto',
                  height: canvasHeight > 0
                    ? Math.max(1, Math.round(canvasHeight * zoom))
                    : 'auto',
                  maxWidth: canvasWidth > 0 ? undefined : '100%',
                  maxHeight: canvasHeight > 0 ? undefined : '100%',
                }}
              >
                <img
                  src={activeUrl}
                  alt={activeImage.filename}
                  onLoad={event => {
                    const img = event.currentTarget
                    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                      setNaturalSizes(old => {
                        const prev = old[activeImage.drive_file_id]
                        if (
                          prev &&
                          prev.w === img.naturalWidth &&
                          prev.h === img.naturalHeight
                        ) {
                          return old
                        }
                        return {
                          ...old,
                          [activeImage.drive_file_id]: {
                            w: img.naturalWidth,
                            h: img.naturalHeight,
                          },
                        }
                      })
                    }
                  }}
                />

                <svg
                  ref={svgRef}
                  viewBox="0 0 1 1"
                  preserveAspectRatio="none"
                  onPointerDown={startDrawing}
                  onPointerMove={moveDrawing}
                  onPointerUp={endDrawing}
                  onDoubleClick={finishPolygon}
                >
                  {annotations.map(renderShape)}

                  {draft.length > 0 && (
                    tool === 'rectangle' &&
                    draft.length > 1 ? (
                      <rect
                        x={Math.min(
                          draft[0].x,
                          draft[draft.length - 1].x,
                        )}
                        y={Math.min(
                          draft[0].y,
                          draft[draft.length - 1].y,
                        )}
                        width={Math.abs(
                          draft[draft.length - 1].x -
                            draft[0].x,
                        )}
                        height={Math.abs(
                          draft[draft.length - 1].y -
                            draft[0].y,
                        )}
                        className="shape-draft"
                      />
                    ) : (
                      <polyline
                        points={draft
                          .map(p => `${p.x},${p.y}`)
                          .join(' ')}
                        className="shape-draft"
                      />
                    )
                  )}
                </svg>
              </div>
            ) : (
              <div className="ann-empty">
                <div>▧</div>

                <h2>
                  {activeImage
                    ? 'Loading image...'
                    : 'No images in this dataset'}
                </h2>

                <p>
                  {activeImage
                    ? activeImage.filename
                    : 'Upload images when creating your project.'}
                </p>
              </div>
            )}
          </div>

          <div className="ann-canvas-footer">
            <span>
              {activeImage?.filename || 'No image selected'}
            </span>

            <span>
              Double-click or press Enter to finish polygon
            </span>
          </div>
        </main>

        {/* RIGHT PROPERTIES PANEL */}
        <aside className="ann-properties">
          <section className="ann-section">
            <div className="ann-panel-title">
              <b>Image status</b>
            </div>

            <div className="ann-status-summary">
              <span
                className={`ann-status-pill ${effectiveStatus}`}
              >
                <i />

                {effectiveStatus === 'annotated' ? 'Annotated' : 'Unannotated'}
              </span>
            </div>
          </section>

          {customModel && (
            <section className="ann-section ann-model-classes-section">
              <div className="ann-panel-title">
                <b>Model classes</b>
                <div className="ann-model-title-actions">
                  <span>
                    {Object.values(modelClassMapping).filter(v => v !== null).length}/{classes.length}
                  </span>
                  {canEdit && (
                    <button
                      type="button"
                      className="ann-model-inline-delete"
                      onClick={() => void handleDeleteCustomModel()}
                      title="Delete uploaded model"
                    >
                      Delete
                    </button>
                  )}
                </div>
              </div>

              <div className="ann-model-meta" title={customModel.filename}>
                {customModel.filename} — Map to project classes
              </div>

              <div className="ann-model-map-list">
                {customModel.classes.map(item => {
                  const mappedProjId = modelClassMapping[item.class_index] ?? null
                  const usedElsewhere = new Set(
                    Object.entries(modelClassMapping)
                      .filter(
                        ([mIdx, pId]) =>
                          Number(mIdx) !== item.class_index && pId !== null && pId !== undefined,
                      )
                      .map(([, pId]) => pId as number),
                  )

                  return (
                    <div
                      key={`model-${item.class_index}`}
                      className={`ann-model-map-row ${mappedProjId !== null ? 'is-mapped' : ''}`}
                    >
                      <div className="ann-model-map-src" title={`${item.class_index}: ${item.class_name}`}>
                        <span className="ann-model-map-idx">{item.class_index}</span>
                        <span className="ann-model-map-name">{item.class_name}</span>
                      </div>

                      <select
                        className="ann-model-map-select"
                        value={mappedProjId === null ? '' : String(mappedProjId)}
                        disabled={!canEdit}
                        onChange={event => {
                          const raw = event.target.value
                          const nextProjId = raw === '' ? null : Number(raw)
                          setModelClassMapping(prev => ({
                            ...prev,
                            [item.class_index]: nextProjId,
                          }))
                          aiRunKeyRef.current = null
                          // Remove previous unsaved AI predictions so new mapping applies cleanly.
                          if (aiEnabled) {
                            setAnnotations(prev => prev.filter(a => a.source !== 'ai'))
                          }
                        }}
                      >
                        <option value="">None</option>
                        {classes.map(proj => {
                          const isTaken = usedElsewhere.has(proj.class_id)
                          return (
                            <option
                              key={proj.class_id}
                              value={String(proj.class_id)}
                              disabled={isTaken}
                            >
                              {proj.class_index}: {proj.class_name}
                              {isTaken ? ' (used)' : ''}
                            </option>
                          )
                        })}
                      </select>
                    </div>
                  )
                })}
              </div>
            </section>
          )}

          <section className="ann-section">
            <div className="ann-panel-title">
              <b>Project classes</b>
              <span>{classes.length}</span>
            </div>

            {classes.map(item => (
              <button
                key={item.class_id}
                className={`ann-class ${
                  activeClass === item.class_id
                    ? 'selected'
                    : ''
                }`}
                onClick={() => {
                  setActiveClass(item.class_id)
                  if (selected !== null && canEdit) {
                    setAnnotations(prev =>
                      prev.map((ann, i) =>
                        i === selected ? { ...ann, class_id: item.class_id } : ann,
                      ),
                    )
                    setDirty(true)
                  }
                }}
              >
                <span>{item.class_index}</span>

                {item.class_name}

                {activeClass === item.class_id && (
                  <b>✓</b>
                )}
              </button>
            ))}
          </section>

          <section className="ann-section ann-label-section">
            <div className="ann-panel-title">
              <b>YOLO label preview</b>
            </div>

            <pre>
              {labelPreview || 'No annotations yet.'}
            </pre>

            <small>
              Rectangle: YOLO detection. Polygon/freehand:
              YOLO segmentation.
            </small>
          </section>

          <section className="ann-section">
            <div className="ann-panel-title">
              <b>Objects in image</b>
              <span>{annotations.length}</span>
            </div>

            {annotations.map((annotation, index) => (
              <button
                key={annotation.id || index}
                className={`ann-object ${
                  selected === index ? 'selected' : ''
                }`}
                onClick={!canEdit ? undefined : () => {
                  setSelected(index)
                  setTool('select')
                  setActiveClass(annotation.class_id)
                }}
              >
                <span>{index + 1}</span>

                {selectableClasses.length > 1 && canEdit ? (
                  <select
                    className="ann-object-select"
                    value={annotation.class_id}
                    onClick={e => e.stopPropagation()}
                    onChange={e => {
                      const newClassId = Number(e.target.value)
                      setAnnotations(prev =>
                        prev.map((ann, i) => i === index ? { ...ann, class_id: newClassId } : ann)
                      )
                      setActiveClass(newClassId)
                      setDirty(true)
                    }}
                  >
                    {selectableClasses.map(c => (
                      <option key={c.class_id} value={c.class_id}>
                        {c.class_index}: {c.class_name}
                      </option>
                    ))}
                  </select>
                ) : (
                  resolveClassInfo(annotation.class_id)?.class_name || 'Unknown'
                )}
                {annotation.source === 'ai' && (
                  <span className="ai-prediction-badge">
                    AI · {
                      ((annotation.confidence || 0) * 100).toFixed(1)
                    }%
                  </span>
                )}
                <small>{annotation.shape_type}</small>
              </button>
            ))}

            {canEdit && (
              <button
                className="ann-delete"
                onClick={deleteSelected}
                disabled={selected === null}
                title="Discard the selected object only"
              >
                Discard selected
              </button>
            )}
          </section>
        </aside>
      </div>

      {/* DOWNLOAD / EXPORT DIALOG */}
      {!isAdminReviewMode && !readOnly && exportOpen && (
        <div
          className="ann-export-backdrop"
          role="presentation"
          onMouseDown={event => {
            if (event.target === event.currentTarget) {
              setExportOpen(false)
            }
          }}
        >
          <section
            className="ann-export-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="ann-export-title"
          >
            <div className="ann-export-heading">
              <div>
                <h2 id="ann-export-title">
                  Export dataset
                </h2>

                <p>
                  Review your annotation progress before
                  downloading.
                </p>
              </div>

              <button
                type="button"
                onClick={() => setExportOpen(false)}
                aria-label="Close"
              >
                ×
              </button>
            </div>

            <div className="ann-export-stats">
              <div>
                <b>{images.length}</b>
                <span>Total images</span>
              </div>

              <div>
                <b>{counts.annotated}</b>
                <span>Annotated</span>
              </div>

              <div>
                <b>{counts.unannotated}</b>
                <span>Unannotated</span>
              </div>
            </div>

            <label className="ann-export-label">
              Download content
            </label>

            <div className="ann-export-options">
              <label>
                <input
                  type="radio"
                  checked={exportFormat === 'labels_only'}
                  onChange={() =>
                    setExportFormat('labels_only')
                  }
                />
                Labels only
              </label>

              <label>
                <input
                  type="radio"
                  checked={exportFormat === 'images_labels'}
                  onChange={() =>
                    setExportFormat('images_labels')
                  }
                />
                Images + labels (ZIP)
              </label>
            </div>

            <label className="ann-export-label">
              Dataset split (must total 100%)
            </label>

            <div className="ann-split-grid">
              <label>
                Train %
                <input
                  type="number"
                  min="0"
                  max="100"
                  value={trainPercent}
                  onChange={e =>
                    setTrainPercent(Number(e.target.value))
                  }
                />
              </label>

              <label>
                Validation %
                <input
                  type="number"
                  min="0"
                  max="100"
                  value={valPercent}
                  onChange={e =>
                    setValPercent(Number(e.target.value))
                  }
                />
              </label>

              <label>
                Test %
                <input
                  type="number"
                  min="0"
                  max="100"
                  value={testPercent}
                  onChange={e =>
                    setTestPercent(Number(e.target.value))
                  }
                />
              </label>
            </div>

            <div
              className={`ann-export-total ${
                trainPercent + valPercent + testPercent === 100
                  ? 'valid'
                  : 'invalid'
              }`}
            >
              Total: {trainPercent + valPercent + testPercent}%
              {' '}
              {trainPercent + valPercent + testPercent === 100
                ? '✓'
                : '— Must equal 100%'}
            </div>

            <div className="ann-export-actions">
              <button
                type="button"
                className="ann-export-cancel"
                onClick={() => setExportOpen(false)}
              >
                Cancel
              </button>

              <button
                type="button"
                className="ann-export-download"
                onClick={() => void exportDataset()}
                disabled={
                  exportBusy ||
                  trainPercent + valPercent + testPercent !== 100
                }
              >
                {exportBusy
                  ? 'Preparing ZIP…'
                  : 'Download dataset'}
              </button>
            </div>
          </section>
        </div>
      )}

      {/* FOOTER */}
      <footer className="ann-footer">
        <span>{message}</span>

        <div>
          <b className="green-text">
            {counts.annotated} Annotated
          </b>

          <b className="red-text">
            {counts.unannotated} Unannotated
          </b>

          <span>
            {annotations.length} objects in current image
          </span>
        </div>
      </footer>
    </div>
  )
}