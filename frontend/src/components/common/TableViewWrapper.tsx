import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from 'react'
import { Check, Columns3, Copy, Maximize2, Minimize2 } from 'lucide-react'
import './TableViewWrapper.css'

interface TableViewWrapperProps {
  title?: string
  children: ReactNode
  className?: string
}

interface ColumnMeta {
  index: number
  label: string
}

/**
 * Wraps any data table with Full Screen, Copy Table (TSV), and Filter Column controls.
 */
export function TableViewWrapper({ title, children, className = '' }: TableViewWrapperProps) {
  const rawId = useId().replace(/:/g, '')
  const wrapperAttr = `tbl-${rawId}`
  const containerRef = useRef<HTMLDivElement>(null)
  const filterAnchorRef = useRef<HTMLDivElement>(null)

  const [columns, setColumns] = useState<ColumnMeta[]>([])
  const [hiddenIndices, setHiddenIndices] = useState<number[]>([])
  const [filterOpen, setFilterOpen] = useState(false)
  const [isFullscreen, setIsFullscreen] = useState(false)
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    const container = containerRef.current
    if (!container) return
    const headers = Array.from(container.querySelectorAll('table thead th'))
    const parsed = headers.map((th, idx) => ({
      index: idx,
      label: th.textContent?.trim() || `Column ${idx + 1}`,
    }))
    setColumns((prev) => {
      if (
        prev.length === parsed.length &&
        prev.every((col, i) => col.label === parsed[i]?.label)
      ) {
        return prev
      }
      return parsed
    })
  }, [children])

  useEffect(() => {
    if (!filterOpen) return
    const handleOutside = (event: MouseEvent) => {
      if (filterAnchorRef.current && !filterAnchorRef.current.contains(event.target as Node)) {
        setFilterOpen(false)
      }
    }
    document.addEventListener('mousedown', handleOutside)
    return () => document.removeEventListener('mousedown', handleOutside)
  }, [filterOpen])

  useEffect(() => {
    if (!isFullscreen) return
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setIsFullscreen(false)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [isFullscreen])

  const hiddenCss = useMemo(() => {
    if (hiddenIndices.length === 0) return ''
    return hiddenIndices
      .map(
        (idx) =>
          `[data-table-wrapper="${wrapperAttr}"] table th:nth-child(${idx + 1}), [data-table-wrapper="${wrapperAttr}"] table td:nth-child(${idx + 1}) { display: none !important; }`,
      )
      .join('\n')
  }, [hiddenIndices, wrapperAttr])

  const toggleColumn = (colIndex: number) => {
    setHiddenIndices((prev) => {
      if (prev.includes(colIndex)) {
        return prev.filter((item) => item !== colIndex)
      }
      if (columns.length > 0 && prev.length >= columns.length - 1) {
        return prev
      }
      return [...prev, colIndex]
    })
  }

  const handleCopyTable = async () => {
    const table = containerRef.current?.querySelector('table')
    if (!table) return
    const rows = Array.from(table.querySelectorAll('tr'))
    const lines = rows
      .map((row) => {
        const cells = Array.from(row.querySelectorAll('th, td'))
        return cells
          .filter((_, idx) => !hiddenIndices.includes(idx))
          .map((cell) => (cell.textContent ?? '').replace(/\s+/g, ' ').trim())
          .join('\t')
      })
      .filter((line) => line.length > 0)

    if (lines.length === 0) return
    try {
      await navigator.clipboard.writeText(lines.join('\n'))
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    } catch {
      // Fallback copy via temporary textarea if clipboard API is unavailable.
      const textarea = document.createElement('textarea')
      textarea.value = lines.join('\n')
      textarea.style.position = 'fixed'
      textarea.style.opacity = '0'
      document.body.appendChild(textarea)
      textarea.select()
      document.execCommand('copy')
      document.body.removeChild(textarea)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1800)
    }
  }

  return (
    <>
      {isFullscreen && (
        <div
          className="table-view-backdrop"
          onClick={() => setIsFullscreen(false)}
          aria-hidden="true"
        />
      )}

      {hiddenCss && <style>{hiddenCss}</style>}

      <div
        ref={containerRef}
        data-table-wrapper={wrapperAttr}
        className={`table-view-wrapper ${isFullscreen ? 'is-fullscreen' : ''} ${className}`.trim()}
      >
        <div className="table-view-toolbar">
          {title ? <span className="table-view-title">{title}</span> : <span />}
          <div className="table-view-actions">
            {columns.length > 0 && (
              <div className="table-view-filter-anchor" ref={filterAnchorRef}>
                <button
                  type="button"
                  className={`table-view-btn ${hiddenIndices.length > 0 || filterOpen ? 'is-active' : ''}`}
                  onClick={() => setFilterOpen((open) => !open)}
                >
                  <Columns3 size={14} />
                  <span>
                    Filter Columns
                    {hiddenIndices.length > 0
                      ? ` (${columns.length - hiddenIndices.length}/${columns.length})`
                      : ''}
                  </span>
                </button>
                {filterOpen && (
                  <div className="table-view-filter-menu">
                    <div className="table-view-filter-head">
                      <span>Visible columns</span>
                      {hiddenIndices.length > 0 && (
                        <button
                          type="button"
                          className="table-view-reset-btn"
                          onClick={() => setHiddenIndices([])}
                        >
                          Show all
                        </button>
                      )}
                    </div>
                    {columns.map((col) => {
                      const visible = !hiddenIndices.includes(col.index)
                      return (
                        <label key={col.index} className="table-view-filter-item">
                          <input
                            type="checkbox"
                            checked={visible}
                            onChange={() => toggleColumn(col.index)}
                          />
                          <span>{col.label}</span>
                        </label>
                      )
                    })}
                  </div>
                )}
              </div>
            )}

            <button type="button" className="table-view-btn" onClick={handleCopyTable}>
              {copied ? <Check size={14} /> : <Copy size={14} />}
              <span>{copied ? 'Copied' : 'Copy Table'}</span>
            </button>

            <button
              type="button"
              className={`table-view-btn ${isFullscreen ? 'is-active' : ''}`}
              onClick={() => setIsFullscreen((prev) => !prev)}
            >
              {isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
              <span>{isFullscreen ? 'Exit Full Screen' : 'Full Screen'}</span>
            </button>
          </div>
        </div>

        <div className="table-view-body">{children}</div>
      </div>
    </>
  )
}
