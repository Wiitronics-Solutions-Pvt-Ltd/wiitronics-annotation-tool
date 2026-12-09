import { useEffect, useState } from 'react'

export type AppTheme = 'light' | 'dark'

const THEME_STORAGE_KEY = 'wiitronics-theme'
const THEME_EVENT_NAME = 'wiitronics-theme-change'

/** Read the persisted theme preference, defaulting strictly to light mode. */
export function getStoredTheme(): AppTheme {
  try {
    return localStorage.getItem(THEME_STORAGE_KEY) === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
  }
}

/** Apply the given theme to the root document element and sync color-scheme. */
export function applyTheme(theme: AppTheme): void {
  if (typeof document === 'undefined') return
  document.documentElement.dataset.theme = theme
  document.documentElement.style.colorScheme = theme
}

/** Persist the theme, apply it globally, and notify all mounted listeners. */
export function setAppTheme(theme: AppTheme): void {
  try {
    localStorage.setItem(THEME_STORAGE_KEY, theme)
  } catch (err) {
    console.warn('Could not persist theme preference:', err)
  }
  applyTheme(theme)
  if (typeof window !== 'undefined') {
    window.dispatchEvent(new CustomEvent<AppTheme>(THEME_EVENT_NAME, { detail: theme }))
  }
}

/** React hook keeping any page or widget synchronized with the global light/dark theme. */
export function useAppTheme(): [AppTheme, (next: AppTheme) => void, () => void] {
  const [theme, setThemeState] = useState<AppTheme>(() => {
    const initial = getStoredTheme()
    applyTheme(initial)
    return initial
  })

  useEffect(() => {
    applyTheme(theme)
  }, [theme])

  useEffect(() => {
    const onThemeEvent = (event: Event) => {
      const detail = (event as CustomEvent<AppTheme>).detail
      if (detail === 'light' || detail === 'dark') {
        setThemeState(detail)
      }
    }
    const onStorage = (event: StorageEvent) => {
      if (event.key === THEME_STORAGE_KEY) {
        setThemeState(event.newValue === 'dark' ? 'dark' : 'light')
      }
    }
    window.addEventListener(THEME_EVENT_NAME, onThemeEvent)
    window.addEventListener('storage', onStorage)
    return () => {
      window.removeEventListener(THEME_EVENT_NAME, onThemeEvent)
      window.removeEventListener('storage', onStorage)
    }
  }, [])

  const updateTheme = (next: AppTheme) => {
    setThemeState(next)
    setAppTheme(next)
  }

  const toggleTheme = () => {
    updateTheme(theme === 'light' ? 'dark' : 'light')
  }

  return [theme, updateTheme, toggleTheme]
}
