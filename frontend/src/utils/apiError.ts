export function formatApiErrorMessage(
  error: unknown,
  fallback = 'An unexpected error occurred. Please try again.'
): string {
  if (!error) return fallback

  const rawMessage = error instanceof Error ? error.message : String(error)
  if (
    rawMessage.includes('Failed to fetch') ||
    rawMessage.includes('NetworkError') ||
    rawMessage.includes('fetch failed') ||
    rawMessage.includes('Network request failed') ||
    rawMessage.includes('net::ERR_CONNECTION_REFUSED') ||
    rawMessage.includes('Load failed')
  ) {
    return 'Backend server is not running or unreachable. Please Again Later.'
  }

  return rawMessage || fallback
}

export async function handleApiResponse<T = any>(
  response: Response,
  defaultUserError = 'The request could not be completed.'
): Promise<T> {
  const data = await response.json().catch(() => ({}))

  if (!response.ok) {
    const detail = typeof data.detail === 'string' ? data.detail : ''
    if (response.status >= 500) {
      throw new Error(
        detail
          ? `Server error (${response.status}): ${detail}`
          : `Backend error (${response.status}). The server encountered an issue. Please check backend terminal.`
      )
    }
    if (response.status === 401) {
      throw new Error(detail || 'Invalid credentials or session expired. Please sign in again.')
    }
    if (response.status === 403) {
      throw new Error(detail || 'Access denied. You do not have permission for this action.')
    }
    if (response.status === 404) {
      throw new Error(detail || 'Requested resource was not found.')
    }
    if (response.status === 422) {
      throw new Error(detail || 'Invalid input. Please check the entered fields.')
    }

    throw new Error(detail || defaultUserError)
  }

  return data as T
}
