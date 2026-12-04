interface WiitronicsLogoProps {
  size?: 'sm' | 'md' | 'lg'
  subtitle?: string
  showTagline?: boolean
  inverted?: boolean
}

/**
 * Renders the Wiitronics brand wordmark with WII in brand cyan and TRONICS in theme text color.
 */
export function WiitronicsLogo({
  size = 'md',
  subtitle,
  showTagline = false,
  inverted = false,
}: WiitronicsLogoProps) {
  const fontSize = size === 'lg' ? 30 : size === 'sm' ? 18 : 22
  const tracking = size === 'lg' ? '0.06em' : '0.05em'
  const tronicsColor = inverted ? '#ffffff' : 'var(--text-primary, #0b1f3a)'
  const subColor = inverted ? 'rgba(226, 232, 240, 0.8)' : 'var(--text-secondary, #3b5370)'

  return (
    <div
      style={{
        display: 'inline-flex',
        flexDirection: 'column',
        alignItems: 'flex-start',
        gap: subtitle || showTagline ? 2 : 0,
        lineHeight: 1.05,
        userSelect: 'none',
      }}
    >
      <div
        style={{
          fontFamily: 'Inter, system-ui, -apple-system, sans-serif',
          fontWeight: 900,
          fontSize,
          letterSpacing: tracking,
          display: 'inline-flex',
          alignItems: 'baseline',
        }}
      >
        <span style={{ color: 'var(--brand-cyan, oklch(71.5% 0.143 215.221))' }}>WII</span>
        <span style={{ color: tronicsColor }}>TRONICS</span>
      </div>
      {(subtitle || showTagline) && (
        <span
          style={{
            fontSize: size === 'lg' ? 12 : 11,
            fontWeight: 600,
            letterSpacing: '0.04em',
            color: subColor,
          }}
        >
          {subtitle ?? 'Sense more with wireless'}
        </span>
      )}
    </div>
  )
}
