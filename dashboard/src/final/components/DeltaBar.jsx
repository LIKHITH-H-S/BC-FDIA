// A signed paired difference with its confidence interval, drawn to scale around zero.
//
// The bar is a rendering of numbers passed in; the component defines no experimental value. Where an
// interval crosses zero the bar says so in words as well as in geometry, so a reader cannot take a visual
// impression for a result.
import React from 'react'

const W = 420
const H = 46
const PAD = 8

/**
 * The axis extent, derived from the values being drawn rather than fixed here, so the component
 * carries no number of its own and a larger difference is never clipped out of sight.
 */
function domainFor(mean, ci) {
  const vals = [mean, ci?.[0], ci?.[1]].filter(v => v != null).map(Math.abs)
  const widest = vals.length ? Math.max(...vals) : 1
  return widest * 1.4 || 1
}

export default function DeltaBar({ mean, ci, domain, label, p, note }) {
  if (mean == null) return null
  const extent = domain ?? domainFor(mean, ci)
  const mid = W / 2
  const scale = (W / 2 - PAD) / extent
  const x = v => mid + Math.max(-extent, Math.min(extent, v)) * scale
  const lo = ci?.[0]
  const hi = ci?.[1]
  const crosses = lo != null && hi != null && lo <= 0 && hi >= 0
  const sign = mean > 0 ? 'final-pos' : mean < 0 ? 'final-neg' : 'final-zero'
  return (
    <div className="final-delta">
      {label && <div className="lbl">{label}</div>}
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} role="img"
        aria-label={`difference ${mean}`}>
        <line x1={PAD} y1={H - 12} x2={W - PAD} y2={H - 12} className="final-axis" />
        <line x1={mid} y1={6} x2={mid} y2={H - 8} className="final-zero-line" />
        <rect x={Math.min(mid, x(mean))} y={14} width={Math.abs(x(mean) - mid)} height={10}
          className={`final-bar ${sign}`} />
        {lo != null && hi != null && (
          <>
            <line x1={x(lo)} y1={19} x2={x(hi)} y2={19} className="final-ci" />
            <line x1={x(lo)} y1={13} x2={x(lo)} y2={25} className="final-ci" />
            <line x1={x(hi)} y1={13} x2={x(hi)} y2={25} className="final-ci" />
          </>
        )}
        <text x={PAD} y={H - 2} className="final-tick">−{extent.toFixed(3)}</text>
        <text x={mid - 4} y={H - 2} className="final-tick">0</text>
        <text x={W - PAD - 24} y={H - 2} className="final-tick">+{extent.toFixed(3)}</text>
      </svg>
      <div className="note">
        {mean > 0 ? '+' : ''}{mean.toFixed(4)}
        {lo != null && hi != null && ` · 95% CI [${lo > 0 ? '+' : ''}${lo.toFixed(4)}, `
          + `${hi > 0 ? '+' : ''}${hi.toFixed(4)}]`}
        {p != null && ` · p = ${p < 1e-4 ? p.toExponential(2) : p.toFixed(4)}`}
        {crosses && ' · the interval includes zero'}
      </div>
      {note && <div className="note">{note}</div>}
    </div>
  )
}
