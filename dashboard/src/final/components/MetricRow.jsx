// Accuracy, precision, recall and F1 as a four-up card. Every value arrives from the adapter.
//
// A null statistic renders the missing-data message through ui.Metric, never a zero. Where a statistic is
// undefined because the scope has no positive records, or because the detector flagged nobody, the count of
// undefined cases is shown beside it rather than folded into the mean.
import React from 'react'
import { Metric } from '../../lib/ui.jsx'

const METRICS = [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'],
  ['f1', 'F1 score']]

export default function MetricRow({ stats, digits = 4, showSpread = true }) {
  if (!stats) return null
  return (
    <div className="grid g4">
      {METRICS.map(([key, label]) => {
        const d = stats[key] ?? {}
        const hint = []
        if (showSpread && d.std != null) hint.push(`sd ${d.std.toFixed(digits)}`)
        if (d.n != null) hint.push(`n ${d.n}`)
        if (d.undefined) hint.push(`${d.undefined} undefined`)
        return (
          <Metric key={key} label={label} value={d.mean} digits={digits}
            hint={hint.length ? hint.join(' · ') : undefined} />
        )
      })}
    </div>
  )
}

/** Min / median / max for one metric, for pages that show the spread explicitly. */
export function Spread({ stat, label = 'F1', digits = 4 }) {
  if (!stat) return null
  const v = x => (x == null ? 'n/a' : x.toFixed(digits))
  return (
    <div className="note">
      {label} range — min {v(stat.min)} · median {v(stat.median)} · max {v(stat.max)}
    </div>
  )
}
