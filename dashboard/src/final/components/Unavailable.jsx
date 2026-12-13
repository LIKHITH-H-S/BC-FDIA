// The one renderer of missing final evidence.
//
// Where the frozen experiment does not contain something, the page says so here. It never shows a zero,
// an approximation, a reconstructed figure or a value from the superseded experiment in its place.
import React from 'react'

export default function Unavailable({ entry, item, reason }) {
  const label = entry?.item ?? item
  const why = entry?.reason ?? reason
  const marker = entry?.marker ?? 'NOT RECONSTRUCTABLE WITHOUT NEW EXPERIMENT'
  return (
    <div className="final-unavailable">
      <div className="final-unavailable-hd">Not available in the frozen final experiment</div>
      {label && <div className="lbl">{label}</div>}
      {why && <div className="note">{why}</div>}
      <div className="final-marker">{marker}</div>
    </div>
  )
}

/** A list of every unavailable entry the payload carries. */
export function UnavailableList({ entries }) {
  if (!entries?.length) return null
  return (
    <div className="final-unavailable-list">
      {entries.map(e => <Unavailable key={e.item} entry={e} />)}
    </div>
  )
}
