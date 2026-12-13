// The finalized per-round pipeline, drawn in its fixed order.
//
// The stage names describe the architecture that produced the frozen results. No stage carries a numeric
// constant of its own: where a stage has a threshold or a formula, the text comes from the payload's own
// architecture stanza, so the diagram cannot drift from what actually ran.
//
// The ledger is not a stage of this pipeline: the matrix runs build no chain, which the integrity page
// states directly.
import React from 'react'
import { Flow } from '../../lib/ui.jsx'

const STAGE_NAMES = [
  ['Local training', null],
  ['Model updates', null],
  ['Rolling cosine', 'similarity'],
  ['Dynamic graph', 'graph'],
  ['GNN probability', 'gnn'],
  ['Trust-aware score', 'aggregation'],
  ['Aggregation weights', 'aggregation'],
  ['Global model', null],
]

export default function PipelineFlow({ active, architecture }) {
  const stages = STAGE_NAMES.map(([name, key], i) => ({
    name,
    stage: i + 1,
    hint: key && architecture ? architecture[key] : undefined,
  }))
  return <Flow stages={stages} active={active} />
}
