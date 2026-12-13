// The four-method comparison on the frozen primary configurations.
//
// On request (UI, 2026-11-26) this page carries the comparison table alone: the per-method detail, the
// per-seed breakdown and the paired-difference tests were withdrawn from the view. On request (UI,
// 2026-11-29) its scope legend and its provenance footer were withdrawn too, and a per-method confusion
// matrix was added from the payload's pooled counts. Nothing was recomputed and nothing was removed from
// the payload — every withdrawn block still exists in results/p17/dashboard/final_evidence.json and in
// results/p17/analysis/ANALYSIS.md.
//
// The centralized reference, the two federated baselines and the proposed federated method are kept in
// three visually distinct families, so the comparison cannot be read as a single ranking. No value on this
// page comes from the superseded experiment.
import React from 'react'
import { Panel } from '../../lib/ui.jsx'
import { useFinalEvidence } from '../lib/source.js'
import MethodTable from '../components/MethodTable.jsx'
import ConfusionMatrix from '../components/ConfusionMatrix.jsx'
import { methodOrder } from '../lib/source.js'

export default function Methods() {
  const state = useFinalEvidence()
  return (
    <Panel state={state} title="Method comparison" what="the four-method comparison">
      {d => {
        const o = d.overall
        const stats = o.methods
        return (
          <>
            <MethodTable data={d} stats={stats} rule={false} />

            <div className="hd final-cm-hd"><b>Confusion matrix</b>
              <span className="note">{o.pooled_counts?.proposed?.note}</span></div>
            <ConfusionMatrix data={d} order={methodOrder(d)} />
          </>
        )
      }}
    </Panel>
  )
}
