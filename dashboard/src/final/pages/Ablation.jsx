// Page 3 — the component evidence the frozen experiment actually contains.
//
// Two steps, and only two. The second step changes four components together, so it is evidence for the
// detection bundle and not for the GNN, the graph, the rolling cosine or the aggregation factor
// individually. The caution block below the ladder is not optional dressing: it is the finding.
import React from 'react'
import { Card, Panel } from '../../lib/ui.jsx'
import { useFinalEvidence } from '../lib/source.js'
import LadderDiagram from '../components/LadderDiagram.jsx'
import DeltaBar from '../components/DeltaBar.jsx'
import Unavailable from '../components/Unavailable.jsx'
import EvidenceSource from './EvidenceSource.jsx'

const BUNDLE = 'Rolling cosine + dynamic graph + 3-feature GNN + (1 − P_k) aggregation factor'

export default function Ablation() {
  const state = useFinalEvidence()
  return (
    <Panel state={state} title="Ablation and component evidence" what="the ablation evidence">
      {d => {
        const a = d.ablation
        const steps = a.steps
        const ci = a.cell_level_intervals
        const bundleEntry = (d.unavailable || []).find(u =>
          u.item.toLowerCase().includes('component-level ablation'))
        return (
          <>
            <p className="note">
              The four-method ladder is a two-step ladder. Only the first step changes a single
              component; the second changes four together. What follows is exactly what the frozen
              experiment measures.
            </p>

            <LadderDiagram steps={steps} bundleLabel={BUNDLE} />

            <Card title="The detection bundle" className="final-caution">
              <p className="final-claim">{BUNDLE}</p>
              <p className="note">{d.claim_boundaries.detection_bundle}.</p>
              <p className="note">{d.claim_boundaries.ablation_split}.</p>
            </Card>

            <Card title="Step 1 — voltage trust" className="final-sub">
              <p className="note">{steps.step_1_voltage_trust.isolates}.</p>
              <DeltaBar label="ΔF1, FedAvg + Trust − Standard FedAvg"
                mean={steps.step_1_voltage_trust.result.mean_difference}
                ci={ci.trust_only_vs_fedavg?.ci95}
                p={ci.trust_only_vs_fedavg?.wilcoxon_p}
                note={steps.step_1_voltage_trust.confound} />
              <p className="note">
                Better in {steps.step_1_voltage_trust.result.better_pct.toFixed(1)}% of
                configurations, tied in {steps.step_1_voltage_trust.result.tied_pct.toFixed(1)}%,
                worse in {steps.step_1_voltage_trust.result.worse_pct.toFixed(1)}%. The trust step
                moves accuracy and F1; on this evidence it does not move precision or recall.
              </p>
            </Card>

            <Card title="Step 2 — detection bundle" className="final-sub">
              <p className="note">{steps.step_2_detection_subsystem.isolates}.</p>
              <DeltaBar label="ΔF1, Full Proposed − FedAvg + Trust"
                mean={steps.step_2_detection_subsystem.result.mean_difference}
                ci={ci.proposed_vs_trust_only?.ci95}
                p={ci.proposed_vs_trust_only?.wilcoxon_p}
                note={steps.step_2_detection_subsystem.confound} />
              <p className="note">
                Better in {steps.step_2_detection_subsystem.result.better_pct.toFixed(1)}% of
                configurations. Recall rises and precision falls in this step; both are reported on
                the method comparison page.
              </p>
            </Card>

            <Card title="What no experiment here isolates" className="final-caution">
              <ul className="note">{a.not_isolated.map(x => <li key={x}>{x}</li>)}</ul>
              {bundleEntry && <Unavailable entry={bundleEntry} />}
            </Card>

            <Card title="What each method wires" className="final-sub">
              <table>
                <thead>
                  <tr><th>Method</th><th>Trust</th><th>Rolling cosine</th><th>Graph</th>
                    <th>GNN</th><th>Aggregation</th></tr>
                </thead>
                <tbody>
                  {['centralized', 'fedavg', 'fedavg_trust', 'proposed'].map(m => {
                    const w = a.what_the_four_methods_wire[m] || {}
                    const cell = v => (v ? <span className="note">{v}</span>
                      : <span className="na">—</span>)
                    return (
                      <tr key={m} className={m === 'proposed' ? 'final-proposed' : ''}>
                        <td>{d.methods[m].label}</td>
                        <td>{cell(w.trust)}</td><td>{cell(w.similarity)}</td>
                        <td>{cell(w.graph)}</td><td>{cell(w.gnn)}</td>
                        <td>{cell(w.aggregation)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </Card>

            <EvidenceSource data={d} parts={['ablation']} />
          </>
        )
      }}
    </Panel>
  )
}
