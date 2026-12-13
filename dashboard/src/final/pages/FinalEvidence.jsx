// Page 7 — the final test evidence, with confusion matrices from the stored counts.
//
// The counts are read from the artifacts. They are not reconstructed from precision and recall, and no
// confusion matrix is averaged across seeds or configurations: where a single matrix is shown for a set of
// runs it is an explicit sum, labelled as one.
import React from 'react'
import { Card, Confusion, Panel, Val } from '../../lib/ui.jsx'
import { useFinalEvidence } from '../lib/source.js'
import MethodTable, { BreakdownTable } from '../components/MethodTable.jsx'
import MetricRow from '../components/MetricRow.jsx'
import EvidenceSource from './EvidenceSource.jsx'

const ORDER = ['centralized', 'fedavg', 'fedavg_trust', 'proposed']

// The payload's claim-boundary strings are lower-case fragments, so they read correctly inside a
// sentence. Where one leads a sentence, only its first character is raised; the wording is untouched.
const cap = s => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s)

export default function FinalEvidence() {
  const state = useFinalEvidence()
  return (
    <Panel state={state} title="Final test evidence" what="the final test results">
      {d => {
        const o = d.overall
        return (
          <>
            <Card title="Primary balanced test definition" className="final-sub">
              <p className="note">{d.provenance.primary_scope_definition}.</p>
              <p className="note">
                {o.configurations} primary configurations. Within each configuration all four methods
                score the same held-out records, verified by one shared digest
                (<span className="mono">{d.provenance.test_set_sha256.slice(0, 16)}…</span>). The
                test split is read for final scoring only.
              </p>
            </Card>

            <Card title="Proposed method — final metrics" className="final-sub">
              <MetricRow stats={o.methods.proposed} />
            </Card>

            <Card title="All four methods" className="final-sub">
              <MethodTable data={d} stats={o.methods} />
            </Card>

            <Card title="Confusion matrices from the stored counts" className="final-sub">
              <p className="note">
                Each matrix below is the sum of the stored per-configuration counts for that method
                over the {o.configurations} primary configurations. The counts are read from the
                artifacts: they are not reconstructed from precision and recall, and no matrix is an
                average of matrices.
              </p>
              <div className="grid g2">
                {ORDER.map(m => {
                  const c = o.pooled_counts[m].pooled_confusion_counts
                  return (
                    <div key={m} className={m === 'proposed' ? 'final-proposed-box' : ''}>
                      <div className="lbl">{d.methods[m].label}</div>
                      <Confusion c={c} labels={['FDIA record', 'normal record']} />
                      <div className="note">
                        {(c.tp + c.fp + c.fn + c.tn).toLocaleString()} test records summed ·
                        {' '}micro F1 <Val value={o.pooled_counts[m].micro_f1} digits={4} />
                      </div>
                      <div className="note">{o.pooled_counts[m].note}</div>
                    </div>
                  )
                })}
              </div>
            </Card>

            <Card title="Scenario-level results" className="final-sub">
              <BreakdownTable data={d} groups={d.scenario.by_scenario} label="Scenario"
                metric="f1" />
              <p className="note">Mean F1 per scenario across the primary configurations.</p>
              <BreakdownTable data={d} groups={d.scenario.by_scenario} label="Scenario"
                metric="accuracy" />
              <p className="note">Mean accuracy per scenario.</p>
            </Card>

            <Card title="The other stored test scopes" className="final-sub">
              <p className="note">
                The frozen runs also store three further scopes. The <b>original</b> scope holds only
                the 150 held-out clean records, so it contains no positive cases: recall and F1 are
                undefined there and are reported as undefined, never as zero.
              </p>
              <table>
                <thead>
                  <tr><th>Scope</th>
                    {ORDER.map(m => <th key={m}>{d.methods[m].label} F1</th>)}</tr>
                </thead>
                <tbody>
                  {Object.entries(o.robustness_other_scopes).map(([scope, blk]) => (
                    <tr key={scope}>
                      <td>{scope}</td>
                      {ORDER.map(m => (
                        <td key={m}>
                          <Val value={blk[m].f1?.mean} digits={4} />
                          {blk[m].f1?.undefined
                            ? <span className="note"> ({blk[m].f1.undefined} undefined)</span>
                            : null}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>

            <Card title="Conclusions supported by this evidence" className="final-sub">
              <table>
                <thead><tr><th>Question</th><th>Verdict</th><th>mean ΔF1</th><th>median ΔF1</th>
                  <th>better</th><th>worse</th></tr></thead>
                <tbody>
                  {[['q1_proposed_vs_standard_fedavg', 'Proposed vs Standard FedAvg'],
                    ['q2_proposed_vs_fedavg_trust', 'Proposed vs FedAvg + Trust'],
                    ['q1b_proposed_vs_centralized_mlp', 'Proposed vs Centralized MLP']]
                    .map(([key, label]) => {
                      const v = d.conclusion[key]
                      return (
                        <tr key={key}>
                          <td>{label}</td>
                          <td><b>{v.answer}</b></td>
                          <td><Val value={v.mean_difference} digits={4} /></td>
                          <td><Val value={v.median_difference} digits={4} /></td>
                          <td>{v.better_pct.toFixed(1)}%</td>
                          <td>{v.worse_pct.toFixed(1)}%</td>
                        </tr>
                      )
                    })}
                </tbody>
              </table>
              <p className="note">{d.conclusion.verdict_rule}.</p>
              <p className="note">{d.claim_boundaries.versus_centralized}.</p>
            </Card>

            <Card title="Limitations" className="final-caution">
              <p className="note">
                Every item below is already shown elsewhere on this dashboard; this card gathers them
                in one place. Each figure is read from the same evidence as the page it comes from.
              </p>
              <ul className="note">
                <li>
                  <b>No superiority over centralized training.</b>{' '}
                  {cap(d.claim_boundaries.versus_centralized)}. Worse in{' '}
                  {d.conclusion.q1b_proposed_vs_centralized_mlp.worse_pct.toFixed(1)}% of
                  configurations.
                </li>
                <li>
                  <b>The mean advantage is not uniform.</b> In{' '}
                  {d.conclusion.q3_by_scenario.does_not_in.length} of{' '}
                  {Object.keys(d.conclusion.q3_by_scenario.per_scenario).length} scenarios at least
                  one federated baseline is ahead of the proposed method:{' '}
                  {d.conclusion.q3_by_scenario.does_not_in.join(', ')}.
                </li>
                <li>
                  <b>Every method degrades at the largest client count.</b> At K = 20 the proposed
                  method reaches mean F1{' '}
                  <Val value={d.client_count.by_client_count['20'].methods.proposed.f1.mean}
                    digits={4} />, below its value at every smaller K, and the centralized model is
                  ahead there.
                </li>
                <li>
                  <b>The client-level model provides {d.claim_boundaries.gnn}.</b> Client-level F1
                  runs from <Val value={d.gnn.primary.by_scenario.A_single.f1.mean} digits={4} /> for a
                  single attacker down to{' '}
                  <Val value={d.gnn.primary.by_scenario.C_coordinated.f1.mean} digits={4} /> against
                  a coordinated group, and the detector flags no client at all in{' '}
                  {d.gnn.primary.overall.silent_detector_configurations} primary configurations.
                </li>
                <li>
                  <b>Coordinated attackers are the hardest case for attribution.</b> They are also
                  the better-connected nodes in the client graph; that this is why attribution fails
                  there remains a hypothesis, not a tested mechanism.
                </li>
                <li>
                  <b>Component-level effects inside the detection bundle are not isolated.</b>{' '}
                  {cap(d.claim_boundaries.detection_bundle)}.
                </li>
                <li>
                  <b>The frozen matrix contains no blockchain ledger.</b>{' '}
                  {cap(d.claim_boundaries.ledger)}.
                </li>
              </ul>
            </Card>

            <EvidenceSource data={d} parts={['overall', 'scenario', 'conclusion']} />
          </>
        )
      }}
    </Panel>
  )
}
