// Page 1 — Research overview of the frozen final experiment.
//
// Every figure here is read from the payload the adapter supplies. The headline states what the experiment
// supports and no more: the strongest federated approach in the evaluated primary configurations. The
// comparison against the centralized model sits in the same card as the headline, not in a footnote, so the
// bound travels with the claim.
import React from 'react'
import { Card, Panel, Tag } from '../../lib/ui.jsx'
import { useFinalEvidence } from '../lib/source.js'
import EvidenceSource from './EvidenceSource.jsx'
import PipelineFlow from '../components/PipelineFlow.jsx'

export default function Overview() {
  const state = useFinalEvidence()
  return (
    <>
      <Panel state={state} title="Blockchain-enabled trust-aware federated learning for FDIA detection"
        what="the frozen final experiment">
        {d => {
          const p = d.provenance
          const b = d.claim_boundaries
          return (
            <>
              <p className="note">
                Detecting false data injection attacks in smart-grid measurements under federated
                learning, where some participating clients may be compromised. Four methods are
                evaluated on one shared protocol so that only the aggregation rule differs between
                the federated ones.
              </p>

              <div className="grid g4" style={{ marginTop: '.8rem' }}>
                <div><div className="lbl">Dataset</div>
                  <div className="kpi">{d.protocol.records}</div>
                  <div className="note">unique records</div></div>
                <div><div className="lbl">Split</div>
                  <div className="kpi">{d.protocol.train}/{d.protocol.validation}/{d.protocol.test}</div>
                  <div className="note">train / validation / test</div></div>
                <div><div className="lbl">Federated rounds</div>
                  <div className="kpi">{d.protocol.rounds}</div>
                  <div className="note">per configuration</div></div>
                <div><div className="lbl">Client counts</div>
                  <div className="kpi">{d.design.dimensions.client_counts.join(' · ')}</div>
                  <div className="note">K, each under both partitions</div></div>
              </div>

              <div className="grid g4" style={{ marginTop: '.8rem' }}>
                <div><div className="lbl">Configurations</div>
                  <div className="kpi">{p.configurations}</div>
                  <div className="note">{p.method_runs} method runs</div></div>
                <div><div className="lbl">Primary</div>
                  <div className="kpi">{p.primary_configurations}</div>
                  <div className="note">used for every headline figure</div></div>
                <div><div className="lbl">Attacker-majority</div>
                  <div className="kpi">{p.degenerate_configurations}</div>
                  <div className="note">reported separately as stress</div></div>
                <div><div className="lbl">Seeds</div>
                  <div className="kpi">{p.seeds.join(' · ')}</div>
                  <div className="note">paired across methods</div></div>
              </div>

              <Card title="Primary test scope" className="final-sub">
                <p className="note">{p.primary_scope_definition}.</p>
                <p className="note">
                  The held-out test records are the same for all four methods in a configuration,
                  verified by one shared digest, and are read for final scoring only.
                </p>
              </Card>

              <Card title="Headline result" className="final-headline">
                <p className="final-claim">
                  The proposed method is {b.headline}.
                </p>
                <p className="note">{b.versus_centralized}.</p>
                <p className="note">{b.attacker_fraction.charAt(0).toUpperCase()
                  + b.attacker_fraction.slice(1)}.</p>
              </Card>

              <Card title="The four evaluated methods" className="final-sub">
                <table>
                  <thead><tr><th>Method</th><th>Family</th><th>Aggregation rule</th></tr></thead>
                  <tbody>
                    {['centralized', 'fedavg', 'fedavg_trust', 'proposed'].map(m => (
                      <tr key={m}>
                        <td>{d.methods[m].label}</td>
                        <td>
                          <Tag kind={d.methods[m].family === 'proposed' ? 'ok' : 'dim'}>
                            {d.methods[m].family.replace(/_/g, ' ')}
                          </Tag>
                        </td>
                        <td className="mono note">{d.methods[m].rule}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Card>

              <Card title="Finalized architecture" className="final-sub">
                <PipelineFlow architecture={p.architecture} />
                <table style={{ marginTop: '.6rem' }}>
                  <tbody>
                    {Object.entries(p.architecture).map(([k, v]) => (
                      <tr key={k}><td className="lbl">{k}</td><td className="note">{v}</td></tr>
                    ))}
                  </tbody>
                </table>
              </Card>

              <EvidenceSource data={d} parts={['provenance', 'protocol', 'design']} />
            </>
          )
        }}
      </Panel>
    </>
  )
}
