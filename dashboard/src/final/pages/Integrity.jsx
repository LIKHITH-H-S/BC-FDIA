// Page 8 — ledger and integrity evidence, with the boundary stated first.
//
// The frozen matrix runs build no chain. Saying so plainly is the whole point of this page: a reader must
// not leave it believing that each of the 312 configurations carries a blockchain record. The live
// demonstration and the historical scale evidence are shown as what they are, each in its own panel, and
// neither is presented as a stored result of the frozen experiment.
import React from 'react'
import { Card, Panel, Tag } from '../../lib/ui.jsx'
import { useFinalEvidence, unavailableFor } from '../lib/source.js'
import Unavailable from '../components/Unavailable.jsx'
import EvidenceSource from './EvidenceSource.jsx'

export default function Integrity() {
  const state = useFinalEvidence()
  return (
    <Panel state={state} title="Ledger and integrity evidence" what="the integrity evidence">
      {d => {
        const i = d.integrity
        return (
          <>
            <div className="final-banner">
              All {d.provenance.configurations} configurations of the frozen experiment record{' '}
              <span className="mono">ledger: null</span>. The final 312-run matrix holds no blockchain
              records. Runs carrying a ledger: <b>{i.runs_with_a_ledger}</b>.
            </div>

            <Card title="Frozen P17 research evaluation" className="final-sub">
              <div className="row">
                <Tag kind="dim">no ledger</Tag>
                <span className="note">architecture: final · stored research result</span>
              </div>
              <p className="note">{i.matrix_ledger_note}.</p>
              <p className="note">{i.statement}</p>
              <Unavailable entry={unavailableFor(d, 'Blockchain ledger over the final')} />
            </Card>

            <Card title="Final-architecture live demonstration" className="final-sub">
              <div className="row">
                <Tag kind="ok">final architecture</Tag>
                <Tag kind="dim">live, not stored</Tag>
              </div>
              <p className="note">
                The hash-linked audit ledger and its tamper demonstration run on the finalized
                architecture, built live for the run an examiner starts. {i.live_demonstration.note}.
              </p>
              <p className="note">
                <b>stored_as_research_result: {String(i.live_demonstration.stored_as_research_result)}</b>
                {' '}— a demonstration run is held in memory, is never written under the results tree,
                never receives a research run identifier and never enters any evaluation response. It
                is not a result of the frozen experiment.
              </p>
              <p className="note">
                Where to see it: {i.live_demonstration.where}.{' '}
                <a href="/main.html">Open the demonstration flow →</a>
              </p>
            </Card>

            <Card title="Historical scale evidence" className="final-sub">
              <div className="row">
                <Tag kind="bad">superseded architecture</Tag>
                <span className="note">{i.historical_scale_evidence.architecture}</span>
              </div>
              <p className="note">{i.historical_scale_evidence.note}.</p>
              <p className="note">
                Where to see it: {i.historical_scale_evidence.where}.{' '}
                <a href="/main.html">Open the historical stored-run views →</a>
              </p>
              <p className="note">
                Nothing in that panel supports a claim about the final experiment. It is retained
                because the hash-linking design itself is independent of which runs it chains.
              </p>
            </Card>

            <Card title="What integrity evidence this experiment does and does not contain"
              className="final-caution">
              <p className="note">
                The frozen experiment establishes the four-method comparison. It does not establish a
                tamper-evidence property, because no chain was built during it. Those are separate
                exercises and this dashboard keeps them separate.
              </p>
              <p className="note">{d.claim_boundaries.ledger}.</p>
            </Card>

            <Card title="All evidence the frozen experiment does not contain" className="final-sub">
              <p className="note">
                Listed in full so that nothing on this surface has to be guessed at. None of these is
                substituted with a zero, an approximation, a reconstructed figure or a value from the
                superseded experiment.
              </p>
              {d.unavailable.map(u => <Unavailable key={u.item} entry={u} />)}
            </Card>

            <EvidenceSource data={d} parts={['integrity', 'unavailable']} />
          </>
        )
      }}
    </Panel>
  )
}
