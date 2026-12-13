// Page 6 — the finalized pipeline over the 30 rounds of one frozen configuration.
//
// Trust is drawn per client, never as a round-level trend, because it is computed from the client's own
// local voltage measurements and therefore does not change between rounds. A convergence line would be flat
// by construction and would suggest a dynamic signal that does not exist.
import React from 'react'
import { Card, Confusion, LineChart, Panel, Select, Table, Val } from '../../lib/ui.jsx'
import { useConfiguration, useFinalEvidence, unavailableFor } from '../lib/source.js'
import PipelineFlow from '../components/PipelineFlow.jsx'
import Unavailable from '../components/Unavailable.jsx'
import EvidenceSource from './EvidenceSource.jsx'

export default function Mechanism() {
  const evidence = useFinalEvidence()
  const [chosen, setChosen] = React.useState(null)
  const [round, setRound] = React.useState(null)
  const d = evidence.data
  const primary = (d?.configurations ?? []).filter(c => !c.degenerate_configuration)
  const selected = chosen ?? d?.representative_configuration ?? null
  const run = useConfiguration(selected)

  return (
    <>
      <Panel state={evidence} title="Mechanism — the finalized round pipeline" what="the pipeline">
        {ev => (
          <>
            <PipelineFlow architecture={ev.provenance.architecture} />
            <p className="note" style={{ marginTop: '.6rem' }}>
              One frozen configuration at a time, read from its stored artifact. Nothing on this page
              is recomputed.
            </p>
            <div className="row" style={{ marginTop: '.6rem' }}>
              <Select label="Configuration" value={selected} onChange={setChosen}
                options={primary.map(c => ({ value: c.experiment_id, label: c.experiment_id }))} />
            </div>
            <div className="note">
              {primary.length} primary configurations are selectable. The{' '}
              {ev.provenance.degenerate_configurations} attacker-majority configurations are not
              offered here; they are on the stress page.
            </div>
          </>
        )}
      </Panel>

      <Panel state={run} title="Stored per-round internals" what="this configuration's detail">
        {r => {
          const cr = r.proposed_detail.client_rounds ?? []
          const gr = r.proposed_detail.graph_rounds ?? []
          const rounds = cr.map(e => e.round)
          const sel = round ?? (rounds.length ? rounds[rounds.length - 1] : null)
          const entry = cr.find(e => e.round === sel)
          const graph = gr.find(e => e.round === sel)
          const attackers = new Set(r.attacker_ids ?? [])
          const valid = ['fedavg', 'fedavg_trust', 'proposed']
            .filter(m => r.methods[m]?.rounds?.length)
            .map(m => ({
              name: r.methods[m].label,
              points: r.methods[m].rounds.map(x => ({ x: x.round, y: x.validation.accuracy })),
            }))
          return (
            <>
              <div className="row">
                <span className="lbl">{r.experiment_id}</span>
                <span className="note">
                  {r.scenario} · K = {r.client_count} · {r.partition} · seed {r.seed} ·
                  {' '}{r.attacker_count} attacker{r.attacker_count === 1 ? '' : 's'}
                </span>
              </div>

              <Card title="Client trust T_k — a static per-client prior" className="final-sub">
                <p className="note">
                  {evidence.data?.claim_boundaries.trust}. Shown per client rather than as a trend:
                  across all 30 rounds of this configuration the value does not move, so a
                  convergence line would be flat by construction and would imply a round-level
                  signal that does not exist.
                </p>
                {entry ? (
                  <table>
                    <thead><tr><th>Client</th><th>T_k</th><th>role</th></tr></thead>
                    <tbody>
                      {[...entry.clients].sort((a, b) => a.client_id.localeCompare(b.client_id))
                        .map(c => (
                          <tr key={c.client_id}>
                            <td className="mono">{c.client_id}</td>
                            <td><Val value={c.T} digits={5} /></td>
                            <td className="note">
                              {attackers.has(c.client_id) ? 'attacker (ground truth)' : 'honest'}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                ) : <Unavailable item="per-client trust" reason="no stored client rounds" />}
                <p className="note">
                  The attacker column is ground truth, read after the run for comparison only. It
                  never enters a feature, the graph, a threshold or a weight.
                </p>
              </Card>

              <Card title="Round-by-round internals" className="final-sub"
                right={rounds.length > 0 && (
                  <Select label="Round" value={sel} onChange={v => setRound(Number(v))}
                    options={rounds.map(x => ({ value: x, label: `round ${x}` }))} />
                )}>
                {entry ? (
                  <Table
                    cols={[{ key: 'client_id', label: 'Client' }, { key: 'T', label: 'T_k' },
                      { key: 'p_malicious', label: 'P_k' }, { key: 'S_k', label: 'S_k' },
                      { key: 'alpha_k', label: 'α_k' }, { key: 'role', label: 'role' }]}
                    rows={[...entry.clients]
                      .sort((a, b) => a.client_id.localeCompare(b.client_id))
                      .map(c => ({ ...c, key: c.client_id }))}
                    render={row => (
                      <>
                        <td className="mono">{row.client_id}</td>
                        <td><Val value={row.T} digits={5} /></td>
                        <td><Val value={row.p_malicious} digits={5} /></td>
                        <td><Val value={row.S_k} digits={5} /></td>
                        <td><Val value={row.alpha_k} digits={5} /></td>
                        <td className="note">
                          {attackers.has(row.client_id) ? 'attacker (ground truth)' : 'honest'}
                        </td>
                      </>
                    )} />
                ) : <Unavailable item="per-round internals" reason="no stored client rounds" />}
                <p className="note">
                  S_k = T_k (1 − P_k) and α_k = S_k / Σ S_j hold exactly in every stored client-round
                  of this experiment. The weights on this page are the proposed method&rsquo;s.
                </p>
                <Unavailable entry={unavailableFor(evidence.data, 'Standard FedAvg')} />
                <Unavailable entry={unavailableFor(evidence.data, 'FedAvg + Trust')} />
              </Card>

              <Card title="Dynamic client graph" className="final-sub">
                {graph ? (
                  <>
                    <div className="grid g4">
                      <div><div className="lbl">Selected edges</div>
                        <div className="kpi">{graph.edges.length}</div></div>
                      <div><div className="lbl">top-K</div>
                        <div className="kpi">{graph.top_k}</div>
                        <div className="note">per source</div></div>
                      <div><div className="lbl">Eligibility</div>
                        <div className="kpi">{graph.min_similarity}</div>
                        <div className="note">inclusive lower bound</div></div>
                      <div><div className="lbl">Round</div>
                        <div className="kpi">{graph.round}</div></div>
                    </div>
                    <table style={{ marginTop: '.6rem' }}>
                      <thead><tr><th>Client</th><th>degree</th></tr></thead>
                      <tbody>
                        {Object.entries(graph.degree)
                          .sort((a, b) => a[0].localeCompare(b[0]))
                          .map(([cid, deg]) => (
                            <tr key={cid}><td className="mono">{cid}</td><td>{deg}</td></tr>
                          ))}
                      </tbody>
                    </table>
                    <table style={{ marginTop: '.6rem' }}>
                      <thead><tr><th>Source</th><th>Target</th><th>cosine weight</th></tr></thead>
                      <tbody>
                        {graph.edges.map(e => (
                          <tr key={`${e.source}-${e.target}`}>
                            <td className="mono">{e.source}</td>
                            <td className="mono">{e.target}</td>
                            <td><Val value={e.weight} digits={4} /></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </>
                ) : <Unavailable item="dynamic graph" reason="no stored graph rounds" />}
                <Unavailable entry={unavailableFor(evidence.data, 'similarity matrix')} />
              </Card>

              <Card title="GNN node features" className="final-sub">
                <p className="note">
                  The client-level model uses exactly three node features: client trust T_k, the
                  update norm ‖ΔW_k‖₂ and the recent rolling similarity. Trust is shown above, and
                  the graph weights above are the similarity the third feature summarises.
                </p>
                <Unavailable item="per-round per-client update norm and recent-similarity values"
                  reason={'the three node-feature values are not persisted per client per round; '
                    + "the model's output P_k is"} />
              </Card>

              <Card title="Validation across the 30 rounds" className="final-sub">
                <LineChart series={valid} xLabel="federated round" yLabel="validation accuracy" />
                <p className="note">
                  Measured on the 150-record validation split, never on the held-out test split.
                  {' '}{evidence.data?.claim_boundaries.convergence}.
                </p>
                <p className="note">
                  The centralized model is trained for {r.methods.centralized?.rounds?.length ?? 0}
                  {' '}epochs rather than federated rounds, so it is not on this axis.
                </p>
              </Card>

              <Card title="This configuration's client-level matrix" className="final-sub">
                <Confusion c={r.proposed_detail.gnn_client_level?.confusion}
                  labels={['attacker', 'honest']} />
                <p className="note">
                  Client-level attribution over {r.proposed_detail.gnn_client_level?.nodes}{' '}
                  client-rounds, stored for this configuration. Not a record-level FDIA metric, and
                  not averaged with any other configuration.
                </p>
              </Card>

              <EvidenceSource data={evidence.data}
                parts={['configurations', 'representative_configuration']} />
            </>
          )
        }}
      </Panel>
    </>
  )
}
