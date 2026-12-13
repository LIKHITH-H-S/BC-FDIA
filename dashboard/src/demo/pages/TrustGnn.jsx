// Trust & graph: the detection page, with the four stages of the finalized pipeline kept apart.
//
//   A. Trust T_k            from the client's own voltage records
//   B. Graph eligibility    from the rolling similarity of the client model updates
//   C. P(malicious)         the client-level GNN's output
//   D. Contribution         S_k = T_k (1 - P_k), then alpha_k = S_k / sum_j S_j
//
// These are four different things and the page never collapses them into one "eligibility" idea. In
// particular: graph eligibility is NOT derived from trust or from the entered voltage, and it is not a
// statement about whether a client is honest. Every value shown is read from the run's own payload.
import React, { useState } from 'react'
import { Panel, Table, Tag } from '../../lib/ui.jsx'
import { useApi } from '../../lib/api.js'
import { NeedsRun, idToLabel, useDemo } from '../../lib/DemoContext.jsx'

const num = (v, digits = 4) => (v == null ? <span className="na">—</span> : v.toFixed(digits))

/** The detector's own decision for a client, in the words the run's vocabulary supplies.
 *
 *  The stored vocabulary labels the top class "Malicious (excluded)", which was accurate under the
 *  earlier aggregation rule. The finalized rule excludes nobody, so the word is dropped here for
 *  display only; the class itself and the thresholds behind it are untouched.
 */
function Decision({ status, vocabulary }) {
  if (!status) return <span className="na">—</span>
  const raw = (vocabulary || {})[status] || status
  const label = raw.replace(/\s*\(excluded\)\s*/i, '')
  const kind = status === 'fdia_attacker' ? 'mal' : status === 'suspicious' ? 'warn' : 'ok'
  return <Tag kind={kind}>{label}</Tag>
}

/** How many graph relationships a client holds this round. Read from the graph, reported as a count.
 *
 *  Deliberately a plain number and not a status chip: a relationship count is an observation about the
 *  client's update, not a permission, a verdict or an admission to the aggregation.
 */
function GraphRelationship({ degree }) {
  if (degree == null) return <span className="na">—</span>
  return <span className="mono">{degree}</span>
}

/** The client graph, drawn from this run's own selected edges. No edge is added or removed here. */
function Graph({ graph, clients }) {
  if (!graph) return <p className="na">No client graph for this run.</p>
  const ids = graph.client_ids
  const size = 320, c = size / 2, rad = 124
  const pos = ids.map((id, i) => {
    const a = (2 * Math.PI * i) / ids.length - Math.PI / 2
    return { id, x: c + rad * Math.cos(a), y: c + rad * Math.sin(a) }
  })
  const at = Object.fromEntries(pos.map(p => [p.id, p]))
  // Node colour is the READING ASSESSMENT of the entered voltage, not a model verdict: the detector's
  // own decision has its own column in the table below. Edges are update similarity. The two are
  // different axes, and the legend and the notes say so, so an edge never reads as a shared class.
  const assessment = Object.fromEntries((clients || []).map(x => [x.client_id, x.measurement_assessment]))
  const degree = graph.degree || {}
  const fill = a => (a === 'trusted' ? 'var(--ok)' : a === 'malicious' ? 'var(--mal)'
    : a === 'suspicious' ? 'var(--warn)' : 'var(--dim)')

  return (
    <div>
      <svg viewBox={`0 0 ${size} ${size}`} width="100%" style={{ maxWidth: size }} role="img"
           aria-label="client update-similarity graph">
        {graph.edges.map((e, i) => (
          <line key={i} x1={at[e.source].x} y1={at[e.source].y} x2={at[e.target].x} y2={at[e.target].y}
                className="gedge" strokeWidth={2} />
        ))}
        {pos.map(p => (
          <g key={p.id}>
            <circle cx={p.x} cy={p.y} r={18} fill={fill(assessment[p.id])} className="gnode"
                    opacity={degree[p.id] > 0 ? 1 : undefined} />
            <text x={p.x} y={p.y + 4} textAnchor="middle" fontSize={11} fill="#0b0d11" fontWeight="700">
              {idToLabel(p.id)}
            </text>
          </g>
        ))}
      </svg>
      <div className="legend">
        <span>node colour — reading assessment:</span>
        <span><b style={{ color: 'var(--ok)' }}>●</b> Trusted</span>
        <span><b style={{ color: 'var(--warn)' }}>●</b> Suspicious</span>
        <span><b style={{ color: 'var(--mal)' }}>●</b> Malicious</span>
        <span>— edge: two clients whose model updates were sufficiently similar</span>
      </div>
      <div className="row" style={{ marginTop: '.4rem' }}>
        <span className="chip"><b>edges</b>{graph.edges.length}</span>
        <span className="chip"><b>minimum similarity</b>{graph.min_similarity}</span>
        <span className="chip"><b>top-K</b>{graph.top_k}</span>
        <span className="chip"><b>isolated</b>
          {Object.values(degree).filter(x => x === 0).length}</span>
        <span className="chip"><b>round</b>{graph.round}</span>
      </div>
      <p className="note">
        <b>An edge means the two clients&rsquo; model updates were similar enough</b> — the{' '}
        {graph.similarity_source?.replace(/_/g, ' ')} average cosine similarity of their updates is{' '}
        {graph.edge_comparison} {graph.min_similarity}, over rounds{' '}
        {(graph.rounds_averaged || []).join(', ')}. Each client keeps at most{' '}
        {graph.top_k_rule} of its highest-similarity eligible neighbours, and the graph is rebuilt every
        round.
      </p>
      <p className="note">
        This minimum similarity is the graph&rsquo;s <b>edge-creation threshold</b>.
        It is a separate quantity from the detection model&rsquo;s own probability
        threshold, which decides a client&rsquo;s class and is reported in the research evaluation.
      </p>
      <p className="note">
        An edge is <b>not</b> a statement that two clients share a security class. A link between a
        client the detector called malicious and one it called trusted is a legitimate observation about
        their updates, not an inconsistency. A client with no graph relationship is isolated this
        round; that is also not a verdict about it.
      </p>
    </div>
  )
}

/** The four stages for one client, in order, with the aggregation rule stated as the run reports it. */
function DecisionPath({ client, rule, degree, vocabulary }) {
  if (!client) return null
  return (
    <>
      <div className="dpath">
        <div className="card"><div className="lbl">A · Trust T</div>
          <div className="kpi sm">{num(client.trust)}</div>
          <div className="note">from this client&rsquo;s own voltage records</div></div>
        <div className="arrow">→</div>
        <div className="card"><div className="lbl">B · Graph relationships</div>
          <div className="kpi sm"><GraphRelationship degree={degree} /></div>
          <div className="note">from update similarity, not from trust</div></div>
        <div className="arrow">→</div>
        <div className="card"><div className="lbl">C · P(malicious)</div>
          <div className="kpi sm">{num(client.p_malicious)}</div>
          <div className="note">client-level GNN output</div></div>
        <div className="arrow">→</div>
        <div className="card"><div className="lbl">D · Contribution</div>
          <div className="kpi sm">{num(client.alpha_k)}</div>
          <div className="note">S = {num(client.S_k)} · &alpha; normalised</div></div>
      </div>
      <p className="note" style={{ marginTop: '.5rem' }}>
        Rule as this run reports it: <span className="mono">{rule || '—'}</span>. A low trust score does
        not remove a client: there is no hard exclusion, no weight cap and no data-size weighting, so a
        low-trust client still receives a proportionally smaller — but non-zero — share.
      </p>
      <p className="note">
        Decision for this client: <Decision status={client.status} vocabulary={vocabulary} />. The
        decision reports where P(malicious) sits relative to the stored thresholds; it does not remove
        the client from aggregation.
      </p>
    </>
  )
}

export default function TrustGnn() {
  const d = useDemo()
  const [tech, setTech] = useState(false)
  const [pick, setPick] = useState(null)
  const trust = useApi(d.result ? `/api/demo/runs/${d.token}/trust` : null)
  const gnn = useApi(d.result ? `/api/demo/runs/${d.token}/gnn` : null)
  const agg = useApi(d.result ? `/api/demo/runs/${d.token}/aggregation` : null)
  const degree = gnn.data?.graph?.degree || {}
  const vocabulary = trust.data?.status_vocabulary || gnn.data?.status_vocabulary

  return (
    <NeedsRun what="Trust & graph">
      <Panel state={trust} title="A. Trust — from each client's own voltage records" what="trust">
        {data => (<>
        <Table cols={['Client', 'Voltage entered', 'Reading assessment', 'Trust T']}
               rows={data.clients || []} selected={c => c.client_id === pick}
               onSelect={c => setPick(c.client_id)}
               render={c => {
                 const va = data.voltage_assessments?.[c.client_id]
                 return (<>
                   <td>{idToLabel(c.client_id)}</td>
                   <td style={{ textAlign: 'right' }}>{va?.entered
                     ? va.value : <span className="note">own records</span>}</td>
                   <td>{va?.entered
                     ? <Tag kind={va.assessment === 'trusted' ? 'ok'
                       : va.assessment === 'suspicious' ? 'warn' : 'mal'}
                       title={`${va.percent_of_nominal}% of nominal`}>{va.label}</Tag>
                     : <span className="na">—</span>}</td>
                   <td style={{ textAlign: 'right' }}>{num(c.trust)}</td>
                 </>)
               }} />
        <p className="note">
          <b>Trust</b> is the mean deviation of the client&rsquo;s own voltage records from the
          {' '}{data.voltage_reference?.nominal_voltage} V nominal reference, mapped so that a smaller
          deviation gives a higher score. A measurement entered on this page is written into that
          client&rsquo;s records, so it does shape the client&rsquo;s trust. Trust is computed once from
          those records and does not change between rounds.
        </p>
        <p className="note">
          <b>Reading assessment</b> is a separate judgement of the entered voltage against the nominal
          bands, the way a meter would judge it. It is not a model feature, not a graph input and not a
          detector decision.
        </p>
        </>)}
      </Panel>

      <div className="grid g2" style={{ marginTop: '.9rem' }}>
        <Panel state={gnn} title="B. Graph eligibility — from update similarity" what="the graph">
          {data => <Graph graph={data.graph} clients={data.clients || []} />}
        </Panel>

        <div className="card">
          <div className="hd"><b>What the graph is, and what it is not</b></div>
          <p>
            Every round, the pipeline measures how similar the participating clients&rsquo; model updates
            are, averages that similarity over a short window of recent rounds, and links each client to
            its most similar qualifying neighbours. The detection model then passes information along
            those links.
          </p>
          <p className="note">
            Graph eligibility is about <b>update similarity only</b>. It is not derived from trust, not
            derived from the entered voltage, and it is not a verdict on whether a client is honest. A
            client with no qualifying neighbour is <b>isolated</b> for that round.
          </p>
          <button onClick={() => setTech(v => !v)}>
            {tech ? 'Hide technical details' : 'Technical details'}
          </button>
          {tech && gnn.data && (
            <div style={{ marginTop: '.6rem' }}>
              <Table cols={['Property', 'Value']} rows={[
                ['Minimum eligible similarity (inclusive)', gnn.data.graph?.min_similarity],
                ['Similarity source', gnn.data.graph?.similarity_source],
                ['Rounds averaged', (gnn.data.graph?.rounds_averaged || []).join(', ')],
                ['Edge rule', gnn.data.graph?.threshold_rule],
                ['Neighbours kept per client', gnn.data.graph?.top_k_rule],
                ['Detection model', gnn.data.clients?.[0]?.gnn_variant],
                ['Model digest', String(gnn.data.gnn?.model_sha256 || '').slice(0, 16)],
              ]} render={r => <><td>{r[0]}</td><td className="mono">{String(r[1] ?? '—')}</td></>} />
              <p className="note">
                The detection model is an edge-weighted graph convolutional network over the client-level
                node features its variant names above. It runs every round, and its output is the
                P(malicious) column below.
              </p>
            </div>
          )}
        </div>
      </div>

      <Panel state={gnn} title="C and D. Detector output and aggregation contribution"
             what="the client table" className="panel-gap">
        {data => {
          const weights = Object.fromEntries((agg.data?.clients || []).map(x => [x.client_id, x]))
          return (<>
          <Table cols={['Client', 'Trust T', 'Graph relationship', 'P(malicious)', 'Decision',
                        'S = T(1−P)', 'Contribution α']}
                 rows={data.clients || []} selected={c => c.client_id === pick}
                 onSelect={c => setPick(c.client_id)}
                 render={c => {
                   const w = weights[c.client_id] || {}
                   return (<>
                     <td>{idToLabel(c.client_id)}</td>
                     <td style={{ textAlign: 'right' }}>{num(c.trust)}</td>
                     <td style={{ textAlign: 'right' }}>
                       <GraphRelationship degree={degree[c.client_id]} /></td>
                     <td style={{ textAlign: 'right' }}>{num(c.p_malicious)}</td>
                     <td><Decision status={c.status} vocabulary={data.status_vocabulary} /></td>
                     <td style={{ textAlign: 'right' }}>{num(w.S_k)}</td>
                     <td style={{ textAlign: 'right' }}>{num(w.alpha_k)}</td>
                   </>)
                 }} />
          <p className="note">
            Four different quantities, deliberately in four columns. <b>Trust</b> comes from voltage
            records. <b>Graph relationship</b> comes from update similarity. <b>P(malicious)</b> is the
            detection model&rsquo;s output, and <b>Contribution</b> is what the client actually gets in
            the global model. Graph relationship is reported as the number of relationships the client
            holds this round, so zero means isolated. A client can be isolated and still contribute; a
            client with a low trust score still contributes; and holding a graph relationship is not a
            statement that a client is honest.
          </p>
          <p className="note">Select a client to see the four stages in order.</p>
          </>)
        }}
      </Panel>

      {pick && agg.data && (
        <Panel state={agg} title={`Stages for ${idToLabel(pick)}`} what="the stages"
               className="panel-gap">
          {data => <DecisionPath client={data.clients.find(c => c.client_id === pick)}
                                 rule={data.rule} degree={degree[pick]} vocabulary={vocabulary} />}
        </Panel>
      )}
    </NeedsRun>
  )
}
