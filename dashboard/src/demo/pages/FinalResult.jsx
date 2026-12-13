// Final Result: the one screen that answers "what did the system conclude".
//
// Two different conclusions are kept apart here, because conflating them is the easiest way to misread
// this page:
//
//   * the DETECTOR DECISION per client, which the pipeline reached from trust, the client graph and the
//     GNN -- reported in `final.genuine` / `final.suspicious` / `final.fdia_attacker`; and
//   * the READING ASSESSMENT, which judges the entered voltage against the nominal bands the way a meter
//     would, and takes no part in the pipeline.
//
// The decision classes and their thresholds are the frozen pipeline's; nothing is defined here.
import React from 'react'
import { Link } from 'react-router-dom'
import { Panel, Table, Tag } from '../../lib/ui.jsx'
import { useApi } from '../../lib/api.js'
import { NeedsRun, idToLabel, useDemo } from '../../lib/DemoContext.jsx'

const num = (v, d = 4) => (v == null ? <span className="na">—</span> : v.toFixed(d))

/** The detector's class for a client, in the run's own vocabulary, minus the stale "(excluded)". */
function Decision({ status, vocabulary }) {
  if (!status) return <span className="na">—</span>
  const label = ((vocabulary || {})[status] || status).replace(/\s*\(excluded\)\s*/i, '')
  const kind = status === 'fdia_attacker' ? 'mal' : status === 'suspicious' ? 'warn' : 'ok'
  return <Tag kind={kind}>{label.toUpperCase()}</Tag>
}

export default function FinalResult() {
  const d = useDemo()
  const led = useApi(d.result ? `/api/demo/runs/${d.token}/ledger` : null)
  const agg = useApi(d.result ? `/api/demo/runs/${d.token}/aggregation` : null)
  const r = d.result
  const final = r?.final
  const vocabulary = final?.status_vocabulary
  // Counts of the DETECTOR's classes, as the pipeline reported them. A class the run did not use is
  // not given a headline tile: an empty class is reported by its absence here and, per client, in the
  // decision column below. The underlying `final.genuine` / `final.suspicious` / `final.fdia_attacker`
  // are read as the pipeline produced them and nothing is recomputed or suppressed in the data.
  const counts = [
    ['genuine', final?.genuine?.length],
    ['suspicious', final?.suspicious?.length],
    ['fdia_attacker', final?.fdia_attacker?.length],
  ].filter(([, n]) => n == null || n > 0)

  return (
    <NeedsRun what="The final result">
      <div className="card">
        <div className="hd"><b>Federated learning completed</b></div>
        <div className="grid g5">
          <div><div className="lbl">Participating clients</div><div className="kpi">{r?.num_clients}</div></div>
          <div><div className="lbl">Training rounds</div><div className="kpi">{r?.rounds}</div></div>
          {counts.map(([key, n]) => (
            <div key={key}>
              <div className="lbl">
                {((vocabulary || {})[key] || key).replace(/\s*\(excluded\)\s*/i, '')}
              </div>
              <div className="kpi">{n ?? <span className="na">—</span>}</div>
            </div>
          ))}
        </div>
        <p className="note" style={{ marginTop: '.5rem' }}>
          These are the <b>detector&rsquo;s</b> classes for this run, reached from trust, the client
          graph and the detection model. Every participating client contributed to the global model; a
          class is not a removal. A class no client fell into this run is not shown; the decision column
          below reports every client&rsquo;s own class either way.
        </p>
        <div className="row" style={{ marginTop: '.8rem' }}>
          <span className="chip"><b>global model</b>updated</span>
          {led.data?.verification && (led.data.verification.valid
            ? <Tag kind="ok">Ledger integrity: VALID</Tag>
            : <Tag kind="bad">Ledger integrity: TAMPERED — {(led.data.verification.status || []).join(', ')}</Tag>)}
          {r?.final.fallback_rounds > 0 &&
            <span className="chip"><b>fallback rounds</b>{r.final.fallback_rounds}</span>}
        </div>
      </div>

      <Panel state={agg} title="Final client decisions" what="the decisions" className="panel-gap">
        {data => (<>
        <Table cols={['Client', 'Voltage entered', 'P(malicious)',
                      'Contribution α', 'Reading assessment']}
               rows={data.clients}
               render={c => (<>
                 <td><b>{idToLabel(c.client_id)}</b></td>
                 <td style={{ textAlign: 'right' }}>
                   {c.voltage == null ? <span className="note">own records</span> : c.voltage}</td>
                 <td style={{ textAlign: 'right' }}>{num(c.p_malicious)}</td>
                 <td style={{ textAlign: 'right' }}>{num(c.alpha_k)}</td>
                 <td>{c.measurement_assessment
                   ? <Tag kind={c.measurement_assessment === 'trusted' ? 'ok'
                     : c.measurement_assessment === 'suspicious' ? 'warn' : 'mal'}>
                       {c.measurement_label}</Tag>
                   : <span className="na">no voltage entered</span>}</td>
               </>)} />
        <p className="note">
          <b>The detector&rsquo;s decision</b> is the pipeline&rsquo;s conclusion, reported in the
          class counts above. It follows where a client&rsquo;s P(malicious) sits relative to the
          thresholds selected on the validation split
          and stored with the detection model: above the upper threshold the client is called malicious,
          between the two it is called suspicious, and below the lower one it is called trusted. No
          threshold is defined on this page.
        </p>
        <p className="note">
          <b>Reading assessment</b> is the entered voltage judged against the nominal bands. It is a
          separate statement about the measurement, not about the client, and it takes no part in the
          detection pipeline. The two can legitimately disagree.
        </p>
        <p className="note">
          <b>Contribution</b> shows that a class is not an exclusion: every participating client has a
          non-zero share unless its own score rounds to nothing, and the shares sum to one. The
          federated training, trust scoring, client graph, detection and aggregation all ran over
          {' '}{r?.rounds} rounds and are recorded in the ledger.
        </p>
        </>)}
      </Panel>

      <div className="card panel-gap">
        <div className="row">
          <Link to="/input"><button className="primary">Run another demonstration</button></Link>
          <a href="/final.html"><button>Research evaluation →</button></a>
        </div>
        <p className="note">
          The research evaluation reports the frozen multi-configuration experiment on this
          architecture. This demonstration is a single live run and is not part of it.
        </p>
      </div>
    </NeedsRun>
  )
}
