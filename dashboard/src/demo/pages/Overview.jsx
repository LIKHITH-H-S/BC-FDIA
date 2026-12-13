// Overview: what the system does, as a pipeline an examiner can read in half a minute.
// The stages come from /api/demo/config; the status of each stage comes from the current demonstration run.
import React from 'react'
import { Link } from 'react-router-dom'
import { Panel } from '../../lib/ui.jsx'
import { useDemo } from '../../lib/DemoContext.jsx'

// Which pipeline stages are complete, given how far the demonstration has got. Pure UI state.
function reached(stageKey, { result, running, measurements, numClients }) {
  const entered = Object.keys(measurements || {}).length > 0
  if (stageKey === 'input') return entered || !!result
  if (!result) return false
  if (stageKey === 'ledger' || stageKey === 'result') return true
  return !!result && !running
}

export default function Overview() {
  const d = useDemo()
  const r = d.result

  return (
    <>
      <div className="card">
        <div className="hd"><b>Smart grid FDIA detection</b></div>
        <p>
          A number of smart-grid clients provide measurements. The system evaluates their trust, constructs
          the client graph, uses the GNN to detect suspicious or malicious clients, reduces their influence
          during federated aggregation, and records the process in a tamper-evident ledger.
        </p>
        <div className="row">
          <Link to="/input"><button className="primary">Start a demonstration →</button></Link>
          {r && <Link to="/result"><button>See the final result</button></Link>}
        </div>
      </div>

      <Panel state={d.config} title="Processing pipeline" what="the pipeline">
        {cfg => (<>
        <div className="pipeline">
          {(cfg.stages || []).map((s, i) => {
            const done = reached(s.key, d)
            return (
              <div key={s.key} className={'pstep' + (done ? ' done' : '')}>
                <div className="pnum">{i + 1}{done ? ' ✓' : ''}</div>
                <div className="ptitle">{s.title}</div>
                <div className="ptext">{s.text}</div>
              </div>
            )
          })}
        </div>
        {!r && <p className="note" style={{ marginTop: '.7rem' }}>
          Stages tick off as the run proceeds; the figures appear on the stage pages once it has finished.
        </p>}
        </>)}
      </Panel>

      {r && (
        <div className="grid g4" style={{ marginTop: '.9rem' }}>
          <div className="card">
            <div className="lbl">Participating clients</div>
            <div className="kpi">{r.num_clients}</div>
          </div>
          <div className="card">
            <div className="lbl">Training rounds</div>
            <div className="kpi">{r.rounds}</div>
          </div>
          <div className="card">
            <div className="lbl">Readings within nominal bands</div>
            <div className="kpi">{r.measurement_summary.trusted.length}</div>
            <div className="note">reading assessment, not a detector decision</div>
          </div>
          <div className="card">
            <div className="lbl">Readings outside nominal bands</div>
            <div className="kpi">
              {r.measurement_summary.suspicious.length + r.measurement_summary.malicious.length}</div>
            <div className="note">see the final result for the detector&rsquo;s own classes</div>
          </div>
        </div>
      )}

    </>
  )
}
