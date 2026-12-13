// Client Input: the interactive page. The examiner sets the number of participating clients, types each
// client's measurements, and starts the run. Voltage is the primary field; the remaining model features are
// available behind a toggle. The normal operating range shown is the project's frozen nominal range.
import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Panel } from '../../lib/ui.jsx'
import { clientLabel, useDemo } from '../../lib/DemoContext.jsx'

export default function ClientInput() {
  const d = useDemo()
  const nav = useNavigate()
  const cfg = d.config.data
  const [showAll, setShowAll] = useState(false)
  const [busy, setBusy] = useState(false)

  const primary = cfg?.primary_feature
  const others = (cfg?.features || []).filter(f => f !== primary)

  const run = async () => {
    setBusy(true)
    const started = await d.start()
    setBusy(false)
    if (started) nav('/training')
  }

  const filled = Object.keys(d.measurements).length

  return (
    <Panel state={d.config} title="Client input" what="the input form">
      {() => (<>
      <div className="grid g2">
        <div>
          <div className="lbl">Number of participating clients</div>
          <div className="row">
            {(cfg?.calibration_available_for || []).map(k => (
              <button key={k} className={k === d.numClients ? 'primary' : ''}
                      onClick={() => d.setNumClients(k)} disabled={d.running}>{k}</button>
            ))}
          </div>
          <p className="note">
            The project calibrated its thresholds for these client counts, so the demonstration offers exactly
            these. A count without a stored calibration is refused rather than calibrated on the spot.
          </p>
        </div>
        <div>
          <div className="lbl">Training rounds</div>
          <div className="row">
            <input type="number" min={1} max={cfg?.max_rounds} value={d.rounds ?? ''}
                   onChange={e => d.setRounds(Number(e.target.value))} disabled={d.running}
                   style={{ width: '6rem' }} />
            <span className="note">up to {cfg?.max_rounds} (the configured number)</span>
          </div>
          <div className="lbl" style={{ marginTop: '.6rem' }}>Detection</div>
          <div className="row"><span className="note">
            trust scoring, client similarity graph, GNN detection, then trust-aware aggregation
          </span></div>
        </div>
      </div>

      <div className="row" style={{ margin: '.9rem 0 .4rem' }}>
        <b>Client measurements</b>
        <button onClick={() => setShowAll(v => !v)}>
          {showAll ? 'Show voltage only' : `Show all ${cfg?.features?.length} model features`}
        </button>
        <span className="note">
          A field left blank keeps that client's own dataset measurements for that feature.
        </span>
      </div>

      <div className="grid g2">
        {d.ids.map((cid, i) => (
          <div className="card" key={cid}>
            <div className="hd">
              <b>Client {clientLabel(i)}</b>
              <span className="src">{cid}</span>
            </div>
            {[primary, ...(showAll ? others : [])].filter(Boolean).map(f => {
              const v = d.measurements[cid]?.[f] ?? ''
              return (
                <div className="row frow" key={f}>
                  <label htmlFor={`${cid}-${f}`}>{f}</label>
                  <input id={`${cid}-${f}`} type="number" step="any" value={v} disabled={d.running}
                         onChange={e => d.setMeasurement(cid, f, e.target.value)}
                         aria-label={`${cid} ${f}`} />
                </div>
              )
            })}
          </div>
        ))}
      </div>

      <div className="row" style={{ marginTop: '.9rem' }}>
        <button className="primary" onClick={run} disabled={busy || d.running || !d.numClients}>
          {busy || d.running ? 'Running…' : 'Run trust analysis & federated training'}
        </button>
        {(filled > 0 || d.result) && <button onClick={() => { d.setMeasurements({}); d.reset() }}
                                             disabled={d.running}>Clear</button>}
        <span className="note">
          {filled
            ? `${filled} client${filled > 1 ? 's' : ''} with entered measurements`
            : 'no measurements entered yet — the run would use each client’s own dataset records'}
        </span>
      </div>
      {d.error && <div className="err" style={{ marginTop: '.6rem' }}>{String(d.error.message)}</div>}

      <p className="note" style={{ marginTop: '.9rem' }}>
        What you type becomes that client's own measurements for its local training. Nothing is assessed yet:
        run the flow and the results appear on the pages that follow.
      </p>
      </>)}
    </Panel>
  )
}
