import React, { useEffect, useState } from 'react'
import { post, useApi } from '../../lib/api.js'
import { ContextBar, useRun } from '../../lib/RunContext.jsx'
import { ApiError, Card, Missing, Panel, Table, Tag, Val } from '../../lib/ui.jsx'

export default function WhatIf() {
  const { base, sel, ctx } = useRun()
  const [round, setRound] = useState(1)
  const agg = useApi(base ? `${base}/aggregation` : null)
  const [edits, setEdits] = useState({ p: {}, t: {}, excl: [], incl: [] })
  const [res, setRes] = useState({ state: 'idle' })
  useEffect(() => { setRound(1); setEdits({ p: {}, t: {}, excl: [], incl: [] }); setRes({ state: 'idle' }) }, [base])

  const run = async () => {
    setRes({ state: 'running' })
    try {
      setRes({
        state: 'done',
        data: await post('/api/whatif', {
          set: sel.set, run_id: sel.run_id, round,
          p_malicious: numMap(edits.p), trust: numMap(edits.t),
          force_excluded: edits.excl, force_included: edits.incl,
        }),
      })
    } catch (e) { setRes({ state: 'error', error: e }) }
  }
  const reset = () => { setEdits({ p: {}, t: {}, excl: [], incl: [] }); setRes({ state: 'idle' }) }

  return (
    <>
      <ContextBar round={round} />
      <div className="whatif">
        <div className="hd">Simulation / What-if — not an experimental result</div>
        <div className="note" style={{ color: 'var(--warn)' }}>
          This page recomputes aggregation weights for hypothetical inputs on request. It is kept apart from every
          evaluation KPI, it writes nothing, and it cannot change a P5 result, the P6 ledger or any stored metric.
        </div>
      </div>

      <div style={{ marginTop: '.9rem' }}>
        <Panel state={agg} title="Hypothetical inputs" what="round data">
          {d => {
            const rd = d.rounds.find(r => r.round === round) ?? d.rounds[0]
            return (
              <>
                <div className="row">
                  <span className="lbl">round</span>
                  <input type="range" min="1" max={d.rounds.length} value={round}
                         onChange={e => { setRound(Number(e.target.value)); setRes({ state: 'idle' }) }}
                         style={{ width: 280 }} />
                  <span className="chip"><b>round</b>{round}</span>
                  <span className="chip"><b>rule</b>{d.rule_name}</span>
                  <button className="primary" onClick={run} disabled={res.state === 'running'}>
                    {res.state === 'running' ? 'computing…' : 'Run what-if'}</button>
                  <button onClick={reset}>reset</button>
                </div>
                <Table cols={['client', 'stored trust', 'what-if trust', 'stored p_malicious', 'what-if p_malicious',
                              'force']}
                       rows={rd.clients}
                       render={c => (<>
                         <td>{c.client_id}</td>
                         <td><Val value={c.trust} /></td>
                         <td><input style={{ width: 90 }} placeholder="unchanged"
                                    value={edits.t[c.client_id] ?? ''}
                                    onChange={e => setEdits(s => ({ ...s, t: { ...s.t, [c.client_id]: e.target.value } }))} /></td>
                         <td><Val value={c.p_malicious} /></td>
                         <td><input style={{ width: 90 }} placeholder="unchanged"
                                    disabled={c.p_malicious === null}
                                    value={edits.p[c.client_id] ?? ''}
                                    onChange={e => setEdits(s => ({ ...s, p: { ...s.p, [c.client_id]: e.target.value } }))} /></td>
                         <td>
                           <button onClick={() => setEdits(s => ({
                             ...s, excl: toggle(s.excl, c.client_id), incl: s.incl.filter(x => x !== c.client_id) }))}
                                   style={{ borderColor: edits.excl.includes(c.client_id) ? 'var(--bad)' : undefined }}>
                             exclude</button>{' '}
                           <button onClick={() => setEdits(s => ({
                             ...s, incl: toggle(s.incl, c.client_id), excl: s.excl.filter(x => x !== c.client_id) }))}
                                   style={{ borderColor: edits.incl.includes(c.client_id) ? 'var(--ok)' : undefined }}>
                             include</button>
                         </td></>)} />
                <div className="note" style={{ marginTop: '.4rem' }}>
                  Editing p_malicious or trust re-evaluates only the threshold rules that use them
                  (GNN p_thr and T_min). The variance rule and the coordinated flag are carried over from the
                  stored run: the dashboard never recomputes a detector.
                </div>
              </>
            )
          }}
        </Panel>
      </div>

      {res.state === 'error' && <div style={{ marginTop: '.9rem' }}><ApiError error={res.error} /></div>}
      {res.state === 'done' && (
        <div className="whatif" style={{ marginTop: '.9rem' }}>
          <div className="hd">{res.data.label}</div>
          <div className="row" style={{ margin: '.4rem 0' }}>
            <span className="chip"><b>method</b>{res.data.method}</span>
            <span className="chip"><b>round</b>{res.data.round}</span>
            <span className="chip"><b>p_thr</b><Val value={res.data.thresholds_used?.p_thr} digits={4} /></span>
            <span className="chip"><b>T_min</b><Val value={res.data.thresholds_used?.T_min} digits={4} /></span>
            <span className="chip"><b>weight mass moved</b><Val value={res.data.total_weight_moved} digits={4} /></span>
            <Tag kind="dim">persisted: {String(res.data.persisted)}</Tag>
          </div>
          <Table cols={['client', 'stored weight', 'what-if weight', 'Δ weight', 'stored excluded',
                        'what-if excluded', 'what-if reasons']}
                 rows={res.data.clients}
                 render={c => (<>
                   <td>{c.client_id}{c.changed ? ' *' : ''}</td>
                   <td><Val value={c.stored.weight} digits={4} /></td>
                   <td><Val value={c.whatif.weight} digits={4} /></td>
                   <td><Val value={c.weight_delta} digits={4} /></td>
                   <td>{c.stored.excluded ? 'yes' : 'no'}</td>
                   <td>{c.whatif.excluded ? <Tag kind="bad">yes</Tag> : <Tag kind="ok">no</Tag>}</td>
                   <td>{c.whatif.exclusion_reasons.join(', ') || '—'}</td></>)} />
          <div className="note" style={{ marginTop: '.4rem', color: 'var(--warn)' }}>
            rule applied: {res.data.rule_applied} — {res.data.note}
          </div>
        </div>
      )}
    </>
  )
}

const toggle = (arr, v) => (arr.includes(v) ? arr.filter(x => x !== v) : [...arr, v])
function numMap(obj) {
  const out = {}
  for (const [k, v] of Object.entries(obj)) {
    if (v !== '' && v !== null && v !== undefined && Number.isFinite(Number(v))) out[k] = Number(v)
  }
  return out
}
