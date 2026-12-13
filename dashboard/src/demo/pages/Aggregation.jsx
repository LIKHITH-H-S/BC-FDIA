// Aggregation: how each client's update is weighted into the global model.
//
// The finalized rule is S_k = T_k (1 - P_k) and alpha_k = S_k / sum_j S_j. It has no hard exclusion, no
// weight cap and no data-size weighting, so this page shows a pipeline of values rather than an
// admit/reject verdict. Every number comes from the run's own aggregation payload.
//
// Three explanatory paragraphs -- the rule restatement, the no-exclusion note and the epsilon fallback
// note -- were removed from the view on request (UI, 2026-11-29). The rule, the epsilon fallback and
// every value they described are unchanged in the pipeline and still served by
// /api/demo/runs/<token>/aggregation; the page simply no longer prints them.
import React from 'react'
import { Panel, Table, Tag } from '../../lib/ui.jsx'
import { useApi } from '../../lib/api.js'
import { NeedsRun, idToLabel, useDemo } from '../../lib/DemoContext.jsx'

const num = (v, d = 4) => (v == null ? <span className="na">—</span> : v.toFixed(d))

/** Weight bar: width is each client's share of the aggregation, straight from the API. */
function Share({ clients }) {
  const total = clients.reduce((s, c) => s + (c.weight || 0), 0)
  if (!total) return <p className="na">No client carried any weight in this round.</p>
  return (
    <div className="share">
      {clients.map(c => {
        const pct = ((c.weight || 0) / total) * 100
        if (pct <= 0) return null
        const kind = c.status === 'genuine' ? 'ok' : c.status === 'fdia_attacker' ? 'mal' : 'warn'
        return (
          <div key={c.client_id} className={'seg ' + kind} style={{ width: pct + '%' }}
               title={`${idToLabel(c.client_id)} ${(pct).toFixed(1)}%`}>
            <span>{idToLabel(c.client_id)}</span>
          </div>
        )
      })}
    </div>
  )
}

export default function Aggregation() {
  const d = useDemo()
  const agg = useApi(d.result ? `/api/demo/runs/${d.token}/aggregation` : null)
  const rows = agg.data?.clients || []

  return (
    <NeedsRun what="Aggregation">
      <Panel state={agg} title="Trust-aware aggregation" what="the weight table">
        {data => (<>
        <div className="flow" style={{ marginBottom: '.8rem' }}>
          {['Client update', 'Trust T', 'P(malicious)', 'S = T(1−P)', 'Normalised α',
            'Contribution to global model'].map((s, i) => (
              <React.Fragment key={s}>
                {i > 0 && <div className="arrow">→</div>}
                <div className="step"><div className="n">{i + 1}</div>{s}</div>
              </React.Fragment>
            ))}
        </div>

        <Table cols={['Client', 'Voltage entered', 'Trust T', 'P(malicious)', 'S = T(1−P)',
                      'Contribution α', 'Share of update']}
               rows={rows}
               render={c => {
                 const total = rows.reduce((s, x) => s + (x.weight || 0), 0)
                 const pct = total ? ((c.weight || 0) / total) * 100 : null
                 return (<>
                   <td>{idToLabel(c.client_id)}</td>
                   <td style={{ textAlign: 'right' }}>
                     {c.voltage == null ? <span className="note">—</span> : c.voltage}</td>
                   <td style={{ textAlign: 'right' }}>{num(c.trust)}</td>
                   <td style={{ textAlign: 'right' }}>{num(c.p_malicious)}</td>
                   <td style={{ textAlign: 'right' }}>{num(c.S_k)}</td>
                   <td style={{ textAlign: 'right' }}><b>{num(c.alpha_k)}</b></td>
                   <td style={{ textAlign: 'right' }}>
                     {pct == null ? <span className="na">—</span> : pct.toFixed(1) + '%'}</td>
                 </>)
               }} />

        <div style={{ marginTop: '.8rem' }}>
          <div className="lbl">Share of the global model update</div>
          <Share clients={rows} />
        </div>

        <div className="row" style={{ marginTop: '.7rem' }}>
          <span className="chip"><b>round</b>{data.round}</span>
          <span className="chip"><b>participating clients</b>{rows.length}</span>
          <span className="chip"><b>clients with non-zero contribution</b>
            {rows.filter(c => (c.alpha_k || 0) > 0).length}</span>
          {data.fallback_previous_model && <Tag kind="warn">previous model kept</Tag>}
        </div>

        <p style={{ marginTop: '.8rem' }}>
          <b>A client the detector considers more likely to be malicious receives a proportionally
          smaller share of the global model update.</b> It is not removed.
        </p>

        </>)}
      </Panel>
    </NeedsRun>
  )
}
