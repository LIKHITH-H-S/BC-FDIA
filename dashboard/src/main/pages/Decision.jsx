import React, { useEffect, useState } from 'react'
import { useApi } from '../../lib/api.js'
import { ContextBar, useRun } from '../../lib/RunContext.jsx'
import { BarChart, Card, Flow, Hash, Panel, Table, Tag, Val } from '../../lib/ui.jsx'

const ORDER = [
  { stage: 1, name: 'score', hint: 'trust · coordination · GNN' },
  { stage: 2, name: 'decision', hint: 'exclusion set S' },
  { stage: 3, name: 'aggregation', hint: 'weights, then W(r)' },
]

export default function Decision() {
  const { base, ctx } = useRun()
  const agg = useApi(base ? `${base}/aggregation` : null)
  const [round, setRound] = useState(1)
  useEffect(() => { setRound(1) }, [base])
  return (
    <>
      <ContextBar round={round} />
      <Panel state={agg} title="Decision and aggregation"
             src="results/p5/runs/<set>/<run_id>/rounds.json" what="aggregation">
        {d => {
          const rd = d.rounds.find(r => r.round === round) ?? d.rounds[0]
          const isRuleC = d.rule_name === 'rule C'
          return (
            <>
              <Flow stages={ORDER} />
              <div className="note" style={{ margin: '.4rem 0 .7rem' }}>{d.ordering}</div>

              <Card title={`Aggregation rule — ${ctx.method} (${d.rule_name})`}>
                <pre className="mono" style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{d.rule}</pre>
                {isRuleC && (
                  <div className="note" style={{ marginTop: '.4rem' }}>
                    weight = eligible × n_effective × T_mem × (1 − p_malicious), then normalised over the eligible
                    clients. n_effective caps a self-reported n_k at twice the round median. If every client is
                    excluded, the previous global model is kept unchanged.
                  </div>
                )}
                {!isRuleC && (
                  <div className="note" style={{ marginTop: '.4rem' }}>
                    {ctx.method} is the baseline rule from the report: it has no exclusion step and no GNN term, so
                    the columns for those are shown as not applicable below.
                  </div>
                )}
              </Card>

              <div className="row" style={{ margin: '.7rem 0' }}>
                <span className="lbl">round</span>
                <input type="range" min="1" max={d.rounds.length} value={round}
                       onChange={e => setRound(Number(e.target.value))} style={{ width: 300 }} />
                <span className="chip"><b>round</b>{round}</span>
                <span className="chip"><b>global before</b><Hash value={rd.global_sha256_before} /></span>
                <span className="chip"><b>global after</b><Hash value={rd.global_sha256_after} /></span>
                {rd.fallback_previous_model && <Tag kind="warn">fallback: previous model kept</Tag>}
              </div>

              <Card title={`Per-client decision and weight — round ${round}`}>
                <Table cols={['client', 'n_k', 'n_effective', 'trust', 'p_malicious', 'excluded?',
                              'exclusion reason', 'a_k', 'normalised weight', 'status']}
                       rows={rd.clients}
                       render={c => (<>
                         <td>{c.client_id}</td><td>{c.n_k}</td><td><Val value={c.n_effective} digits={1} /></td>
                         <td><Val value={c.trust} /></td><td><Val value={c.p_malicious} /></td>
                         <td>{c.excluded ? <Tag kind="bad">yes</Tag> : <Tag kind="ok">no</Tag>}</td>
                         <td>{c.exclusion_reasons.join(', ') || '—'}</td>
                         <td><Val value={c.a_k} digits={2} /></td>
                         <td><Val value={c.weight} digits={4} /></td>
                         <td><Tag kind={c.status === 'fdia_attacker' ? 'bad' : c.status === 'suspicious' ? 'warn' : 'ok'}>
                           {c.status}</Tag></td></>)} />
              </Card>

              <div className="grid g2" style={{ marginTop: '.9rem' }}>
                <Card title={`Normalised contribution to the aggregate — round ${round}`}>
                  <BarChart yLabel="weight" h={220}
                            groups={rd.clients.map(c => ({
                              label: c.client_id,
                              values: [{ name: 'weight', value: c.weight, color: c.excluded ? '#e46a6a' : '#6aa9ff' }],
                            }))} legend={false} />
                  <div className="note">Red bars are excluded clients (weight exactly 0).</div>
                </Card>
                <Card title="Excluded clients per round">
                  <BarChart yLabel="excluded" h={220}
                            groups={d.rounds.map(r => ({
                              label: String(r.round),
                              values: [{ name: 'excluded', value: r.clients.filter(c => c.excluded).length }],
                            }))} legend={false} />
                </Card>
              </div>
            </>
          )
        }}
      </Panel>
    </>
  )
}
