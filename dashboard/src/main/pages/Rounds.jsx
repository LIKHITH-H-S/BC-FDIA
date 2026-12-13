import React, { useEffect, useState } from 'react'
import { useApi } from '../../lib/api.js'
import { ContextBar, useRun } from '../../lib/RunContext.jsx'
import { Card, Hash, Panel, Table, Tag, Val } from '../../lib/ui.jsx'
import { LineChart } from '../../lib/ui.jsx'

export default function Rounds() {
  const { base, ctx } = useRun()
  const [round, setRound] = useState(null)
  const [client, setClient] = useState(null)
  const rounds = useApi(base ? `${base}/rounds` : null)
  const detail = useApi(base && round ? `${base}/rounds/${round}` : null)
  const hist = useApi(base && client ? `${base}/clients/${client}` : null)
  useEffect(() => { setRound(null); setClient(null) }, [base])
  return (
    <>
      <ContextBar round={round} />
      <Panel state={rounds} title="Rounds" src="results/p5/runs/<set>/<run_id>/rounds.json"
             what="round list">
        {d => (
          <Table maxHeight="40vh"
                 cols={['round', 'global before', 'global after', 'eligible', 'excluded', 'dense groups',
                        'coordinated', 'fallback', 'ledger block']}
                 rows={d.rounds} selected={r => r.round === round} onSelect={r => setRound(r.round)}
                 render={r => (<>
                   <td>{r.round}</td>
                   <td><Hash value={r.global_sha256_before} /></td>
                   <td><Hash value={r.global_sha256_after} /></td>
                   <td>{r.eligible.length}</td>
                   <td>{r.excluded.length ? <Tag kind="bad">{r.excluded.join(', ')}</Tag> : '—'}</td>
                   <td>{r.dense_groups}</td>
                   <td>{r.coordinated_groups ? <Tag kind="bad">{r.coordinated_groups}</Tag> : 0}</td>
                   <td>{r.fallback_previous_model ? <Tag kind="warn">yes</Tag> : 'no'}</td>
                   <td>{r.ledger_block_hash ? <Hash value={r.ledger_block_hash} /> : <span className="na">n/a</span>}</td>
                 </>)} />
        )}
      </Panel>

      {round && (
        <div style={{ marginTop: '.9rem' }}>
          <Panel state={detail} title={`Round ${round} — per-client record`} what="round">
            {d => (
              <Table cols={['client', 'n_k', 'trust', 'T_mem', 'z', 'p_malicious', 'coordinated', 'excluded',
                            'reasons', 'weight', 'update sha256']}
                     rows={d.round.clients} selected={c => c.client_id === client}
                     onSelect={c => setClient(c.client_id)}
                     render={c => (<>
                       <td>{c.client_id}</td><td>{c.n_k}</td><td><Val value={c.trust} /></td>
                       <td><Val value={c.T_mem} /></td><td><Val value={c.z} /></td>
                       <td><Val value={c.p_malicious} /></td>
                       <td>{c.coordination?.coordinated ? <Tag kind="bad">yes</Tag> : 'no'}</td>
                       <td>{c.excluded ? <Tag kind="bad">yes</Tag> : 'no'}</td>
                       <td>{c.exclusion_reasons.join(', ') || '—'}</td>
                       <td><Val value={c.weight} digits={4} /></td>
                       <td><Hash value={c.update_sha256} /></td></>)} />
            )}
          </Panel>
        </div>
      )}

      {client && (
        <div style={{ marginTop: '.9rem' }}>
          <Panel state={hist} title={`Client ${client} — round history`} what="client history"
                 right={<button onClick={() => setClient(null)}>clear</button>}>
            {d => (
              <>
                <LineChart yDomain={[0, 1]} xLabel="round" yLabel="value"
                           series={[
                             { name: ctx?.method_spec?.signal === 'T_cur' ? 'T_cur' : 'T_mem',
                               points: d.history.map(h => ({ x: h.round, y: h.trust, mark: h.excluded })) },
                             ...(d.history.some(h => h.p_malicious !== null)
                               ? [{ name: 'p_malicious', points: d.history.map(h => ({ x: h.round, y: h.p_malicious })) }]
                               : []),
                           ]} />
                <Table cols={['round', 'trust', 'p_malicious', 'status', 'excluded', 'reasons', 'weight']}
                       rows={d.history} maxHeight="40vh"
                       render={h => (<>
                         <td>{h.round}</td><td><Val value={h.trust} /></td><td><Val value={h.p_malicious} /></td>
                         <td>{h.status}</td><td>{h.excluded ? 'yes' : 'no'}</td>
                         <td>{h.exclusion_reasons.join(', ') || '—'}</td>
                         <td><Val value={h.weight} digits={4} /></td></>)} />
              </>
            )}
          </Panel>
        </div>
      )}
    </>
  )
}
