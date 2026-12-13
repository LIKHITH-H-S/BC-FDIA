import React, { useEffect, useState } from 'react'
import { useApi } from '../../lib/api.js'
import { ContextBar, useRun } from '../../lib/RunContext.jsx'
import { Card, LineChart, Missing, Panel, Table, Tag, Val } from '../../lib/ui.jsx'

export default function Coordination() {
  const { base, ctx } = useRun()
  const co = useApi(base ? `${base}/coordination` : null)
  const [round, setRound] = useState(1)
  useEffect(() => { setRound(1) }, [base])
  return (
    <>
      <ContextBar round={round} />
      <Panel state={co} title="Similarity graph and coordination detector"
             src="results/p5/runs/<set>/<run_id>/rounds.json" what="coordination">
        {d => {
          if (!d.detector_ran) {
            return <Missing what={`${ctx.method} does not run the coordination detector`} />
          }
          const rd = d.rounds.find(r => r.round === round) ?? d.rounds[0]
          const groups = rd?.groups ?? []
          const ind = Object.entries(rd?.indicators ?? {})
          return (
            <>
              <div className="row">
                <span className="chip"><b>κ</b>{d.parameters?.kappa}</span>
                <span className="chip"><b>group size rule</b>log base {d.parameters?.group_log_base}</span>
                <span className="chip"><b>W</b>{d.parameters?.persistence_window}</span>
                <span className="chip"><b>θ_ρ</b><Val value={d.thresholds?.theta_rho} digits={2} /></span>
                <span className="chip"><b>π</b><Val value={d.thresholds?.pi} digits={3} /></span>
                <Tag kind={d.used_for_exclusion ? 'ok' : 'dim'}>
                  {d.used_for_exclusion ? 'coordinated flag excludes' : 'observed only for this method'}</Tag>
              </div>

              <div style={{ marginTop: '.7rem' }}>
                {d.no_coordinated_group_detected
                  ? <div className="err" style={{ borderColor: '#6b5a2c', background: '#252013', color: 'var(--warn)' }}>
                      <strong>No coordinated group detected in this run.</strong>
                      <div className="note" style={{ marginTop: '.3rem', color: 'var(--warn)' }}>{d.finding}</div>
                    </div>
                  : <Tag kind="bad">{d.coordinated_groups_flagged} coordinated group-rounds flagged</Tag>}
              </div>

              <div className="row" style={{ marginTop: '.7rem' }}>
                <span className="lbl">round</span>
                <input type="range" min="1" max={d.rounds.length} value={round}
                       onChange={e => setRound(Number(e.target.value))} style={{ width: 280 }} />
                <span className="chip"><b>round</b>{round}</span>
                <span className="chip"><b>θ_sim this round</b><Val value={rd?.similarity_threshold} digits={4} /></span>
                <span className="chip"><b>dense candidate groups</b>{groups.length}</span>
              </div>

              <div className="grid g2" style={{ marginTop: '.7rem' }}>
                <Card title={`Client indicators — round ${round}`}>
                  <Table cols={['client', 'coord_1 group', 'coord_2 density', 'coord_3 persistence',
                                'coord_4 sync', 'gate', 'coordinated', 'group id']} rows={ind}
                         render={([c, v]) => (<>
                           <td>{c}</td>
                           {['coord_1', 'coord_2', 'coord_3', 'coord_4', 'gate', 'coordinated'].map(k => (
                             <td key={k}><Tag kind={v[k] ? 'ok' : 'dim'}>{v[k] ? 'yes' : 'no'}</Tag></td>))}
                           <td>{v.group_id ?? '—'}</td></>)} />
                </Card>
                <Card title={`Candidate dense groups — round ${round}`}>
                  {groups.length === 0 ? <Missing what="no candidate dense group in this round" />
                    : <Table cols={['group', 'members', 'size', 'density', 'persistence', 'member z std',
                                    'gate z', 'conditions met', 'coordinated']} rows={groups}
                             render={g => (<>
                               <td>{g.group_id}</td><td>{g.members.join(', ')}</td><td>{g.size}</td>
                               <td><Val value={g.density} /></td>
                               <td><Val value={g.persistence_fraction} digits={2} /></td>
                               <td><Val value={g.member_z_std} /></td>
                               <td><Val value={g.group_mean_z} digits={2} /></td>
                               <td>{g.conditions_met}/4</td>
                               <td><Tag kind={g.coordinated ? 'bad' : 'dim'}>{g.coordinated ? 'yes' : 'no'}</Tag></td>
                             </>)} />}
                </Card>
              </div>

              <Card title="Edges and dense groups per round" src="rounds.json">
                <LineChart xLabel="round" h={190}
                           series={[
                             { name: 'dense candidate groups', points: d.rounds.map(r => ({ x: r.round, y: r.groups.length })) },
                             { name: 'coordinated groups', points: d.rounds.map(r => ({ x: r.round, y: r.groups.filter(g => g.coordinated).length })) },
                           ]} marks={false} />
              </Card>

              {d.metrics && (
                <Card title="Coordination metrics for this run" src="metrics.json · coordination">
                  <Table cols={['quantity', 'value']} rows={[
                    ['candidate components', d.metrics.candidate_components],
                    ['dense groups', d.metrics.dense_groups],
                    ['coordinated groups flagged', d.metrics.coordinated_groups_flagged],
                    ['group precision', d.metrics.group_precision],
                    ['group recall', d.metrics.group_recall],
                    ['honest false-coordination rate', d.metrics.honest_false_coordination_rate],
                    ['rounds with any coordinated group', d.metrics.rounds_with_any_coordinated_group],
                  ].map(([k, v], i) => ({ key: i, k, v }))}
                         render={r => (<>
                           <td>{r.k}</td>
                           <td>{r.v === null || r.v === undefined ? <span className="na">n/a</span>
                             : typeof r.v === 'number' && !Number.isInteger(r.v) ? <Val value={r.v} /> : String(r.v)}</td>
                         </>)} />
                  <div className="note" style={{ marginTop: '.4rem' }}>
                    Detector inputs: {d.metrics.detector_inputs}. Evaluation labels: {d.metrics.evaluation_labels}.
                  </div>
                </Card>
              )}
            </>
          )
        }}
      </Panel>
    </>
  )
}
