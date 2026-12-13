import React, { useState } from 'react'
import { useApi } from '../../lib/api.js'
import { ContextBar, useRun } from '../../lib/RunContext.jsx'
import { ApiError, Card, Flow, GroundTruthBox, Hash, Loading, Metric, Missing, Panel, Table, Tag, Val } from '../../lib/ui.jsx'
import { MISSING } from '../../lib/format.js'

const STAGES = [
  { stage: 1, name: 'Local training' }, { stage: 2, name: 'Trust' }, { stage: 3, name: 'Coordination' },
  { stage: 4, name: 'GNN' }, { stage: 5, name: 'Decision' }, { stage: 6, name: 'Aggregation' },
  { stage: 7, name: 'Blockchain ledger', hint: 'audit sink' },
]

export default function Overview() {
  const { base, detail, ctx } = useRun()
  const rounds = useApi(base ? `${base}/rounds` : null)
  const [showGt, setShowGt] = useState(false)
  const gt = useApi(showGt && base ? `${base}/ground_truth` : null)
  if (detail.loading) return <><ContextBar /><Loading what="run" /></>
  if (detail.error) return <><ContextBar /><ApiError error={detail.error} /></>
  const d = detail.data
  if (!d) return <><ContextBar /><Missing /></>
  const cl = d.metrics?.client_level
  const rl = d.metrics?.record_level
  const last = rounds.data?.rounds?.[rounds.data.rounds.length - 1]
  const spec = ctx?.method_spec ?? {}
  return (
    <>
      <ContextBar round={last?.round} />
      <div className="grid g2">
        <Card title="Experiment" src="results/p5/runs/<set>/<run_id>/meta.json">
          <div className="grid g3">
            <div><div className="lbl">method</div><div className="kpi sm">{ctx.method}</div></div>
            <div><div className="lbl">scenario</div><div className="kpi sm">{ctx.scenario}</div></div>
            <div><div className="lbl">clients K</div><div className="kpi sm">{ctx.K}</div></div>
            <div><div className="lbl">partition</div><div className="kpi sm">{ctx.partition === 'iid' ? 'IID' : 'non-IID'}</div></div>
            <div><div className="lbl">seed</div><div className="kpi sm">{ctx.seed}</div></div>
            <div><div className="lbl">rounds</div><div className="kpi sm">{ctx.rounds ?? MISSING}</div></div>
            <div><div className="lbl">reference</div><div className="kpi sm">{ctx.reference}</div></div>
            <div><div className="lbl">role</div><div className="kpi sm">{ctx.role}</div></div>
          </div>
          <div className="row" style={{ marginTop: '.6rem' }}>
            <Tag kind={spec.trust ? 'ok' : 'dim'}>trust {spec.trust ?? 'off'}</Tag>
            <Tag kind={spec.coordination ? 'ok' : 'dim'}>coordination {spec.coordination ? 'excludes' : 'off'}</Tag>
            <Tag kind={spec.gnn ? 'ok' : 'dim'}>GNN {spec.gnn ? (spec.gnn === 'M7' ? 'G7' : 'G8') : 'off'}</Tag>
            <span className="note">{ctx.aggregation}</span>
          </div>
        </Card>

        <Card title="Processing flow" src="fixed pipeline order">
          <Flow stages={STAGES} />
          <div className="note" style={{ marginTop: '.5rem' }}>
            One-way flow. Every update is scored before it can influence the aggregate of its own round, and the
            ledger only records finished rounds — it never feeds back into aggregation.
          </div>
        </Card>
      </div>

      <div className="grid g4" style={{ marginTop: '.9rem' }}>
        <Card title="Client-level detection" src="metrics.json · client_level.active_view">
          <Metric label="F1 (active view)" value={cl?.active_view?.f1} />
          <div className="grid g2" style={{ marginTop: '.4rem' }}>
            <Metric label="honest FPR" value={cl?.honest_fpr} />
            <Metric label="attacker exclusion" value={cl?.attacker_exclusion_rate} />
          </div>
        </Card>
        <Card title="Global model" src="metrics.json · record_level">
          <Metric label="record F1 (balanced test)" value={rl?.f1} />
          <div className="grid g2" style={{ marginTop: '.4rem' }}>
            <Metric label="ASR" value={rl?.attack_success_rate} />
            <Metric label="balanced acc." value={rl?.balanced_accuracy} />
          </div>
        </Card>
        <Card title="Aggregation" src="metrics.json · client_level">
          <Metric label="attacker weight share" value={cl?.attacker_weight_share} />
          <div className="grid g2" style={{ marginTop: '.4rem' }}>
            <div><div className="lbl">fallback rounds</div><div className="kpi sm">{cl?.fallback_rounds ?? '—'}</div></div>
            <div><div className="lbl">excluded (last round)</div>
              <div className="kpi sm">{last ? last.excluded.length : '—'}</div></div>
          </div>
        </Card>
        <Card title="Ledger" src="results/p6/.../ledger_summary.json">
          {d.ledger ? (
            <>
              <div className="lbl">verification</div>
              <div className="kpi sm">
                <Tag kind={d.ledger.verification.valid ? 'ok' : 'bad'}>
                  {d.ledger.verification.valid ? 'VALID' : 'INVALID'}
                </Tag>
              </div>
              <div className="grid g2" style={{ marginTop: '.4rem' }}>
                <div><div className="lbl">chain length</div><div className="kpi sm">{d.ledger.chain_length}</div></div>
                <div><div className="lbl">difficulty</div><div className="kpi sm">{d.ledger.difficulty}</div></div>
              </div>
              <div className="lbl" style={{ marginTop: '.4rem' }}>latest block hash</div>
              <div><Hash value={d.ledger.latest_block?.block_hash} n={22} /></div>
            </>
          ) : <Missing what="no ledger generated for this run" />}
        </Card>
      </div>

      <div style={{ marginTop: '.9rem' }}>
        <Card title="Ground truth" right={
          <button onClick={() => setShowGt(v => !v)}>{showGt ? 'hide' : 'show'} evaluation labels</button>}>
          <div className="note">
            The attacker set is a ground-truth quantity. It is not part of the run context the detector pages
            carry, and it is never an input to trust, coordination, the GNN, the decision or aggregation.
          </div>
          {showGt && (
            <div style={{ marginTop: '.6rem' }}>
              <Panel state={gt} what="ground truth">
                {g => (
                  <GroundTruthBox>
                    <div className="row">
                      <span className="chip"><b>attackers</b>{g.attackers.length ? g.attackers.join(', ') : 'none'}</span>
                      <span className="chip"><b>count</b>{g.attackers.length}</span>
                      <span className="chip"><b>coordinated groups</b>{g.groups.length}</span>
                    </div>
                  </GroundTruthBox>
                )}
              </Panel>
            </div>
          )}
        </Card>
      </div>

      <div className="grid g2" style={{ marginTop: '.9rem' }}>
        <Card title="Last round" src="rounds.json">
          {rounds.loading ? <Loading what="rounds" /> : rounds.error ? <ApiError error={rounds.error} />
            : last ? (
              <Table cols={['field', 'value']} rows={[
                ['round', String(last.round)],
                ['excluded clients', last.excluded.length ? last.excluded.join(', ') : 'none'],
                ['eligible clients', String(last.eligible.length)],
                ['coordinated groups', String(last.coordinated_groups)],
                ['dense candidate groups', String(last.dense_groups)],
                ['fallback to previous model', String(last.fallback_previous_model)],
              ].map(([k, v], i) => ({ key: i, k, v }))}
                     render={r => <><td>{r.k}</td><td>{r.v}</td></>} />
            ) : <Missing />}
        </Card>
        <Card title="Malicious probability (GNN)" src="metrics.json · client_level.gnn_p_mean">
          {cl?.gnn_p_mean ? (
            <div className="grid g2">
              <Metric label="mean p_k, honest" value={cl.gnn_p_mean.honest} />
              <Metric label="mean p_k, attackers (active)" value={cl.gnn_p_mean.attacker_active} />
            </div>
          ) : <Missing what={`${ctx.method} uses no GNN`} />}
          {ctx.gnn && (
            <div className="note" style={{ marginTop: '.5rem' }}>
              variant {ctx.gnn.variant} · p_thr <Val value={ctx.gnn.p_thr} /> · selected on {ctx.gnn.p_thr_selected_on}
            </div>
          )}
        </Card>
      </div>
    </>
  )
}
