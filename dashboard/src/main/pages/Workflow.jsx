import React, { useEffect, useState } from 'react'
import { useApi } from '../../lib/api.js'
import { ContextBar, useRun } from '../../lib/RunContext.jsx'
import { Card, Flow, GroundTruthBox, Hash, Panel, Table, Tag, Val } from '../../lib/ui.jsx'

export default function Workflow() {
  const { base, ctx } = useRun()
  const [round, setRound] = useState(1)
  const [showGt, setShowGt] = useState(false)
  const rounds = useApi(base ? `${base}/rounds` : null)
  const detail = useApi(base ? `${base}/rounds/${round}` : null)
  const gt = useApi(showGt && base ? `${base}/ground_truth` : null)
  useEffect(() => { setRound(1) }, [base])
  const n = rounds.data?.rounds?.length ?? 0
  return (
    <>
      <ContextBar round={round} />
      <Card title="Round" right={
        <div className="row">
          <button disabled={round <= 1} onClick={() => setRound(r => r - 1)}>◀</button>
          <input type="range" min="1" max={Math.max(n, 1)} value={round}
                 onChange={e => setRound(Number(e.target.value))} style={{ width: 240 }} />
          <button disabled={round >= n} onClick={() => setRound(r => r + 1)}>▶</button>
          <span className="chip"><b>round</b>{round} / {n || '—'}</span>
        </div>}>
        <Panel state={detail} what="round">
          {d => <Flow stages={d.stages.map(s => ({ stage: s.stage, name: s.name, applies: s.applies }))} />}
        </Panel>
      </Card>

      <Panel state={detail} title="Stage outputs — detector inputs and computed values"
             src="results/p5/runs/<set>/<run_id>/rounds.json" what="stages" className="">
        {d => (
          <div className="grid g2">
            {d.stages.map(s => (
              <Card key={s.stage} title={`${s.stage}. ${s.name}`}
                    right={<Tag kind={s.applies ? 'ok' : 'dim'}>{s.applies ? 'active' : 'not used by ' + ctx.method}</Tag>}>
                {!s.applies ? <div className="note">{s.name} does not apply to {ctx.method} in this run.</div>
                  : <StageBody stage={s} ctx={ctx} />}
              </Card>
            ))}
          </div>
        )}
      </Panel>

      <div style={{ marginTop: '.9rem' }}>
        <Card title="Ground truth" right={
          <button onClick={() => setShowGt(v => !v)}>{showGt ? 'hide' : 'show'} evaluation labels</button>}>
          <div className="note">
            {detail.data?.ground_truth_note}
          </div>
          {showGt && (
            <div style={{ marginTop: '.6rem' }}>
              <Panel state={gt} what="ground truth">
                {g => (
                  <GroundTruthBox>
                    <div className="row">
                      <span className="chip"><b>attackers</b>{g.attackers.length ? g.attackers.join(', ') : 'none'}</span>
                      <span className="chip"><b>groups</b>{g.groups.length}</span>
                    </div>
                    <div className="note" style={{ marginTop: '.4rem' }}>{g.visibility}</div>
                  </GroundTruthBox>
                )}
              </Panel>
            </div>
          )}
        </Card>
      </div>
    </>
  )
}

function StageBody({ stage, ctx }) {
  const d = stage.detail ?? {}
  if (stage.name === 'Canonical client order') {
    return (
      <>
        <div className="row">{(d.order ?? []).map((c, i) => <span className="chip" key={c}><b>{i}</b>{c}</span>)}</div>
        <div className="note" style={{ marginTop: '.4rem' }}>{d.rule}</div>
      </>
    )
  }
  if (stage.name === 'Server reference') {
    return <div className="note">reference: <b>{d.reference}</b> — {d.note}</div>
  }
  if (stage.name === 'Trust') {
    const rows = Object.entries(d.clients ?? {})
    return (
      <>
        <div className="note" style={{ marginBottom: '.3rem' }}>engine {d.engine} · weight signal {d.signal}</div>
        <Table cols={['client', 'T_cur', 'T_mem', 'z', 'Var', 'stability', 'reliability']} rows={rows}
               render={([c, v]) => (<>
                 <td>{c}</td><td><Val value={v.T_cur} /></td><td><Val value={v.T_mem} /></td>
                 <td><Val value={v.z} /></td><td><Val value={v.trust_variance} /></td>
                 <td><Val value={v.stability} /></td><td><Val value={v.reliability} /></td></>)} />
      </>
    )
  }
  if (stage.name === 'Coordination') {
    const ind = Object.entries(d.indicators ?? {})
    return (
      <>
        <div className="row">
          <span className="chip"><b>θ_sim</b><Val value={d.similarity_threshold} digits={4} /></span>
          <span className="chip"><b>dense groups</b>{(d.groups ?? []).length}</span>
          <Tag kind={d.used_for_exclusion ? 'ok' : 'dim'}>
            {d.used_for_exclusion ? 'used for exclusion' : 'observed only'}</Tag>
        </div>
        <Table cols={['client', 'coord_1', 'coord_2', 'coord_3', 'coord_4', 'gate', 'coordinated', 'group']}
               rows={ind}
               render={([c, v]) => (<>
                 <td>{c}</td>
                 {['coord_1', 'coord_2', 'coord_3', 'coord_4', 'gate', 'coordinated'].map(k => (
                   <td key={k}><Tag kind={v[k] ? 'ok' : 'dim'}>{v[k] ? 'yes' : 'no'}</Tag></td>))}
                 <td>{v.group_id ?? '—'}</td></>)} />
      </>
    )
  }
  if (stage.name === 'GNN inference') {
    const rows = Object.entries(d.p_malicious ?? {})
    return (
      <>
        <div className="row">
          <span className="chip"><b>variant</b>{d.variant}</span>
          <span className="chip"><b>p_thr</b><Val value={d.p_thr} /></span>
        </div>
        <Table cols={['client', 'p_malicious', 'at/above p_thr']} rows={rows}
               render={([c, p]) => (<>
                 <td>{c}</td><td><Val value={p} /></td>
                 <td><Tag kind={p >= d.p_thr ? 'bad' : 'ok'}>{p >= d.p_thr ? 'yes' : 'no'}</Tag></td></>)} />
      </>
    )
  }
  if (stage.name === 'Decision') {
    const rows = Object.entries(d.status ?? {})
    return (
      <Table cols={['client', 'status', 'excluded', 'reasons']} rows={rows}
             render={([c, st]) => (<>
               <td>{c}</td>
               <td><Tag kind={st === 'fdia_attacker' ? 'bad' : st === 'suspicious' ? 'warn' : 'ok'}>{st}</Tag></td>
               <td>{(d.excluded ?? []).includes(c) ? 'yes' : 'no'}</td>
               <td>{(d.reasons?.[c] ?? []).join(', ') || '—'}</td></>)} />
    )
  }
  if (stage.name === 'Aggregation') {
    const rows = Object.entries(d.weights ?? {})
    return (
      <>
        <Table cols={['client', 'a_k', 'normalised weight']} rows={rows}
               render={([c, w]) => (<>
                 <td>{c}</td><td><Val value={d.a_k?.[c]} digits={2} /></td><td><Val value={w} digits={4} /></td></>)} />
        <div className="note" style={{ marginTop: '.3rem' }}>
          fallback to previous model: {String(d.fallback_previous_model)} · next global model{' '}
          <Hash value={d.global_sha256_after} />
        </div>
      </>
    )
  }
  if (stage.name === 'Ledger recording') {
    return (
      <Table cols={['field', 'value']} rows={Object.entries(d).filter(([k]) => k !== 'note')}
             render={([k, v]) => (<>
               <td>{k}</td>
               <td>{typeof v === 'string' && v.length === 64 ? <Hash value={v} n={18} />
                 : Array.isArray(v) ? (v.join(', ') || 'none') : String(v)}</td></>)} />
    )
  }
  if (stage.name === 'Local training') {
    const rows = Object.entries(d.n_k ?? {})
    return (
      <Table cols={['client', 'n_k', 'n_effective (capped)']} rows={rows}
             render={([c, n]) => (<><td>{c}</td><td>{n}</td><td><Val value={d.n_effective?.[c]} digits={1} /></td></>)} />
    )
  }
  if (stage.name === 'Update collection') {
    const rows = Object.entries(d.update_sha256 ?? {})
    return (
      <>
        <div className="note" style={{ marginBottom: '.3rem' }}>
          global model before <Hash value={d.global_sha256_before} /> — only digests are stored, never raw updates
        </div>
        <Table cols={['client', 'update sha256']} rows={rows}
               render={([c, h]) => (<><td>{c}</td><td><Hash value={h} n={26} /></td></>)} />
      </>
    )
  }
  return <pre className="mono note">{JSON.stringify(d, null, 1).slice(0, 800)}</pre>
}
