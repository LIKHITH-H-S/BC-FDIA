import React, { useEffect, useState } from 'react'
import { useApi } from '../../lib/api.js'
import { ContextBar, useRun } from '../../lib/RunContext.jsx'
import { Card, Confusion, Hash, LineChart, Metric, Missing, Panel, Table, Tag, Val } from '../../lib/ui.jsx'

export default function Gnn() {
  const { base, ctx } = useRun()
  const g = useApi(base ? `${base}/gnn` : null)
  const ev = useApi('/api/evaluation/gnn')
  const paired = useApi('/api/evaluation/summary')
  const [round, setRound] = useState(1)
  useEffect(() => { setRound(1) }, [base])
  return (
    <>
      <ContextBar round={round} />
      <Panel state={g} title="GNN client-level malicious classification"
             src="results/p5/runs/<set>/<run_id>/rounds.json + metrics.json" what="GNN output">
        {d => {
          if (!d.applies) return <Missing what={d.note} />
          const ids = Object.keys(d.series)
          const atRound = ids.map(c => ({
            client_id: c,
            p: d.series[c].find(r => r.round === round)?.p_malicious ?? null,
            excluded: d.series[c].find(r => r.round === round)?.excluded,
          }))
          return (
            <>
              <div className="row">
                <span className="chip"><b>variant</b>{d.variant}</span>
                <span className="chip"><b>coordination features</b>{d.coordination_features}</span>
                <span className="chip"><b>p_thr</b><Val value={d.p_thr} digits={4} /></span>
                <span className="chip"><b>p_susp</b><Val value={d.p_susp} /></span>
                <span className="chip"><b>weights</b><Hash value={d.model_sha256} /></span>
              </div>
              <div className="note" style={{ marginTop: '.3rem' }}>
                {d.note}. G7 (M7) zeroes the four coordination indicators in training and inference; G8 (M8) uses
                the actual P3 indicators.
              </div>

              <div className="grid g2" style={{ marginTop: '.7rem' }}>
                <Card title="p_k per client across rounds">
                  <LineChart xLabel="round" yDomain={[0, 1]} h={210}
                             series={ids.map(c => ({ name: c, points: d.series[c].map(r => ({ x: r.round, y: r.p_malicious, mark: r.excluded })) }))} />
                  <div className="note">Marked points are rounds where that client was excluded by this method.</div>
                </Card>
                <Card title={`Predicted suspicious clients — round ${round}`} right={
                  <input type="range" min="1" max={d.series[ids[0]].length} value={round}
                         onChange={e => setRound(Number(e.target.value))} style={{ width: 160 }} />}>
                  <Table cols={['client', 'p_malicious', 'at/above p_thr', 'excluded this round']} rows={atRound}
                         render={r => (<>
                           <td>{r.client_id}</td><td><Val value={r.p} digits={4} /></td>
                           <td><Tag kind={r.p >= d.p_thr ? 'bad' : 'ok'}>{r.p >= d.p_thr ? 'yes' : 'no'}</Tag></td>
                           <td>{r.excluded ? <Tag kind="bad">yes</Tag> : 'no'}</td></>)} />
                </Card>
              </div>

              {d.metrics && (
                <div className="grid g2" style={{ marginTop: '.9rem' }}>
                  <Card title="GNN node metrics for this run" src="metrics.json · gnn">
                    <div className="grid g3">
                      <Metric label="ROC-AUC" value={d.metrics.all_rounds?.roc_auc} />
                      <Metric label="PR-AUC" value={d.metrics.all_rounds?.pr_auc} />
                      <Metric label="F1" value={d.metrics.all_rounds?.f1} />
                      <Metric label="precision" value={d.metrics.all_rounds?.precision} />
                      <Metric label="recall" value={d.metrics.all_rounds?.recall} />
                      <Metric label="honest FPR" value={d.metrics.all_rounds?.fpr} />
                    </div>
                    <div className="note" style={{ marginTop: '.4rem' }}>
                      Labels are client identity; one run of {ctx.K} clients over {d.series[ids[0]].length} rounds.
                      Pooled matrix values are on the evaluation dashboard.
                    </div>
                  </Card>
                  <Card title="Confusion matrix (all rounds, this run)">
                    <Confusion c={d.metrics.all_rounds?.confusion} />
                    <div className="note" style={{ marginTop: '.4rem' }}>
                      Active-rounds view: F1 <Val value={d.metrics.active_rounds?.f1} /> · recall{' '}
                      <Val value={d.metrics.active_rounds?.recall} />
                    </div>
                  </Card>
                </div>
              )}

              <Panel state={ev} title="M7 vs M8 across the whole main test set"
                     src="results/p5/analysis/gnn.json" what="pooled GNN metrics">
                {e => {
                  const rows = ['M7', 'M8'].map(v => ({
                    variant: v, label: v === 'M7' ? 'G7 — coordination features zeroed' : 'G8 — real P3 indicators',
                    ...(e.gnn_main?.[v]?.overall?.all_rounds ?? {}), p_thr: e.gnn_main?.[v]?.p_thr,
                  }))
                  return (
                    <>
                      <Table cols={['variant', 'features', 'p_thr', 'ROC-AUC', 'PR-AUC', 'precision', 'recall',
                                    'F1', 'honest FPR']} rows={rows}
                             render={r => (<>
                               <td>{r.variant}</td><td className="note">{r.label}</td>
                               <td><Val value={r.p_thr} digits={4} /></td><td><Val value={r.roc_auc} /></td>
                               <td><Val value={r.pr_auc} /></td><td><Val value={r.precision} /></td>
                               <td><Val value={r.recall} /></td><td><Val value={r.f1} /></td>
                               <td><Val value={r.fpr} /></td></>)} />
                      <M8vsM7 state={paired} />
                    </>
                  )
                }}
              </Panel>
            </>
          )
        }}
      </Panel>
    </>
  )
}

/** The M8-vs-M7 verdict, with the p-values read from the stored paired analysis rather than written here. */
function M8vsM7({ state }) {
  if (state.loading) return <div className="note">Loading paired statistics…</div>
  const rows = (state.data?.paired_overall ?? []).filter(r => r.pair === 'M8-M7')
  if (!rows.length) return <Missing what="paired M8 vs M7 statistics" />
  const ps = rows.map(r => r.wilcoxon_p).filter(p => p !== null && p !== undefined)
  const smallest = ps.length ? Math.min(...ps) : null
  const anySig = rows.some(r => r.wilcoxon_p !== null && r.wilcoxon_p < 0.05)
  return (
    <div style={{ marginTop: '.4rem' }}>
      <Table cols={['metric', 'mean difference (M8 − M7)', '95% CI', 'Wilcoxon p', 'significant at 0.05']}
             rows={rows}
             render={r => (<>
               <td>{r.metric}</td><td><Val value={r.mean_diff} digits={4} /></td>
               <td><Val value={r.ci95} digits={4} /></td>
               <td>{r.wilcoxon_p === null ? <span className="na">n/a</span> : r.wilcoxon_p.toExponential(2)}</td>
               <td><Tag kind={r.wilcoxon_p !== null && r.wilcoxon_p < 0.05 ? 'ok' : 'dim'}>
                 {r.wilcoxon_p === null ? 'n/a' : String(r.wilcoxon_p < 0.05)}</Tag></td></>)} />
      <div className="note" style={{ marginTop: '.4rem' }}>
        {anySig
          ? 'At least one metric separates M8 from M7; read the per-metric p-values above.'
          : 'P5 found no statistically significant difference between M8 and M7 on any metric tested'}
        {smallest !== null && !anySig && <> (smallest p = {smallest.toExponential(2)})</>}
        . The small gap in the table above should not be read as M8 outperforming M7.
      </div>
    </div>
  )
}
