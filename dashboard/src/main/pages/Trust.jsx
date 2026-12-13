import React, { useState } from 'react'
import { useApi } from '../../lib/api.js'
import { ContextBar, useRun } from '../../lib/RunContext.jsx'
import { Card, LineChart, Metric, Missing, Panel, Table, Tag, Val } from '../../lib/ui.jsx'

const SIGNALS = [
  ['T_cur', 'current trust T_cur', [0, 1]],
  ['T_mem', 'trust memory T_mem', [0, 1]],
  ['z', 'robust deviation z', null],
  ['trust_variance', 'trust variance', null],
  ['stability', 'stability = 1 − 4·Var', [0, 1]],
  ['reliability', 'reliability (a+1)/(n+2)', [0, 1]],
]

export default function Trust() {
  const { base, ctx } = useRun()
  const trust = useApi(base ? `${base}/trust` : null)
  const [picked, setPicked] = useState([])
  const toggle = c => setPicked(p => (p.includes(c) ? p.filter(x => x !== c) : [...p, c]))
  return (
    <>
      <ContextBar />
      <Panel state={trust} title="Trust layer" src="results/p5/runs/<set>/<run_id>/rounds.json"
             what="trust series">
        {d => {
          const ids = Object.keys(d.series)
          const show = picked.length ? picked : ids.slice(0, 4)
          const th = d.thresholds
          return (
            <>
              <div className="row">
                <span className="chip"><b>weight signal</b>{d.trust_signal_used ?? 'none'}</span>
                <span className="chip"><b>calibration</b>{th?.file ?? 'n/a'}</span>
                <span className="note">{d.note}</span>
              </div>
              <div className="row" style={{ marginTop: '.5rem' }}>
                <span className="lbl">clients</span>
                {ids.map(c => (
                  <button key={c} onClick={() => toggle(c)}
                          style={{ borderColor: show.includes(c) ? 'var(--accent)' : undefined }}>{c}</button>
                ))}
                {picked.length > 0 && <button onClick={() => setPicked([])}>reset</button>}
              </div>
              <div className="grid g2" style={{ marginTop: '.7rem' }}>
                {SIGNALS.map(([key, label, dom]) => {
                  const series = show.map(c => ({
                    name: c,
                    points: d.series[c].map(r => ({ x: r.round, y: r[key], mark: r.excluded })),
                  }))
                  const any = series.some(s => s.points.some(p => p.y !== null && p.y !== undefined))
                  return (
                    <Card key={key} title={label}>
                      {any ? <LineChart series={series} yDomain={dom ?? undefined} xLabel="round" h={190} />
                        : <Missing what={`${label} is not recorded for ${ctx.method}`} />}
                    </Card>
                  )
                })}
              </div>
              <Card title="Mean trust by group (stored summary)" src="metrics.json · client_level.trust"
                    className="" >
                {d.summary ? (
                  <Table cols={['quantity', 'honest', 'attackers (active rounds)']}
                         rows={Object.entries(d.summary)}
                         render={([k, v]) => (<>
                           <td>{k}</td><td><Val value={v.honest} /></td>
                           <td><Val value={v.attacker_active} /></td></>)} />
                ) : <Missing what="no trust summary for this method" />}
                <div className="note" style={{ marginTop: '.4rem' }}>
                  M3 excludes on T_cur, M4 and M5 on T_mem, and M5 adds the variance rule. The columns above are
                  split using ground truth for evaluation only; the detector never sees them.
                </div>
              </Card>
            </>
          )
        }}
      </Panel>
    </>
  )
}
