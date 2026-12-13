// Research evaluation — FDIA record-level performance of the combined proposed model.
//
// The project's primary evaluation question is how well the combined proposed model detects FDIA records,
// so this page presents that one level: accuracy, precision, recall, F1 and the record-level confusion
// matrix. Every figure and every count arrives from the API, pooled from the stored experiment outputs;
// this page computes no metric and holds no value of its own. The page ends after the confusion matrix.
//
// The client-level evaluation is not shown here. It is untouched underneath: the aggregation script still
// derives it, the stored artifact still carries it and the API still serves it.
import React from 'react'
import { Panel } from '../../lib/ui.jsx'
import { useApi } from '../../lib/api.js'

const pct = v => (v == null ? '—' : (v * 100).toFixed(2) + '%')
const n = v => (v == null ? '—' : v.toLocaleString())

/** Record-level confusion matrix with labelled axes and each cell named, drawn from the API's counts. */
function Confusion({ counts, classes }) {
  if (!counts) return <p className="na">No confusion counts were returned for this level.</p>
  const pos = classes?.positive || 'Positive'
  const neg = classes?.negative || 'Negative'
  const { tp, fp, fn, tn } = counts
  const cell = (label, value, kind) => (
    <td className={kind}>
      <div className="lbl">{label}</div>
      <div className="cmv">{n(value)}</div>
    </td>
  )
  return (
    <table className="cm">
      <thead>
        <tr><th className="cmcorner" /><th colSpan={2} className="cmhead">Predicted</th></tr>
        <tr><th className="cmcorner">Actual</th><th>{neg}</th><th>{pos}</th></tr>
      </thead>
      <tbody>
        <tr>
          <th>{neg}</th>
          {cell('TN', tn, 'cmok')}
          {cell('FP', fp, 'cmbad')}
        </tr>
        <tr>
          <th>{pos}</th>
          {cell('FN', fn, 'cmbad')}
          {cell('TP', tp, 'cmok')}
        </tr>
      </tbody>
    </table>
  )
}

export default function Performance() {
  const state = useApi('/api/evaluation/metrics')

  return (
    <Panel state={state} title="Model performance" what="the evaluation metrics">
      {data => {
        const combined = data.combined_model
        const entry = data.methods?.[combined?.key] || {}
        const level = data.levels?.record
        const rec = entry.record
        return (<>
          <div className="row">
            <b>{combined?.label}</b>
            <span className="note">{(combined?.components || []).join(' · ')}</span>
          </div>
          <p className="note">
            Pooled over {n(entry.runs?.record_runs)} stored experiment runs. Counts are summed across runs and
            the metrics computed from the totals, so these are real totals rather than averages of ratios.
            {' '}{data.source}.
          </p>

          <div className="card" style={{ marginTop: '.9rem' }}>
            <div className="hd">
              <b>FDIA record-level performance</b>
              <span className="note">{n(rec?.support)} {level?.unit}s</span>
            </div>
            <p className="note">{level?.question}</p>
            <div className="grid g4">
              <div><div className="lbl">Accuracy</div><div className="kpi">{pct(rec?.accuracy)}</div></div>
              <div><div className="lbl">Precision</div><div className="kpi">{pct(rec?.precision)}</div></div>
              <div><div className="lbl">Recall</div><div className="kpi">{pct(rec?.recall)}</div></div>
              <div><div className="lbl">F1 score</div><div className="kpi">{pct(rec?.f1)}</div></div>
            </div>
            <div style={{ marginTop: '.8rem' }}>
              <div className="lbl">Confusion matrix</div>
              <Confusion counts={rec?.confusion} classes={level?.classes} />
            </div>
          </div>

          <details style={{ marginTop: '.9rem' }}>
            <summary>How these figures were obtained</summary>
            <p className="note">{level?.derivation}</p>
            {level?.runs_excluded_by_the_check != null && <p className="note">
              Runs excluded because the reconstruction disagreed with the run's own stored accuracy:
              {' '}{level.runs_excluded_by_the_check}.
            </p>}
          </details>
        </>)
      }}
    </Panel>
  )
}
