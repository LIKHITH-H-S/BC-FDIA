// A 2x2 confusion matrix per method, read from the frozen payload's pooled counts.
//
// The numbers are NOT recomputed here and no new experiment stands behind them. They are the pooled
// confusion counts the aggregator already wrote into results/p17/dashboard/final_evidence.json, under
// overall.pooled_counts.<method>.pooled_confusion_counts, carrying that stanza's own caveat: each cell
// is the SUM over the primary configurations of that scope, not an average of per-configuration
// matrices, so the four cells of one method add up to (configurations x test records) and the two row
// totals are identical across all four methods -- every method is scored on the same shared test set.
//
// The positive class is an injected false-data record and the negative class is a clean record, which is
// the convention the frozen evaluation uses, so TP/FN count attack records and TN/FP clean ones.
import React from 'react'

// No aggregation rule is printed in this section any more: the single-model label, the data-size rule
// and then both trust-aware rules were withdrawn on request (UI, 2026-11-29). The card carries the
// method's name and its four counts. Every rule remains in the payload and in the pipeline untouched.

/** One method's matrix. `c` is the payload's own {tn, fp, fn, tp} object. */
function Matrix({ label, c }) {
  const actualClean = c.tn + c.fp
  const actualAttack = c.fn + c.tp
  const predClean = c.tn + c.fn
  const predAttack = c.fp + c.tp
  return (
    <div className="card final-cm">
      <div className="hd"><b>{label}</b></div>
      <table className="final-cm-grid">
        <thead>
          <tr>
            <td className="final-cm-corner" />
            <th colSpan="2" className="final-cm-top">Predicted</th>
            <th className="final-cm-tot">Total</th>
          </tr>
          <tr>
            <td className="final-cm-corner" />
            <th>Clean</th><th>Attack</th><td className="final-cm-corner" />
          </tr>
        </thead>
        <tbody>
          <tr>
            <th className="final-cm-side">Actual clean</th>
            <td className="final-cm-cell final-cm-right">
              <span className="final-cm-k">TN</span><span className="final-cm-v">{c.tn}</span></td>
            <td className="final-cm-cell final-cm-wrong">
              <span className="final-cm-k">FP</span><span className="final-cm-v">{c.fp}</span></td>
            <td className="final-cm-tot">{actualClean}</td>
          </tr>
          <tr>
            <th className="final-cm-side">Actual attack</th>
            <td className="final-cm-cell final-cm-wrong">
              <span className="final-cm-k">FN</span><span className="final-cm-v">{c.fn}</span></td>
            <td className="final-cm-cell final-cm-right">
              <span className="final-cm-k">TP</span><span className="final-cm-v">{c.tp}</span></td>
            <td className="final-cm-tot">{actualAttack}</td>
          </tr>
          <tr>
            <th className="final-cm-side final-cm-tot">Total</th>
            <td className="final-cm-tot">{predClean}</td>
            <td className="final-cm-tot">{predAttack}</td>
            <td className="final-cm-tot">{actualClean + actualAttack}</td>
          </tr>
        </tbody>
      </table>
    </div>
  )
}

/**
 * The four methods' matrices, in the payload's own method order.
 *
 * `data` is the whole frozen payload; nothing outside its pooled_counts stanza is read, and a method
 * whose counts the payload does not carry is reported as absent rather than filled in with zeros.
 */
export default function ConfusionMatrix({ data, order }) {
  const pooled = data?.overall?.pooled_counts || {}
  const keys = order.filter(k => pooled[k]?.pooled_confusion_counts)
  const missing = order.filter(k => !pooled[k]?.pooled_confusion_counts)
  return (
    <>
      <div className="grid g2 final-cm-wrap">
        {keys.map(k => (
          <Matrix key={k} label={data.methods[k].label}
                  c={pooled[k].pooled_confusion_counts} />
        ))}
      </div>
      {missing.length > 0 && (
        <p className="note">No pooled confusion counts are stored for: {missing.join(', ')}.</p>
      )}
    </>
  )
}
