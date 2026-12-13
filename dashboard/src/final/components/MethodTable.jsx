// The four evaluated methods, grouped so the comparison cannot be misread.
//
// Three families are kept visually distinct: the centralized reference, the two federated baselines and the
// proposed federated method. The family comes from the payload, not from a guess made here.
import React from 'react'
import { Val } from '../../lib/ui.jsx'

const FAMILY_LABEL = {
  centralized: 'Centralized reference',
  federated_baseline: 'Federated baseline',
  proposed: 'Proposed federated method',
}

// `rule` shows the aggregation-rule column and `spread` the F1 min/max columns. Both default to on, so
// the pages that still want them are unaffected; the method-comparison page turns both off (UI,
// 2026-11-29). Neither flag touches a value: the metrics and their means and deviations are unchanged.
export default function MethodTable({ data, stats, metrics, digits = 4, spread = false, rule = true }) {
  if (!data || !stats) return null
  const keys = metrics ?? ['accuracy', 'precision', 'recall', 'f1']
  const order = ['centralized', 'fedavg', 'fedavg_trust', 'proposed']
    .filter(m => stats[m] && data.methods?.[m])
  let lastFamily = null
  return (
    <table className="final-methods">
      <thead>
        <tr>
          <th>Method</th>
          {rule && <th>Aggregation rule</th>}
          {keys.map(k => <th key={k}>{k}</th>)}
          {spread && <th>F1 min</th>}
          {spread && <th>F1 max</th>}
        </tr>
      </thead>
      <tbody>
        {order.map(m => {
          const meta = data.methods[m]
          const family = meta.family
          const header = family !== lastFamily ? FAMILY_LABEL[family] : null
          lastFamily = family
          return (
            <React.Fragment key={m}>
              {header && (
                <tr className="final-family">
                  <td colSpan={1 + (rule ? 1 : 0) + keys.length + (spread ? 2 : 0)}>{header}</td>
                </tr>
              )}
              <tr className={family === 'proposed' ? 'final-proposed' : ''}>
                <td>{meta.label}</td>
                {rule && <td className="mono note">{meta.rule}</td>}
                {keys.map(k => (
                  <td key={k}>
                    <Val value={stats[m][k]?.mean} digits={digits} />
                    {stats[m][k]?.std != null && (
                      <span className="note"> ± <Val value={stats[m][k].std} digits={digits} /></span>
                    )}
                  </td>
                ))}
                {spread && <td><Val value={stats[m].f1?.min} digits={digits} /></td>}
                {spread && <td><Val value={stats[m].f1?.max} digits={digits} /></td>}
              </tr>
            </React.Fragment>
          )
        })}
      </tbody>
    </table>
  )
}

/** A grouped breakdown: one row per group, one column per method, for a single metric. */
export function BreakdownTable({ data, groups, metric = 'f1', label = 'Group', digits = 4 }) {
  if (!groups) return null
  const order = ['centralized', 'fedavg', 'fedavg_trust', 'proposed']
  return (
    <table>
      <thead>
        <tr>
          <th>{label}</th><th>n</th>
          {order.map(m => <th key={m}>{data?.methods?.[m]?.label ?? m}</th>)}
        </tr>
      </thead>
      <tbody>
        {Object.entries(groups).map(([g, v]) => (
          <tr key={g}>
            <td>{g}</td>
            <td className="note">{v.configurations}</td>
            {order.map(m => (
              <td key={m}><Val value={v.methods?.[m]?.[metric]?.mean} digits={digits} /></td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}
