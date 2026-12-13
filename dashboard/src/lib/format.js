// Formatting helpers. No experimental value is defined here.
export const MISSING = 'Not available for this experiment'

/** Format a stored number. A missing value is NEVER shown as 0: it returns null so the caller renders MISSING. */
export function num(v, digits = 3) {
  if (v === null || v === undefined || v === '' || (typeof v === 'number' && Number.isNaN(v))) return null
  const n = Number(v)
  if (!Number.isFinite(n)) return null
  return n.toFixed(digits)
}
export function pct(v, digits = 1) {
  const n = num(v, 6)
  return n === null ? null : (Number(v) * 100).toFixed(digits) + '%'
}
export function short(h, n = 10) {
  return typeof h === 'string' && h.length > n ? h.slice(0, n) + '…' : (h ?? null)
}
export function ci(row, key, digits = 3) {
  const m = num(row?.[key], digits)
  if (m === null) return null
  const h = num(row?.[key + '_ci95'], digits)
  return h === null ? m : `${m} ± ${h}`
}
export const SCENARIO_ORDER = ['clean', 'A_single', 'B_independent', 'C_coordinated', 'C_sub', 'D_on_off',
  'E_stealthy', 'F_majority']
export function scenarioLabel(s, labels) {
  return labels?.[s] ?? s
}
export function sortScenarios(rows, key = 'scenario') {
  return [...rows].sort((a, b) => {
    const d = SCENARIO_ORDER.indexOf(a[key]) - SCENARIO_ORDER.indexOf(b[key])
    return d !== 0 ? d : String(a.method).localeCompare(String(b.method))
  })
}
export function csvOf(rows, cols) {
  const head = cols.join(',')
  const body = rows.map(r => cols.map(c => {
    const v = r[c]
    return v === null || v === undefined ? '' : (typeof v === 'string' && v.includes(',') ? `"${v}"` : v)
  }).join(',')).join('\n')
  return head + '\n' + body + '\n'
}
