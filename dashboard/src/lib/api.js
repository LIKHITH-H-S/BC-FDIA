// Thin client for the read-only API. Every value rendered by either dashboard arrives through here.
import { useEffect, useState } from 'react'

// Origin prefix only. Every call site passes a fully-qualified path that already begins with the api segment
// (see RunContext, whose base is built from it), so this must stay empty for a same-origin deployment: when it
// held that segment the client emitted it twice and every request 404'd. Set it only to point the dashboards
// at an API on another origin, e.g. http://127.0.0.1:8000 .
export const API = ''

export async function get(path, params) {
  const qs = params ? '?' + new URLSearchParams(Object.entries(params)
    .filter(([, v]) => v !== undefined && v !== null && v !== '')).toString() : ''
  const r = await fetch(`${API}${path}${qs}`)
  if (!r.ok) {
    let detail = r.statusText
    try { detail = (await r.json()).detail ?? detail } catch { /* non-json error */ }
    const e = new Error(detail)
    e.status = r.status
    throw e
  }
  return r.json()
}

export async function post(path, body) {
  const r = await fetch(`${API}${path}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })
  if (!r.ok) {
    let detail = r.statusText
    try { detail = (await r.json()).detail ?? detail } catch { /* non-json error */ }
    const e = new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
    e.status = r.status
    throw e
  }
  return r.json()
}

/** useApi(path) -> { data, error, loading }. `path` null skips the request. */
export function useApi(path, params) {
  const [state, setState] = useState({ data: null, error: null, loading: !!path })
  const key = path ? path + JSON.stringify(params ?? {}) : null
  useEffect(() => {
    if (!path) { setState({ data: null, error: null, loading: false }); return }
    let live = true
    setState(s => ({ ...s, loading: true, error: null }))
    get(path, params).then(
      d => live && setState({ data: d, error: null, loading: false }),
      e => live && setState({ data: null, error: e, loading: false }))
    return () => { live = false }
  }, [key])
  return state
}

export const exportUrl = name => `${API}/api/evaluation/export/${name}.csv`
