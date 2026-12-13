// The selected experiment run, shared by every page of the main dashboard.
// The context bar is rendered on every page so the user always knows which experiment produced the values.
import React, { createContext, useContext, useEffect, useMemo, useState } from 'react'
import { useApi } from './api.js'
import { Hash, Select, Tag } from './ui.jsx'

const Ctx = createContext(null)
export const useRun = () => useContext(Ctx)

const LS_KEY = 'fdia.selectedRun'

export function RunProvider({ children }) {
  const [sel, setSel] = useState(() => {
    try { return JSON.parse(localStorage.getItem(LS_KEY)) } catch { return null }
  })
  const [filters, setFilters] = useState({ method: null, scenario: null, partition: null, set: 'main' })
  const facets = useApi('/api/runs/facets')
  const list = useApi('/api/runs', { ...filters, limit: 200, with_files: true })

  // Default to a run with both P5 files and a P6 ledger so every page has something real to show.
  const withLedger = useMemo(
    () => (list.data?.runs ?? []).filter(r => r.ledger_available), [list.data])
  useEffect(() => {
    if (sel || !list.data) return
    const pick = withLedger[0] ?? list.data.runs[0]
    if (pick) setSel({ set: pick.set, run_id: pick.run_id })
  }, [list.data, withLedger, sel])
  useEffect(() => {
    if (sel) localStorage.setItem(LS_KEY, JSON.stringify(sel))
  }, [sel])

  const detail = useApi(sel ? `/api/runs/${sel.set}/${sel.run_id}` : null)
  const value = {
    sel, setSel, filters, setFilters, facets: facets.data, list, detail,
    ctx: detail.data?.context, base: sel ? `/api/runs/${sel.set}/${sel.run_id}` : null,
  }
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

export function RunPicker() {
  const { sel, setSel, filters, setFilters, facets, list } = useRun()
  const f = facets ?? {}
  const runs = list.data?.runs ?? []
  return (
    <div className="row">
      <Select label="set" value={filters.set} allLabel="all"
              options={(f.set ?? []).map(v => ({ value: v }))}
              onChange={v => setFilters({ ...filters, set: v })} />
      <Select label="method" value={filters.method} allLabel="all"
              options={(f.method ?? []).map(v => ({ value: v }))}
              onChange={v => setFilters({ ...filters, method: v })} />
      <Select label="scenario" value={filters.scenario} allLabel="all"
              options={(f.scenario ?? []).map(v => ({ value: v }))}
              onChange={v => setFilters({ ...filters, scenario: v })} />
      <Select label="partition" value={filters.partition} allLabel="all"
              options={(f.partition ?? []).map(v => ({ value: v }))}
              onChange={v => setFilters({ ...filters, partition: v })} />
      <Select label="run" value={sel?.run_id}
              options={runs.map(r => ({
                value: r.run_id,
                label: `${r.method} · ${r.scenario} · K${r.K} · ${r.partition} · s${r.seed}`
                  + (r.ledger_available ? ' · ledger' : ''),
              }))}
              onChange={id => {
                const r = runs.find(x => x.run_id === id)
                if (r) setSel({ set: r.set, run_id: r.run_id })
              }} />
      <span className="note">{list.data ? `${list.data.total} runs match` : 'loading runs…'}</span>
    </div>
  )
}

/** Identity of the displayed experiment. Shown on every page; experiment identity is never hidden. */
export function ContextBar({ round }) {
  const { ctx, sel } = useRun()
  if (!ctx) return <div className="ctxbar"><span className="note">Selecting a run…</span></div>
  const chip = (k, v) => <span className="chip" key={k}><b>{k}</b>{v ?? '—'}</span>
  return (
    <div className="ctxbar">
      {chip('run', ctx.run_id)}
      {chip('method', ctx.method)}
      {chip('scenario', ctx.scenario)}
      {chip('K', ctx.K)}
      {chip('partition', ctx.partition === 'iid' ? 'IID' : 'non-IID')}
      {chip('seed', ctx.seed)}
      {ctx.fraction !== null && ctx.fraction !== undefined && chip('fraction', ctx.fraction)}
      {chip('set', ctx.set)}
      {ctx.setting !== 'main' && chip('setting', ctx.setting)}
      {chip('reference', ctx.reference)}
      {round !== undefined && round !== null && chip('round', round)}
      <span className="chip"><b>config</b><Hash value={ctx.config_hash} n={10} /></span>
      {ctx.reference === 'server' &&
        <Tag kind="warn" title="Majority-attack reference experiment, isolated from the main M1–M8 comparison">
          server-reference experiment
        </Tag>}
      {!ctx.ledger_available && <Tag kind="dim">no ledger for this run</Tag>}
    </div>
  )
}
